//! M0 Probe: baca info media lewat ffprobe.

use std::path::Path;

use crate::{Error, Result};

/// Info dasar media yang dipakai modul lain.
#[derive(Debug, Clone, PartialEq)]
pub struct MediaInfo {
    /// Durasi dalam detik.
    pub duration_s: f64,
    /// Cap waktu awal file (`format.start_time`); titik nol semua waktu bridge.
    pub start_time_s: f64,
    /// Frame per detik rata-rata, bila bisa diketahui.
    pub fps: Option<f64>,
    /// Frame rate variabel.
    pub vfr: bool,
    /// Lebar frame yang di-encode (sebelum rotasi).
    pub width: u32,
    /// Tinggi frame yang di-encode (sebelum rotasi).
    pub height: u32,
    /// Rotasi tampilan seperti dilaporkan ffprobe, dinormalkan ke 0, 90, 180 atau 270.
    pub rotation: i32,
    pub video_codec: String,
    pub audio_tracks: u32,
}

impl MediaInfo {
    /// Lebar dan tinggi seperti yang terlihat di pemutar (rotasi diterapkan).
    pub fn display_dims(&self) -> (u32, u32) {
        if self.rotation % 180 == 90 {
            (self.height, self.width)
        } else {
            (self.width, self.height)
        }
    }
}

/// Selisih relatif antara frame rate nominal dan rata-rata yang dianggap VFR.
const VFR_TOLERANCE: f64 = 0.02;

/// Ubah rate ffprobe seperti `"30000/1001"` menjadi angka.
pub fn parse_rate(s: &str) -> Option<f64> {
    let (num, den) = s.split_once('/').unwrap_or((s, "1"));
    let num: f64 = num.trim().parse().ok()?;
    let den: f64 = den.trim().parse().ok()?;
    let rate = num / den;
    (rate.is_finite() && rate > 0.0).then_some(rate)
}

fn num(v: &serde_json::Value) -> Option<f64> {
    match v {
        serde_json::Value::String(s) => s.trim().parse().ok(),
        serde_json::Value::Number(n) => n.as_f64(),
        _ => None,
    }
    .filter(|x: &f64| x.is_finite())
}

fn rotation_of(stream: &serde_json::Value) -> i32 {
    let from_side = stream["side_data_list"]
        .as_array()
        .into_iter()
        .flatten()
        .find_map(|d| num(&d["rotation"]));
    let raw = from_side
        .or_else(|| num(&stream["tags"]["rotate"]))
        .unwrap_or(0.0);
    let r = (raw.round() as i64).rem_euclid(360) as i32;
    // Hanya kelipatan 90 yang berarti untuk dimensi tampilan.
    ((r + 45) / 90 % 4) * 90
}

/// Uraikan keluaran `ffprobe -print_format json -show_format -show_streams -count_packets`.
pub fn parse_ffprobe(json: &str) -> Result<MediaInfo> {
    let v: serde_json::Value = serde_json::from_str(json)?;
    let streams = v["streams"].as_array().cloned().unwrap_or_default();
    let is_cover = |s: &serde_json::Value| num(&s["disposition"]["attached_pic"]) == Some(1.0);
    let video = streams
        .iter()
        .find(|s| s["codec_type"] == "video" && !is_cover(s))
        .ok_or_else(|| Error::NoVideoStream(Default::default()))?;
    let audio_tracks = streams
        .iter()
        .filter(|s| s["codec_type"] == "audio")
        .count() as u32;

    let duration_s = num(&v["format"]["duration"])
        .or_else(|| {
            streams
                .iter()
                .filter_map(|s| num(&s["duration"]))
                .reduce(f64::max)
        })
        .ok_or_else(|| Error::Parse("durasi tidak diketahui".into()))?;
    let start_time_s = num(&v["format"]["start_time"]).unwrap_or(0.0);

    let nominal = video["r_frame_rate"].as_str().and_then(parse_rate);
    let average = video["avg_frame_rate"]
        .as_str()
        .and_then(parse_rate)
        .or_else(|| {
            let packets = num(&video["nb_read_packets"])?;
            (packets > 0.0 && duration_s > 0.0).then(|| packets / duration_s)
        });
    let vfr = match (nominal, average) {
        (Some(n), Some(a)) => (n - a).abs() / n > VFR_TOLERANCE,
        _ => false,
    };

    let dim = |k: &str| {
        num(&video[k])
            .map(|x| x as u32)
            .ok_or_else(|| Error::Parse(format!("{k} video tidak diketahui")))
    };
    Ok(MediaInfo {
        duration_s,
        start_time_s,
        fps: average.or(nominal),
        vfr,
        width: dim("width")?,
        height: dim("height")?,
        rotation: rotation_of(video),
        video_codec: video["codec_name"]
            .as_str()
            .unwrap_or("unknown")
            .to_string(),
        audio_tracks,
    })
}

/// Jalankan ffprobe pada `path`.
pub fn probe(path: &Path) -> Result<MediaInfo> {
    if !path.exists() {
        return Err(Error::NotFound(path.to_path_buf()));
    }
    let args: [&std::ffi::OsStr; 9] = [
        "-v".as_ref(),
        "error".as_ref(),
        "-count_packets".as_ref(),
        "-show_format".as_ref(),
        "-show_streams".as_ref(),
        "-print_format".as_ref(),
        "json".as_ref(),
        "--".as_ref(),
        path.as_os_str(),
    ];
    let out = crate::cmd::run("ffprobe", &args)?;
    parse_ffprobe(&String::from_utf8_lossy(&out)).map_err(|e| match e {
        Error::NoVideoStream(_) => Error::NoVideoStream(path.to_path_buf()),
        other => other,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn video_json(extra_stream: &str, r: &str, avg: &str, packets: &str) -> String {
        format!(
            r#"{{"streams":[{{"codec_type":"video","codec_name":"h264","width":1920,"height":1080,
            "r_frame_rate":"{r}","avg_frame_rate":"{avg}","nb_read_packets":"{packets}"{extra_stream}}},
            {{"codec_type":"audio","codec_name":"aac"}}],
            "format":{{"duration":"10.000000","start_time":"0.000000"}}}}"#
        )
    }

    #[test]
    fn parse_rate_handles_fractions_and_unknown() {
        assert!((parse_rate("30000/1001").unwrap() - 29.97003).abs() < 1e-4);
        assert_eq!(parse_rate("25/1"), Some(25.0));
        assert_eq!(parse_rate("0/0"), None);
        assert_eq!(parse_rate(""), None);
        assert_eq!(parse_rate("abc"), None);
    }

    #[test]
    fn parses_basic_fields() {
        let m = parse_ffprobe(&video_json("", "25/1", "25/1", "250")).unwrap();
        assert_eq!(m.duration_s, 10.0);
        assert_eq!(m.start_time_s, 0.0);
        assert_eq!(m.fps, Some(25.0));
        assert!(!m.vfr);
        assert_eq!((m.width, m.height), (1920, 1080));
        assert_eq!(m.rotation, 0);
        assert_eq!(m.video_codec, "h264");
        assert_eq!(m.audio_tracks, 1);
        assert_eq!(m.display_dims(), (1920, 1080));
    }

    #[test]
    fn negative_display_matrix_rotation_is_normalised_and_swaps_dims() {
        let extra = r#","side_data_list":[{"side_data_type":"Display Matrix","rotation":-90}]"#;
        let m = parse_ffprobe(&video_json(extra, "30/1", "30/1", "300")).unwrap();
        assert_eq!(m.rotation, 270);
        assert_eq!(m.display_dims(), (1080, 1920));
    }

    #[test]
    fn rotate_tag_is_used_when_no_side_data() {
        let extra = r#","tags":{"rotate":"180"}"#;
        let m = parse_ffprobe(&video_json(extra, "30/1", "30/1", "300")).unwrap();
        assert_eq!(m.rotation, 180);
        assert_eq!(m.display_dims(), (1920, 1080));
    }

    #[test]
    fn fps_falls_back_to_packet_count_and_detects_vfr() {
        // Matroska sering tidak punya avg_frame_rate: 200 paket / 10 s = 20 fps, r = 30 → vfr.
        let m = parse_ffprobe(&video_json("", "30/1", "0/0", "200")).unwrap();
        assert_eq!(m.fps, Some(20.0));
        assert!(m.vfr);
    }

    #[test]
    fn small_rate_difference_is_not_vfr() {
        let m = parse_ffprobe(&video_json("", "30000/1001", "29.97/1", "300")).unwrap();
        assert!(!m.vfr);
    }

    #[test]
    fn duration_falls_back_to_longest_stream() {
        let json = r#"{"streams":[{"codec_type":"video","codec_name":"h264","width":4,"height":4,
            "r_frame_rate":"1/1","avg_frame_rate":"1/1","duration":"3.5"},
            {"codec_type":"audio","codec_name":"aac","duration":"4.25"}],"format":{}}"#;
        let m = parse_ffprobe(json).unwrap();
        assert_eq!(m.duration_s, 4.25);
        assert_eq!(m.start_time_s, 0.0);
    }

    #[test]
    fn attached_cover_art_is_not_the_video_stream() {
        let json = r#"{"streams":[{"codec_type":"video","codec_name":"mjpeg","width":600,"height":600,
            "disposition":{"attached_pic":1}},{"codec_type":"audio","codec_name":"mp3"}],
            "format":{"duration":"100"}}"#;
        assert!(matches!(parse_ffprobe(json), Err(Error::NoVideoStream(_))));
    }

    #[test]
    fn audio_only_is_an_error() {
        let json =
            r#"{"streams":[{"codec_type":"audio","codec_name":"aac"}],"format":{"duration":"1"}}"#;
        assert!(matches!(parse_ffprobe(json), Err(Error::NoVideoStream(_))));
    }

    #[test]
    fn garbage_is_a_json_error() {
        assert!(parse_ffprobe("bukan json").is_err());
    }
}
