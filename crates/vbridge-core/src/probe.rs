//! M0 Probe: baca info media lewat ffprobe.

use std::ffi::OsStr;
use std::path::Path;

use crate::{Error, Result};

/// Info dasar media yang dipakai modul lain.
#[derive(Debug, Clone, PartialEq)]
pub struct MediaInfo {
    /// Durasi file dalam detik (bisa lebih panjang dari videonya bila audio lebih panjang).
    pub duration_s: f64,
    /// Detik (dari awal file) saat jalur video berakhir; frame hanya ada sebelum titik ini.
    pub video_end_s: f64,
    /// Cap waktu awal file (`format.start_time`); titik nol semua waktu bridge.
    pub start_time_s: f64,
    /// Indeks stream video yang dipakai (indeks ffprobe, untuk `-map 0:<indeks>`).
    pub video_stream: usize,
    /// Frame per detik rata-rata, bila bisa diketahui.
    pub fps: Option<f64>,
    /// Frame rate variabel.
    pub vfr: bool,
    /// Lebar frame yang di-encode (sebelum rotasi dan koreksi piksel).
    pub width: u32,
    /// Tinggi frame yang di-encode (sebelum rotasi).
    pub height: u32,
    /// Rasio aspek piksel (lebar/tinggi satu piksel); 1 untuk piksel persegi.
    pub sample_aspect_ratio: f64,
    /// Rotasi tampilan berlawanan arah jarum jam (konvensi display matrix ffprobe),
    /// dinormalkan ke 0, 90, 180 atau 270.
    pub rotation: i32,
    pub video_codec: String,
    pub audio_tracks: u32,
}

impl MediaInfo {
    /// Lebar dan tinggi seperti yang terlihat di pemutar
    /// (piksel tidak persegi dikoreksi, rotasi diterapkan).
    pub fn display_dims(&self) -> (u32, u32) {
        let w = ((self.width as f64) * self.sample_aspect_ratio)
            .round()
            .max(1.0) as u32;
        if self.rotation % 180 == 90 {
            (self.height, w)
        } else {
            (w, self.height)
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

/// `"00:01:02.500000000"` (tag DURATION Matroska) menjadi detik.
fn parse_hms(s: &str) -> Option<f64> {
    let mut total = 0.0;
    for part in s.trim().split(':') {
        total = total * 60.0 + part.parse::<f64>().ok()?;
    }
    total.is_finite().then_some(total)
}

fn stream_duration(stream: &serde_json::Value) -> Option<f64> {
    num(&stream["duration"]).or_else(|| stream["tags"]["DURATION"].as_str().and_then(parse_hms))
}

fn rotation_of(stream: &serde_json::Value) -> i32 {
    let from_side = stream["side_data_list"]
        .as_array()
        .into_iter()
        .flatten()
        .find_map(|d| num(&d["rotation"]));
    // Tag lama `rotate` searah jarum jam, jadi dibalik tandanya.
    let raw = from_side
        .or_else(|| num(&stream["tags"]["rotate"]).map(|r| -r))
        .unwrap_or(0.0);
    let r = (raw.round() as i64).rem_euclid(360) as i32;
    // Hanya kelipatan 90 yang berarti untuk dimensi tampilan.
    ((r + 45) / 90 % 4) * 90
}

fn is_cover(s: &serde_json::Value) -> bool {
    num(&s["disposition"]["attached_pic"]) == Some(1.0)
}

fn find_video(v: &serde_json::Value) -> Option<&serde_json::Value> {
    v["streams"]
        .as_array()?
        .iter()
        .find(|s| s["codec_type"] == "video" && !is_cover(s))
}

/// Uraikan keluaran `ffprobe -print_format json -show_format -show_streams -count_packets`.
///
/// `packet_end_s` adalah akhir paket video terakhir (detik dari awal file), dipakai bila
/// file tidak mencatat durasi (misalnya WebM hasil rekaman langsung).
pub fn parse_ffprobe(json: &str, packet_end_s: Option<f64>) -> Result<MediaInfo> {
    let v: serde_json::Value = serde_json::from_str(json)?;
    let streams = v["streams"].as_array().cloned().unwrap_or_default();
    let video = find_video(&v).ok_or_else(|| Error::NoVideoStream(Default::default()))?;
    let audio_tracks = streams
        .iter()
        .filter(|s| s["codec_type"] == "audio")
        .count() as u32;

    let start_time_s = num(&v["format"]["start_time"]).unwrap_or(0.0);
    let video_dur = stream_duration(video).map(|d| {
        let offset = num(&video["start_time"]).map_or(0.0, |s| (s - start_time_s).max(0.0));
        offset + d
    });
    let duration_s = num(&v["format"]["duration"])
        .or_else(|| streams.iter().filter_map(stream_duration).reduce(f64::max))
        .or(packet_end_s)
        .ok_or_else(|| Error::Parse("durasi tidak diketahui".into()))?;
    let video_end_s = video_dur
        .or(packet_end_s)
        .unwrap_or(duration_s)
        .min(duration_s);

    let nominal = video["r_frame_rate"].as_str().and_then(parse_rate);
    let average = video["avg_frame_rate"]
        .as_str()
        .and_then(parse_rate)
        .or_else(|| {
            let packets = num(&video["nb_read_packets"])?;
            (packets > 0.0 && video_end_s > 0.0).then(|| packets / video_end_s)
        });
    let vfr = match (nominal, average) {
        (Some(n), Some(a)) => (n - a).abs() / n > VFR_TOLERANCE,
        _ => false,
    };
    let sample_aspect_ratio = video["sample_aspect_ratio"]
        .as_str()
        .map(|s| s.replace(':', "/"))
        .and_then(|s| parse_rate(&s))
        .unwrap_or(1.0);

    let dim = |k: &str| {
        num(&video[k])
            .map(|x| x as u32)
            .filter(|&x| x > 0)
            .ok_or_else(|| Error::Parse(format!("{k} video tidak diketahui")))
    };
    Ok(MediaInfo {
        duration_s,
        video_end_s,
        start_time_s,
        video_stream: num(&video["index"]).map_or(0, |i| i as usize),
        fps: average.or(nominal),
        vfr,
        width: dim("width")?,
        height: dim("height")?,
        sample_aspect_ratio,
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
    let input = crate::cmd::input(path);
    let a = |s: &'static str| -> &OsStr { s.as_ref() };
    let out = crate::cmd::run(
        "ffprobe",
        &[
            a("-v"),
            a("error"),
            a("-count_packets"),
            a("-show_format"),
            a("-show_streams"),
            a("-print_format"),
            a("json"),
            &input,
        ],
    )?;
    let json = String::from_utf8_lossy(&out);
    let with_path = |e: Error| match e {
        Error::NoVideoStream(_) => Error::NoVideoStream(path.to_path_buf()),
        other => other,
    };
    // Pindai paket hanya bila jalur video tidak mencatat durasinya.
    let v: serde_json::Value = serde_json::from_str(&json)?;
    let video = find_video(&v).ok_or_else(|| Error::NoVideoStream(path.to_path_buf()))?;
    let packet_end = if stream_duration(video).is_none() {
        let index = num(&video["index"]).map_or(0, |i| i as usize);
        let start = num(&v["format"]["start_time"]).unwrap_or(0.0);
        last_packet_end(&input, index)?.map(|end| end - start)
    } else {
        None
    };
    parse_ffprobe(&json, packet_end).map_err(with_path)
}

/// Akhir paket terakhir stream `index` (pts + durasi), dalam detik absolut.
fn last_packet_end(input: &OsStr, index: usize) -> Result<Option<f64>> {
    let select = index.to_string();
    let a = |s: &'static str| -> &OsStr { s.as_ref() };
    let out = crate::cmd::run(
        "ffprobe",
        &[
            a("-v"),
            a("error"),
            a("-select_streams"),
            select.as_ref(),
            a("-show_entries"),
            a("packet=pts_time,duration_time"),
            a("-of"),
            a("csv=p=0"),
            input,
        ],
    )?;
    Ok(String::from_utf8_lossy(&out)
        .lines()
        .filter_map(|l| {
            let mut it = l.split(',');
            let pts: f64 = it.next()?.trim().parse().ok()?;
            let dur: f64 = it.next().and_then(|d| d.trim().parse().ok()).unwrap_or(0.0);
            Some(pts + dur)
        })
        .filter(|x| x.is_finite())
        .reduce(f64::max))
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

    fn parse_ffprobe_t(json: &str) -> Result<MediaInfo> {
        parse_ffprobe(json, None)
    }

    #[test]
    fn rotate_tag_is_clockwise_so_it_is_negated() {
        // Tag lama `rotate` searah jarum jam; display matrix berlawanan arah.
        let extra = r#","tags":{"rotate":"90"}"#;
        let m = parse_ffprobe_t(&video_json(extra, "30/1", "30/1", "300")).unwrap();
        assert_eq!(m.rotation, 270);
        assert_eq!(m.display_dims(), (1080, 1920));
    }

    #[test]
    fn anamorphic_width_is_stretched_by_sample_aspect_ratio() {
        let json = r#"{"streams":[{"index":0,"codec_type":"video","codec_name":"mpeg2video",
            "width":720,"height":576,"sample_aspect_ratio":"64:45",
            "r_frame_rate":"25/1","avg_frame_rate":"25/1"}],"format":{"duration":"2"}}"#;
        let m = parse_ffprobe(json, None).unwrap();
        assert_eq!(m.display_dims(), (1024, 576));
        let rotated = MediaInfo { rotation: 90, ..m };
        assert_eq!(rotated.display_dims(), (576, 1024));
    }

    #[test]
    fn unknown_sample_aspect_ratio_means_square_pixels() {
        for sar in ["0:1", "N/A", "1:1"] {
            let json = format!(
                r#"{{"streams":[{{"codec_type":"video","codec_name":"h264","width":640,"height":480,
                "sample_aspect_ratio":"{sar}","r_frame_rate":"25/1"}}],"format":{{"duration":"2"}}}}"#
            );
            assert_eq!(
                parse_ffprobe(&json, None).unwrap().display_dims(),
                (640, 480),
                "{sar}"
            );
        }
    }

    #[test]
    fn remembers_index_of_the_real_video_stream() {
        let json = r#"{"streams":[{"index":0,"codec_type":"video","codec_name":"mjpeg","width":600,"height":600,
            "disposition":{"attached_pic":1}},
            {"index":1,"codec_type":"video","codec_name":"h264","width":640,"height":360,"r_frame_rate":"25/1"}],
            "format":{"duration":"10"}}"#;
        let m = parse_ffprobe(json, None).unwrap();
        assert_eq!(m.video_stream, 1);
        assert_eq!((m.width, m.height), (640, 360));
    }

    #[test]
    fn video_end_comes_from_the_video_stream_not_the_audio() {
        let json = r#"{"streams":[{"index":0,"codec_type":"video","codec_name":"h264","width":4,"height":4,
            "r_frame_rate":"25/1","start_time":"0.000","duration":"2.000"},
            {"index":1,"codec_type":"audio","codec_name":"aac","duration":"6.000"}],
            "format":{"duration":"6.000","start_time":"0.000"}}"#;
        let m = parse_ffprobe(json, None).unwrap();
        assert_eq!(m.duration_s, 6.0);
        assert_eq!(m.video_end_s, 2.0);
    }

    #[test]
    fn video_end_uses_start_offset_and_matroska_duration_tag() {
        let json = r#"{"streams":[{"index":0,"codec_type":"video","codec_name":"h264","width":4,"height":4,
            "r_frame_rate":"25/1","start_time":"1.500","tags":{"DURATION":"00:00:02.500000000"}}],
            "format":{"duration":"5.0","start_time":"1.000"}}"#;
        let m = parse_ffprobe(json, None).unwrap();
        assert!((m.video_end_s - 3.0).abs() < 1e-9, "{}", m.video_end_s);
    }

    #[test]
    fn video_end_never_exceeds_duration() {
        let json = r#"{"streams":[{"index":0,"codec_type":"video","codec_name":"h264","width":4,"height":4,
            "r_frame_rate":"25/1","duration":"2.04"}],"format":{"duration":"2.0"}}"#;
        assert_eq!(parse_ffprobe(json, None).unwrap().video_end_s, 2.0);
    }

    #[test]
    fn packet_scan_supplies_missing_duration() {
        let json = r#"{"streams":[{"index":0,"codec_type":"video","codec_name":"vp8","width":4,"height":4,
            "r_frame_rate":"25/1"}],"format":{}}"#;
        let m = parse_ffprobe(json, Some(3.0)).unwrap();
        assert_eq!((m.duration_s, m.video_end_s), (3.0, 3.0));
        assert!(parse_ffprobe(json, None).is_err());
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
        let m = parse_ffprobe_t(&video_json("", "25/1", "25/1", "250")).unwrap();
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
        let m = parse_ffprobe_t(&video_json(extra, "30/1", "30/1", "300")).unwrap();
        assert_eq!(m.rotation, 270);
        assert_eq!(m.display_dims(), (1080, 1920));
    }

    #[test]
    fn rotate_tag_is_used_when_no_side_data() {
        let extra = r#","tags":{"rotate":"180"}"#;
        let m = parse_ffprobe_t(&video_json(extra, "30/1", "30/1", "300")).unwrap();
        assert_eq!(m.rotation, 180);
        assert_eq!(m.display_dims(), (1920, 1080));
    }

    #[test]
    fn fps_falls_back_to_packet_count_and_detects_vfr() {
        // Matroska sering tidak punya avg_frame_rate: 200 paket / 10 s = 20 fps, r = 30 → vfr.
        let m = parse_ffprobe_t(&video_json("", "30/1", "0/0", "200")).unwrap();
        assert_eq!(m.fps, Some(20.0));
        assert!(m.vfr);
    }

    #[test]
    fn small_rate_difference_is_not_vfr() {
        let m = parse_ffprobe_t(&video_json("", "30000/1001", "29.97/1", "300")).unwrap();
        assert!(!m.vfr);
    }

    #[test]
    fn duration_falls_back_to_longest_stream() {
        let json = r#"{"streams":[{"codec_type":"video","codec_name":"h264","width":4,"height":4,
            "r_frame_rate":"1/1","avg_frame_rate":"1/1","duration":"3.5"},
            {"codec_type":"audio","codec_name":"aac","duration":"4.25"}],"format":{}}"#;
        let m = parse_ffprobe(json, None).unwrap();
        assert_eq!(m.duration_s, 4.25);
        assert_eq!(m.start_time_s, 0.0);
    }

    #[test]
    fn attached_cover_art_is_not_the_video_stream() {
        let json = r#"{"streams":[{"codec_type":"video","codec_name":"mjpeg","width":600,"height":600,
            "disposition":{"attached_pic":1}},{"codec_type":"audio","codec_name":"mp3"}],
            "format":{"duration":"100"}}"#;
        assert!(matches!(
            parse_ffprobe(json, None),
            Err(Error::NoVideoStream(_))
        ));
    }

    #[test]
    fn audio_only_is_an_error() {
        let json =
            r#"{"streams":[{"codec_type":"audio","codec_name":"aac"}],"format":{"duration":"1"}}"#;
        assert!(matches!(
            parse_ffprobe(json, None),
            Err(Error::NoVideoStream(_))
        ));
    }

    #[test]
    fn garbage_is_a_json_error() {
        assert!(parse_ffprobe("bukan json", None).is_err());
    }
}
