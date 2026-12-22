//! Video panjang dua tahap (Fase 4).
//!
//! Tahap 1 (`overview`): seluruh video per potongan 5 menit, frame resolusi
//! rendah, dan pertanyaan pengguna; model diminta menunjuk rentang waktu yang
//! relevan dalam JSON. Tahap 2 (`detail`): hanya segmen di rentang itu, pada
//! resolusi penuh, dengan pertanyaan yang sama.

use crate::pack::PackOptions;
use crate::timeline::Timeline;
use crate::{Error, Result};

/// Video lebih panjang dari ini sebaiknya dua tahap (sekitar 20 menit).
pub const LONG_VIDEO_S: f64 = 1200.0;
/// Panjang potongan tahap 1.
pub const CHUNK_S: f64 = 300.0;
/// Sisi panjang frame tahap 1.
pub const OVERVIEW_LONG_SIDE: u32 = 512;
/// Anggaran bawaan tahap 1.
pub const OVERVIEW_BUDGET: u64 = 60_000;
/// Rentang paling banyak yang diminta dari model.
pub const MAX_RANGES: usize = 5;
/// Tambahan sebelum dan sesudah tiap rentang tahap 2.
pub const DETAIL_PAD_S: f64 = 5.0;

/// Apakah video sebaiknya diproses dua tahap.
pub fn is_long(timeline: &Timeline) -> bool {
    timeline.media.duration_s > LONG_VIDEO_S
}

/// Prompt tahap 1 untuk pertanyaan pengguna.
pub fn overview_prompt(question: &str) -> String {
    format!(
        "Ini tahap 1 dari 2 untuk video panjang: video dibagi per potongan 5 menit, \
         dengan frame resolusi rendah dan transkrip. Pertanyaan pengguna: {question}\n\n\
         Jawab singkat bila sudah bisa. Lalu, di baris terakhir, tulis rentang waktu \
         (detik dari awal video) yang perlu dilihat lebih teliti dengan resolusi penuh \
         untuk menjawab, paling banyak {MAX_RANGES} rentang, persis dalam format JSON ini: \
         {{\"rentang\": [[mulai_s, akhir_s], ...]}}"
    )
}

/// Opsi tahap 1 dari opsi pengguna: potongan 5 menit, frame paling besar 512 px.
pub fn overview_options(base: &PackOptions) -> PackOptions {
    PackOptions {
        prompt: overview_prompt(&base.prompt),
        chunk_s: Some(CHUNK_S),
        max_long_side: Some(OVERVIEW_LONG_SIDE),
        ..base.clone()
    }
}

/// Rentang waktu dari jawaban tahap 1: JSON `{"rentang": [[a, b], ...]}` (juga
/// `ranges`, atau objek `{"start_s", "end_s"}`), atau bila tidak ada JSON,
/// pasangan waktu seperti `12:30-14:05`, `750 s sampai 845 s`, `1:02:00-1:04:30`.
/// Dipotong ke `[0, duration_s]`, yang tumpang tindih digabung, terurut.
pub fn parse_ranges(text: &str, duration_s: f64) -> Result<Vec<(f64, f64)>> {
    let raw = json_ranges(text).unwrap_or_else(|| text_ranges(text));
    let mut ranges: Vec<(f64, f64)> = raw
        .into_iter()
        .map(|(a, b)| (a.max(0.0), b.min(duration_s)))
        .filter(|(a, b)| a.is_finite() && b.is_finite() && b > a)
        .collect();
    if ranges.is_empty() {
        return Err(Error::Parse(format!(
            "jawaban tahap 1 tidak berisi rentang waktu yang bisa dipakai \
             (di dalam 0 sampai {duration_s:.0} s); beri rentang sendiri dengan --ranges"
        )));
    }
    ranges.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut merged: Vec<(f64, f64)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    Ok(merged)
}

/// Rentang dari opsi `--ranges`: `600-660,12:30-14:05` (detik atau jam),
/// dipotong dan digabung seperti [`parse_ranges`].
pub fn parse_range_list(list: &str, duration_s: f64) -> Result<Vec<(f64, f64)>> {
    let mut json = Vec::new();
    for item in list.split(',').map(str::trim).filter(|i| !i.is_empty()) {
        let pair = item
            .split_once(" sampai ")
            .or_else(|| item.split_once('-'))
            .and_then(|(a, b)| Some((parse_time(a)?, parse_time(b)?)))
            .ok_or_else(|| {
                Error::InvalidOption(format!(
                    "rentang tidak terbaca: {item:?} (contoh: 600-660 atau 10:00-11:00)"
                ))
            })?;
        json.push(serde_json::json!([pair.0, pair.1]));
    }
    parse_ranges(
        &serde_json::json!({ "rentang": json }).to_string(),
        duration_s,
    )
}

/// Detik dari `90`, `90.5`, `90,5`, `12:30` atau `1:02:00`.
fn parse_time(s: &str) -> Option<f64> {
    let s = s.trim().trim_end_matches('s').trim().replace(',', ".");
    let mut total = 0.0;
    for part in s.split(':') {
        let v: f64 = part.trim().parse().ok()?;
        total = total * 60.0 + v;
    }
    total.is_finite().then_some(total)
}

fn time_value(v: &serde_json::Value) -> Option<f64> {
    v.as_f64().or_else(|| v.as_str().and_then(parse_time))
}

/// Rentang dari objek JSON terakhir di teks yang punya kunci `rentang` atau `ranges`.
fn json_ranges(text: &str) -> Option<Vec<(f64, f64)>> {
    let mut found = None;
    for (i, _) in text.match_indices('{') {
        let mut it =
            serde_json::Deserializer::from_str(&text[i..]).into_iter::<serde_json::Value>();
        let Some(Ok(v)) = it.next() else { continue };
        let Some(list) = v
            .get("rentang")
            .or_else(|| v.get("ranges"))
            .and_then(|r| r.as_array())
        else {
            continue;
        };
        let pairs = list
            .iter()
            .filter_map(|r| match r {
                serde_json::Value::Array(a) if a.len() == 2 => {
                    Some((time_value(&a[0])?, time_value(&a[1])?))
                }
                serde_json::Value::Object(o) => {
                    let get = |ks: &[&str]| ks.iter().find_map(|k| o.get(*k).and_then(time_value));
                    Some((
                        get(&["start_s", "start", "mulai_s"])?,
                        get(&["end_s", "end", "akhir_s"])?,
                    ))
                }
                _ => None,
            })
            .collect();
        found = Some(pairs);
    }
    found
}

/// Pasangan waktu dalam teks biasa: jam (`12:30-14:05`) atau detik dengan
/// satuan (`750 s sampai 845 s`).
fn text_ranges(text: &str) -> Vec<(f64, f64)> {
    use std::sync::OnceLock;
    static CLOCK: OnceLock<regex::Regex> = OnceLock::new();
    static SECS: OnceLock<regex::Regex> = OnceLock::new();
    let sep = r"\s*(?:-|–|—|sampai|hingga|s/d|to)\s*";
    let clock = CLOCK.get_or_init(|| {
        // `\b` di depan: `125:30` tidak boleh terbaca `25:30`.
        let t = r"\b(\d{1,3}(?::\d{2}){1,2}(?:[.,]\d+)?)";
        regex::Regex::new(&format!("{t}{sep}{t}")).expect("regex jam")
    });
    let secs = SECS.get_or_init(|| {
        let n = r"\b(\d+(?:[.,]\d+)?)";
        regex::Regex::new(&format!(r"{n}\s*s?{sep}{n}\s*s\b")).expect("regex detik")
    });
    let mut out = Vec::new();
    for c in clock.captures_iter(text) {
        if let (Some(a), Some(b)) = (parse_time(&c[1]), parse_time(&c[2])) {
            out.push((a, b));
        }
    }
    let rest = clock.replace_all(text, " ");
    for c in secs.captures_iter(&rest) {
        if let (Some(a), Some(b)) = (parse_time(&c[1]), parse_time(&c[2])) {
            out.push((a, b));
        }
    }
    out
}

/// Timeline yang hanya berisi segmen yang menyentuh salah satu rentang
/// (diperlebar `pad_s` di kedua sisi). Id segmen dan media tidak berubah.
pub fn restrict(timeline: &Timeline, ranges: &[(f64, f64)], pad_s: f64) -> Result<Timeline> {
    let segments: Vec<_> = timeline
        .segments
        .iter()
        .filter(|s| {
            ranges
                .iter()
                .any(|&(a, b)| s.end_s > a - pad_s && s.start_s < b + pad_s)
        })
        .cloned()
        .collect();
    if segments.is_empty() {
        return Err(Error::InvalidOption(format!(
            "tidak ada segmen di rentang {}",
            fmt_ranges(ranges)
        )));
    }
    Ok(Timeline {
        segments,
        ..timeline.clone()
    })
}

fn fmt_ranges(ranges: &[(f64, f64)]) -> String {
    ranges
        .iter()
        .map(|(a, b)| format!("{a:.1} s sampai {b:.1} s"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Prompt tahap 2: pertanyaan pengguna dan bagian video yang dikirim.
pub fn detail_prompt(question: &str, ranges: &[(f64, f64)]) -> String {
    format!(
        "Ini tahap 2: hanya bagian video {} yang dikirim, pada resolusi penuh. \
         Pertanyaan pengguna: {question}",
        fmt_ranges(ranges)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timeline::{MediaSection, Segment};

    fn tl(duration: f64, seg_s: f64) -> Timeline {
        let n = (duration / seg_s).ceil() as u32;
        Timeline {
            version: "0.3".into(),
            media: MediaSection {
                file: "panjang.mp4".into(),
                duration_s: duration,
                width: 1280,
                height: 720,
                ..Default::default()
            },
            speakers: Vec::new(),
            segments: (0..n)
                .map(|i| Segment {
                    id: i,
                    shot_id: i,
                    start_s: i as f64 * seg_s,
                    end_s: ((i + 1) as f64 * seg_s).min(duration),
                    ..Default::default()
                })
                .collect(),
        }
    }

    #[test]
    fn json_ranges_are_read_clipped_sorted_and_merged() {
        let text = "Pembicara membahas harga di dua tempat.\n{\"rentang\": [[900, 960], [100.5, 130], [120, 150], [3500, 4000]]}";
        assert_eq!(
            parse_ranges(text, 3600.0).unwrap(),
            vec![(100.5, 150.0), (900.0, 960.0), (3500.0, 3600.0)]
        );
        let objs = r#"```json
{"ranges": [{"start_s": 10, "end_s": 20}]}
```"#;
        assert_eq!(parse_ranges(objs, 60.0).unwrap(), vec![(10.0, 20.0)]);
    }

    #[test]
    fn clock_times_are_read_without_json() {
        let text = "Lihat 12:30-14:05 dan juga 1:02:00 sampai 1:04:30, serta 30 s - 45 s.";
        assert_eq!(
            parse_ranges(text, 7200.0).unwrap(),
            vec![(30.0, 45.0), (750.0, 845.0), (3720.0, 3870.0)]
        );
    }

    #[test]
    fn range_list_option() {
        assert_eq!(
            parse_range_list("600-660, 10:30-11:00", 3600.0).unwrap(),
            vec![(600.0, 660.0)]
        );
        assert_eq!(
            parse_range_list("1:00:00-1:00:30,5-9.5", 7200.0).unwrap(),
            vec![(5.0, 9.5), (3600.0, 3630.0)]
        );
        assert!(parse_range_list("abc", 60.0).is_err());
        assert!(parse_range_list("", 60.0).is_err());
    }

    #[test]
    fn minutes_past_99_are_not_cut() {
        assert_eq!(
            parse_ranges("lihat 125:30-127:00", 9000.0).unwrap(),
            vec![(7530.0, 7620.0)]
        );
    }

    #[test]
    fn no_usable_range_is_an_error() {
        for text in [
            "Tidak ada bagian yang relevan.",
            "{\"rentang\": []}",
            "{\"rentang\": [[50, 40]]}",
            "{\"rentang\": [[5000, 6000]]}",
        ] {
            let e = parse_ranges(text, 3600.0).unwrap_err().to_string();
            assert!(e.contains("rentang"), "{text}: {e}");
        }
    }

    #[test]
    fn restrict_keeps_touching_segments_with_padding() {
        let t = tl(3600.0, 30.0);
        let r = restrict(&t, &[(100.0, 130.0), (1000.0, 1001.0)], 5.0).unwrap();
        let ids: Vec<u32> = r.segments.iter().map(|s| s.id).collect();
        // 95..135 menyentuh segmen 3 (90-120) dan 4 (120-150); 995..1006 menyentuh 33.
        assert_eq!(ids, vec![3, 4, 33]);
        assert_eq!(r.media, t.media);
        assert!(restrict(&t, &[(4000.0, 4100.0)], 5.0).is_err());
    }

    #[test]
    fn overview_options_and_prompts() {
        let base = PackOptions {
            model: "m".into(),
            prompt: "Kapan harga disebut?".into(),
            ..PackOptions::default()
        };
        let o = overview_options(&base);
        assert_eq!(o.chunk_s, Some(CHUNK_S));
        assert_eq!(o.max_long_side, Some(OVERVIEW_LONG_SIDE));
        assert!(o.prompt.contains("Kapan harga disebut?"));
        assert!(o.prompt.contains("\"rentang\""));
        let d = detail_prompt("Kapan harga disebut?", &[(750.0, 845.0)]);
        assert!(d.contains("750") && d.contains("845") && d.contains("Kapan harga disebut?"));
        assert!(is_long(&tl(1500.0, 30.0)) && !is_long(&tl(600.0, 30.0)));
    }

    #[test]
    fn overview_request_has_chunk_headers_and_small_frames() {
        use crate::timeline::FrameRef;
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("frames")).unwrap();
        let mut t = tl(900.0, 150.0);
        let img = image::RgbImage::from_pixel(1280, 720, image::Rgb([10, 200, 90]));
        for s in &mut t.segments {
            let rel = format!("frames/{:06}_00.jpg", s.id);
            img.save(dir.path().join(&rel)).unwrap();
            s.frames.push(FrameRef {
                t_s: s.start_s + 1.0,
                path: rel,
                w: 1280,
                h: 720,
                reason: "awal_shot".into(),
            });
        }
        let base = PackOptions {
            model: "m".into(),
            prompt: "Apa isinya?".into(),
            ..PackOptions::default()
        };
        let (body, stats) = crate::pack::build_claude_request_budget(
            &t,
            dir.path(),
            &overview_options(&base),
            OVERVIEW_BUDGET,
        )
        .unwrap();
        let texts: Vec<String> = body["messages"][0]["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|b| b["text"].as_str().map(str::to_string))
            .collect();
        let headers: Vec<&String> = texts
            .iter()
            .filter(|t| t.starts_with("=== Potongan"))
            .collect();
        assert_eq!(headers.len(), 3, "{headers:?}");
        assert_eq!(headers[1], "=== Potongan 2: 300 s sampai 600 s ===");
        assert_eq!(stats.images, 6);
        // Semua frame 512x288: ⌈512/28⌉×⌈288/28⌉ = 19×11.
        assert_eq!(stats.image_tokens_est, 6 * 19 * 11);
    }
}
