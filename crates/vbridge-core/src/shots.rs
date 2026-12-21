//! M3 Deteksi shot dengan filter `scdet` FFmpeg.

use std::ffi::OsStr;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::cmd::run;
use crate::{Error, Result};

/// Ambang `scdet` bawaan FFmpeg.
pub const DEFAULT_THRESHOLD: f64 = 10.0;

/// Potongan lebih dekat dari ini ke tepi video atau ke potongan lain diabaikan.
pub const MIN_SHOT_S: f64 = 0.25;

/// Satu shot: rentang waktu tanpa potongan adegan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Shot {
    pub id: u32,
    pub start_s: f64,
    pub end_s: f64,
}

/// Ambil waktu potongan dari keluaran `metadata=mode=print` setelah `scdet`.
pub fn parse_scdet(output: &str) -> Vec<f64> {
    let mut current: Option<f64> = None;
    let mut cuts = Vec::new();
    for line in output.lines() {
        let line = line.trim();
        if line.starts_with("frame:") {
            current = line
                .split_whitespace()
                .find_map(|tok| tok.strip_prefix("pts_time:"))
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| v.is_finite());
        } else if line.starts_with("lavfi.scd.time=") {
            cuts.extend(current.take());
        }
    }
    cuts
}

/// Ubah daftar potongan menjadi shot yang menutup seluruh durasi.
pub fn shots_from_cuts(cuts: &[f64], duration_s: f64) -> Vec<Shot> {
    if !(duration_s.is_finite() && duration_s > 0.0) {
        return Vec::new();
    }
    let mut sorted: Vec<f64> = cuts.iter().copied().filter(|c| c.is_finite()).collect();
    sorted.sort_by(f64::total_cmp);
    let mut bounds = vec![0.0];
    for c in sorted {
        let prev = *bounds.last().unwrap();
        if c - prev >= MIN_SHOT_S && duration_s - c >= MIN_SHOT_S {
            bounds.push(c);
        }
    }
    bounds.push(duration_s);
    bounds
        .windows(2)
        .enumerate()
        .map(|(i, w)| Shot {
            id: i as u32,
            start_s: w[0],
            end_s: w[1],
        })
        .collect()
}

/// Jalankan `scdet` pada proxy kecil dari stream video `stream` (indeks ffprobe)
/// dan kembalikan waktu potongan (detik dari awal file).
pub fn detect_cuts(path: &Path, stream: usize, threshold: f64) -> Result<Vec<f64>> {
    if !(0.0..=100.0).contains(&threshold) {
        return Err(Error::InvalidOption(format!(
            "ambang scdet harus 0 sampai 100, bukan {threshold}"
        )));
    }
    if !path.exists() {
        return Err(Error::NotFound(path.to_path_buf()));
    }
    // Proxy lebar 160 px cukup untuk skor scdet dan jauh lebih cepat.
    // Cap waktu di filtergraph sudah dikurangi start_time file, jadi mulai dari 0.
    let filter = format!("scale=160:-2,scdet=threshold={threshold},metadata=mode=print:file=-");
    let input = crate::cmd::input(path);
    let map = format!("0:{stream}");
    let a = |s: &'static str| -> &OsStr { s.as_ref() };
    let out = run(
        "ffmpeg",
        &[
            a("-nostdin"),
            a("-hide_banner"),
            a("-loglevel"),
            a("error"),
            a("-i"),
            &input,
            a("-map"),
            map.as_ref(),
            a("-an"),
            a("-vf"),
            filter.as_ref(),
            a("-f"),
            a("null"),
            a("-"),
        ],
    )?;
    Ok(parse_scdet(&String::from_utf8_lossy(&out)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "frame:0    pts:0       pts_time:0
lavfi.scd.mafd=0.000
lavfi.scd.score=0.000
frame:50   pts:180000  pts_time:2
lavfi.scd.mafd=26.508
lavfi.scd.score=26.360
lavfi.scd.time=2
frame:51   pts:183600  pts_time:2.04
lavfi.scd.mafd=0.000
lavfi.scd.score=0.000
frame:100  pts:360000  pts_time:4.04
lavfi.scd.mafd=20.305
lavfi.scd.score=20.305
lavfi.scd.time=4.04
";

    fn spans(shots: &[Shot]) -> Vec<(u32, f64, f64)> {
        shots.iter().map(|s| (s.id, s.start_s, s.end_s)).collect()
    }

    #[test]
    fn parses_cut_times_from_frame_headers() {
        assert_eq!(parse_scdet(SAMPLE), vec![2.0, 4.04]);
    }

    #[test]
    fn parser_ignores_noise_and_empty_input() {
        assert!(parse_scdet("").is_empty());
        assert!(parse_scdet("frame:1 pts:1 pts_time:abc\nlavfi.scd.time=1\n").is_empty());
    }

    #[test]
    fn no_cuts_gives_one_full_shot() {
        assert_eq!(spans(&shots_from_cuts(&[], 10.0)), vec![(0, 0.0, 10.0)]);
    }

    #[test]
    fn cuts_split_the_duration() {
        assert_eq!(
            spans(&shots_from_cuts(&[4.0, 2.0], 6.0)),
            vec![(0, 0.0, 2.0), (1, 2.0, 4.0), (2, 4.0, 6.0)]
        );
    }

    #[test]
    fn cuts_near_edges_or_each_other_are_dropped() {
        assert_eq!(
            spans(&shots_from_cuts(&[0.1, 3.0, 3.1, 5.9, 7.0], 6.0)),
            vec![(0, 0.0, 3.0), (1, 3.0, 6.0)]
        );
    }

    #[test]
    fn zero_duration_gives_no_shots() {
        assert!(shots_from_cuts(&[], 0.0).is_empty());
    }
}
