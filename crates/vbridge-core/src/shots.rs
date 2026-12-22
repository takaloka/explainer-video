//! M3 Deteksi shot dengan filter `scdet` FFmpeg.

use std::ffi::OsStr;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::cmd::run;
use crate::{Error, Result};

/// Ambang `scdet` bawaan FFmpeg.
pub const DEFAULT_THRESHOLD: f64 = 10.0;

/// Skor di bawah ambang tetap dihitung potongan bila setinggi ini dan
/// terisolasi: paling sedikit [`ISOLATED_RATIO`] kali skor tertinggi frame lain
/// dalam [`ISOLATED_WINDOW_S`]. Menangkap potongan antar klip yang komposisinya
/// mirip (skor 5 sampai 9 pada video asli) tanpa menangkap gulir layar atau
/// gerak cepat, yang skornya tinggi berturut-turut. Dikalibrasi dengan set
/// video asli `eval/` (lihat README).
pub const ISOLATED_MIN_SCORE: f64 = 5.0;
pub const ISOLATED_RATIO: f64 = 3.0;
pub const ISOLATED_WINDOW_S: f64 = 1.0;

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

/// Ambil (waktu, skor) setiap frame dari keluaran `metadata=mode=print` setelah `scdet`.
pub fn parse_scdet_scores(output: &str) -> Vec<(f64, f64)> {
    let mut current: Option<f64> = None;
    let mut out = Vec::new();
    for line in output.lines() {
        let line = line.trim();
        if line.starts_with("frame:") {
            current = line
                .split_whitespace()
                .find_map(|tok| tok.strip_prefix("pts_time:"))
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| v.is_finite());
        } else if let Some(v) = line.strip_prefix("lavfi.scd.score=")
            && let (Some(t), Ok(score)) = (current.take(), v.parse::<f64>())
            && score.is_finite()
        {
            out.push((t, score));
        }
    }
    out
}

/// Waktu potongan dari skor per frame: skor ≥ `threshold`, atau skor rendah
/// yang terisolasi (lihat [`ISOLATED_MIN_SCORE`]).
pub fn cuts_from_scores(frames: &[(f64, f64)], threshold: f64) -> Vec<f64> {
    let mut cuts = Vec::new();
    let mut lo = 0;
    for (i, &(t, s)) in frames.iter().enumerate() {
        while frames[lo].0 < t - ISOLATED_WINDOW_S {
            lo += 1;
        }
        if s >= threshold {
            cuts.push(t);
            continue;
        }
        if s < ISOLATED_MIN_SCORE.min(threshold) {
            continue;
        }
        let neighbours = frames[lo..]
            .iter()
            .enumerate()
            .take_while(|(_, f)| f.0 <= t + ISOLATED_WINDOW_S)
            .filter(|(j, _)| lo + j != i)
            .map(|(_, f)| f.1)
            .fold(0.0f64, f64::max);
        if s >= ISOLATED_RATIO * neighbours {
            cuts.push(t);
        }
    }
    cuts
}

/// Dissolve yang lebih dekat dari ini ke potongan keras, atau ke dissolve
/// berikutnya, dianggap peristiwa yang sama.
pub const GRADUAL_MERGE_S: f64 = 1.0;

/// Gabungkan potongan keras dengan pusat dissolve `(waktu, kekuatan)`:
/// dissolve yang berurutan menjadi satu (yang terkuat), dan dissolve di dekat
/// potongan keras dibuang.
pub fn add_gradual(cuts: &[f64], gradual: &[(f64, f32)]) -> Vec<f64> {
    let mut groups: Vec<(f64, f32, f64)> = Vec::new(); // (waktu terbaik, kekuatan, waktu terakhir)
    for &(t, s) in gradual {
        match groups.last_mut() {
            Some(g) if t - g.2 <= GRADUAL_MERGE_S => {
                if s > g.1 {
                    (g.0, g.1) = (t, s);
                }
                g.2 = t;
            }
            _ => groups.push((t, s, t)),
        }
    }
    let mut out: Vec<f64> = cuts.to_vec();
    for (t, _, _) in groups {
        if cuts.iter().all(|c| (c - t).abs() > GRADUAL_MERGE_S) {
            out.push(t);
        }
    }
    out.sort_by(f64::total_cmp);
    out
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
    detect_cuts_with(path, stream, threshold, crate::gpu::Hwaccel::None)
}

/// Seperti [`detect_cuts`], dengan decode `hwaccel`.
pub fn detect_cuts_with(
    path: &Path,
    stream: usize,
    threshold: f64,
    hwaccel: crate::gpu::Hwaccel,
) -> Result<Vec<f64>> {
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
    // `-nostdin` boleh berulang; dipakai sebagai pengisi bila tanpa hwaccel.
    let hw = hwaccel.input_args();
    let out = run(
        "ffmpeg",
        &[
            a("-nostdin"),
            a("-hide_banner"),
            a("-loglevel"),
            a("error"),
            a(hw.first().copied().unwrap_or("-nostdin")),
            a(hw.get(1).copied().unwrap_or("-nostdin")),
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
    Ok(cuts_from_scores(
        &parse_scdet_scores(&String::from_utf8_lossy(&out)),
        threshold,
    ))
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

    fn frames(scores: &[f64], fps: f64) -> Vec<(f64, f64)> {
        scores
            .iter()
            .enumerate()
            .map(|(i, &s)| (i as f64 / fps, s))
            .collect()
    }

    #[test]
    fn parses_scores_of_every_frame() {
        assert_eq!(
            parse_scdet_scores(SAMPLE),
            vec![(0.0, 0.0), (2.0, 26.36), (2.04, 0.0), (4.04, 20.305)]
        );
    }

    #[test]
    fn score_at_threshold_is_always_a_cut() {
        let mut s = vec![0.2; 40];
        s[20] = 12.0;
        s[21] = 11.0;
        assert_eq!(cuts_from_scores(&frames(&s, 10.0), 10.0), vec![2.0, 2.1]);
    }

    #[test]
    fn isolated_low_score_is_a_cut() {
        // Potongan antar klip yang komposisinya mirip (video pengemudi): 5,8 di antara skor <= 0,6.
        let mut s = vec![0.3; 60];
        s[25] = 0.6;
        s[30] = 5.8;
        assert_eq!(cuts_from_scores(&frames(&s, 10.0), 10.0), vec![3.0]);
    }

    #[test]
    fn steady_scrolling_is_not_a_cut() {
        // Gulir layar: skor sekitar 5,7 berulang tiap frame.
        let s: Vec<f64> = (0..60).map(|i| 5.0 + (i % 3) as f64 * 0.4).collect();
        assert!(cuts_from_scores(&frames(&s, 4.0), 10.0).is_empty());
    }

    #[test]
    fn low_score_near_other_activity_is_not_a_cut() {
        // Kilau matahari: 4,7 dengan tetangga 3,4 dalam satu detik.
        let mut s = vec![0.1; 60];
        s[20] = 3.4;
        s[26] = 4.7;
        assert!(cuts_from_scores(&frames(&s, 10.0), 10.0).is_empty());
        // Di bawah skor minimal tetap bukan potongan walau terisolasi.
        let mut s = vec![0.0; 60];
        s[30] = 4.9;
        assert!(cuts_from_scores(&frames(&s, 10.0), 10.0).is_empty());
    }

    #[test]
    fn gradual_cuts_join_hard_cuts() {
        // Satu dissolve terbaca di beberapa frame berurutan: ambil yang terkuat.
        // Dissolve di dekat potongan keras sudah terwakili potongan itu.
        let got = add_gradual(
            &[10.0],
            &[
                (5.0, 0.2),
                (5.25, 0.3),
                (5.5, 0.1),
                (10.5, 0.4),
                (20.0, 0.1),
            ],
        );
        assert_eq!(got, vec![5.25, 10.0, 20.0]);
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
