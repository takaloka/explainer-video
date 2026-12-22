//! M1 proxy + M4 fitur visual: satu decode kecil abu-abu yang dialirkan,
//! lalu selisih frame (gerak), dHash (duplikat) dan kepadatan tepi (teks).

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::probe::MediaInfo;

/// Lebar proxy analisis.
pub const PROXY_WIDTH: u32 = 160;
/// Laju frame proxy.
pub const PROXY_FPS: f64 = 4.0;
/// Selisih frame di atas ini dihitung sebagai perubahan visual.
pub const CHANGE_DIFF: f32 = 0.02;
/// Gradien (0..255) di atas ini dihitung sebagai tepi tajam.
pub const EDGE_GRADIENT: u8 = 48;

/// Statistik satu frame proxy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameStat {
    /// Detik dari awal file.
    pub t_s: f64,
    /// Rerata |selisih| piksel ke frame proxy sebelumnya, 0..1 (frame pertama 0).
    pub diff: f32,
    /// dHash 64 bit.
    pub hash: u64,
    /// Porsi piksel bertepi tajam, 0..1.
    pub edges: f32,
    /// Porsi piksel yang persis sama dengan frame proxy sebelumnya, 0..1
    /// (frame pertama 0). Layar komputer hampir seluruhnya persis sama;
    /// kamera, bahkan yang diam, punya derau.
    pub still: f32,
    /// Porsi piksel yang sama persis dengan tetangga kanan dan bawahnya, 0..1.
    /// Grafis buatan komputer punya bidang warna rata; foto kamera hampir tidak.
    pub flat: f32,
    /// Gerak global dari frame proxy sebelumnya (frame pertama `None`).
    pub motion: Option<crate::motion::GlobalMotion>,
}

/// Fitur visual satu shot.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct VisualStats {
    /// Rerata selisih frame di dalam shot (tanpa frame pertama yang melintasi potongan).
    pub motion: f32,
    /// Porsi frame yang berubah lebih dari [`CHANGE_DIFF`].
    pub change_rate: f32,
    /// Perkiraan kepadatan teks dari kepadatan tepi (OCR baru di Fase 3).
    pub text_density: f32,
    /// Median [`FrameStat::still`] di dalam shot (tanpa frame pertama).
    pub still: f32,
    /// Median [`FrameStat::flat`] di dalam shot.
    pub flat: f32,
}

/// Rerata |a-b| per piksel, 0..1.
pub fn mean_abs_diff(a: &[u8], b: &[u8]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let sum: u64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| u64::from(x.abs_diff(*y)))
        .sum();
    (sum as f64 / (n as f64 * 255.0)) as f32
}

/// Porsi piksel yang nilainya persis sama, 0..1.
pub fn still_fraction(a: &[u8], b: &[u8]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    a.iter().zip(b).filter(|(x, y)| x == y).count() as f32 / n as f32
}

/// Porsi piksel (tanpa kolom kanan dan baris bawah) yang nilainya sama
/// persis dengan tetangga kanan dan bawahnya.
pub fn flat_fraction(gray: &[u8], w: usize, h: usize) -> f32 {
    if w < 2 || h < 2 || gray.len() < w * h {
        return 0.0;
    }
    let mut flat = 0usize;
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let p = gray[y * w + x];
            if p == gray[y * w + x + 1] && p == gray[(y + 1) * w + x] {
                flat += 1;
            }
        }
    }
    flat as f32 / ((w - 1) * (h - 1)) as f32
}

/// dHash: kecilkan ke 9×8 lalu bandingkan piksel bertetangga mendatar.
pub fn dhash(gray: &[u8], w: usize, h: usize) -> u64 {
    if w == 0 || h == 0 || gray.len() < w * h {
        return 0;
    }
    // Rerata area ke kisi 9×8.
    let mut small = [0f64; 72];
    for (cell, v) in small.iter_mut().enumerate() {
        let (cx, cy) = (cell % 9, cell / 9);
        let (x0, x1) = (cx * w / 9, ((cx + 1) * w / 9).max(cx * w / 9 + 1).min(w));
        let (y0, y1) = (cy * h / 8, ((cy + 1) * h / 8).max(cy * h / 8 + 1).min(h));
        let mut sum = 0u64;
        for y in y0..y1 {
            for x in x0..x1 {
                sum += u64::from(gray[y * w + x]);
            }
        }
        *v = sum as f64 / ((x1 - x0) * (y1 - y0)) as f64;
    }
    let mut hash = 0u64;
    for y in 0..8 {
        for x in 0..8 {
            hash <<= 1;
            if small[y * 9 + x] > small[y * 9 + x + 1] {
                hash |= 1;
            }
        }
    }
    hash
}

/// Jumlah bit yang berbeda.
pub fn hamming(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Porsi piksel dengan gradien mendatar atau tegak di atas [`EDGE_GRADIENT`].
pub fn edge_density(gray: &[u8], w: usize, h: usize) -> f32 {
    if w < 2 || h < 2 || gray.len() < w * h {
        return 0.0;
    }
    let mut strong = 0usize;
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let p = gray[y * w + x];
            let gx = p.abs_diff(gray[y * w + x + 1]);
            let gy = p.abs_diff(gray[(y + 1) * w + x]);
            if gx.max(gy) > EDGE_GRADIENT {
                strong += 1;
            }
        }
    }
    strong as f32 / ((w - 1) * (h - 1)) as f32
}

/// Ukuran proxy: lebar [`PROXY_WIDTH`], tinggi proporsional terhadap ukuran tampilan, genap.
pub fn proxy_dims(info: &MediaInfo) -> (u32, u32) {
    let (w, h) = info.display_dims();
    let h = (f64::from(PROXY_WIDTH) * f64::from(h) / f64::from(w.max(1)) / 2.0).round() as u32 * 2;
    (PROXY_WIDTH, h.max(2))
}

/// Decode proxy abu-abu [`PROXY_FPS`] fps dan hitung statistik tiap frame,
/// tanpa menampung frame.
pub fn proxy_stats(path: &Path, info: &MediaInfo) -> Result<Vec<FrameStat>> {
    use std::ffi::OsStr;

    if !path.exists() {
        return Err(crate::Error::NotFound(path.to_path_buf()));
    }
    let (w, h) = proxy_dims(info);
    let vf = format!("fps={PROXY_FPS},scale={w}:{h},setsar=1,format=gray");
    let input = crate::cmd::input(path);
    let map = format!("0:{}", info.video_stream);
    let a = |s: &'static str| -> &OsStr { s.as_ref() };
    let (w, h) = (w as usize, h as usize);
    let mut out: Vec<FrameStat> = Vec::new();
    let mut prev: Option<Vec<u8>> = None;
    crate::cmd::run_stream(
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
            vf.as_ref(),
            a("-f"),
            a("rawvideo"),
            a("-"),
        ],
        w * h,
        |frame| {
            out.push(FrameStat {
                t_s: out.len() as f64 / PROXY_FPS,
                diff: prev.as_deref().map_or(0.0, |p| mean_abs_diff(p, frame)),
                hash: dhash(frame, w, h),
                edges: edge_density(frame, w, h),
                still: prev.as_deref().map_or(0.0, |p| still_fraction(p, frame)),
                flat: flat_fraction(frame, w, h),
                motion: prev
                    .as_deref()
                    .map(|p| crate::motion::estimate(p, frame, w, h)),
            });
            match prev.as_mut() {
                Some(p) => p.copy_from_slice(frame),
                None => prev = Some(frame.to_vec()),
            }
            Ok(())
        },
    )?;
    Ok(out)
}

/// Ringkas statistik frame yang jatuh di `[start_s, end_s)`.
pub fn shot_visual(stats: &[FrameStat], start_s: f64, end_s: f64) -> VisualStats {
    let inside: Vec<&FrameStat> = stats
        .iter()
        .filter(|f| f.t_s >= start_s && f.t_s < end_s)
        .collect();
    if inside.is_empty() {
        return VisualStats::default();
    }
    let text_density = inside.iter().map(|f| f.edges).sum::<f32>() / inside.len() as f32;
    let mut flats: Vec<f32> = inside.iter().map(|f| f.flat).collect();
    flats.sort_by(|a, b| a.total_cmp(b));
    let flat = flats[flats.len() / 2];
    let diffs: Vec<f32> = inside.iter().skip(1).map(|f| f.diff).collect();
    if diffs.is_empty() {
        return VisualStats {
            text_density,
            flat,
            ..VisualStats::default()
        };
    }
    let n = diffs.len() as f32;
    let mut still: Vec<f32> = inside.iter().skip(1).map(|f| f.still).collect();
    still.sort_by(|a, b| a.total_cmp(b));
    VisualStats {
        motion: diffs.iter().sum::<f32>() / n,
        change_rate: diffs.iter().filter(|d| **d > CHANGE_DIFF).count() as f32 / n,
        text_density,
        still: still[still.len() / 2],
        flat,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stat(t_s: f64, diff: f32, edges: f32) -> FrameStat {
        FrameStat {
            t_s,
            diff,
            hash: 0,
            edges,
            still: 0.0,
            flat: 0.0,
            motion: None,
        }
    }

    #[test]
    fn identical_frames_have_zero_diff_and_inverse_frames_full() {
        assert_eq!(mean_abs_diff(&[10, 20, 30], &[10, 20, 30]), 0.0);
        assert!((mean_abs_diff(&[0, 255], &[255, 0]) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn dhash_is_stable_and_differs_for_different_images() {
        let (w, h) = (32, 16);
        let ramp: Vec<u8> = (0..w * h).map(|i| ((i % w) * 8) as u8).collect();
        let back: Vec<u8> = (0..w * h).map(|i| (255 - (i % w) * 8) as u8).collect();
        let brighter: Vec<u8> = ramp.iter().map(|p| p.saturating_add(3)).collect();
        assert_eq!(dhash(&ramp, w, h), dhash(&ramp, w, h));
        assert!(hamming(dhash(&ramp, w, h), dhash(&brighter, w, h)) <= 4);
        assert!(hamming(dhash(&ramp, w, h), dhash(&back, w, h)) >= 32);
    }

    #[test]
    fn edge_density_of_flat_is_zero_and_of_stripes_high() {
        assert_eq!(edge_density(&[90; 64], 8, 8), 0.0);
        let stripes: Vec<u8> = (0..64).map(|i| if i % 2 == 0 { 0 } else { 255 }).collect();
        assert!(edge_density(&stripes, 8, 8) > 0.9);
    }

    #[test]
    fn still_fraction_counts_exactly_unchanged_pixels() {
        assert_eq!(still_fraction(&[1, 2, 3, 4], &[1, 2, 3, 4]), 1.0);
        assert_eq!(still_fraction(&[1, 2, 3, 4], &[1, 3, 3, 9]), 0.5);
        assert_eq!(still_fraction(&[], &[]), 0.0);
    }

    #[test]
    fn flat_fraction_counts_pixels_equal_to_right_and_lower_neighbours() {
        assert_eq!(flat_fraction(&[7; 16], 4, 4), 1.0);
        // Kolom kiri berbeda: piksel (0,y) tidak rata ke kanan.
        let img: Vec<u8> = (0..16).map(|i| if i % 4 == 0 { 0 } else { 9 }).collect();
        assert!((flat_fraction(&img, 4, 4) - 6.0 / 9.0).abs() < 1e-6);
        assert_eq!(flat_fraction(&[1, 2], 2, 1), 0.0);
    }

    #[test]
    fn shot_flat_is_median_of_all_frames() {
        let mut s = [
            stat(0.0, 0.0, 0.0),
            stat(0.25, 0.0, 0.0),
            stat(0.5, 0.0, 0.0),
        ];
        for (f, v) in s.iter_mut().zip([0.8, 0.1, 0.5]) {
            f.flat = v;
        }
        assert!((shot_visual(&s, 0.0, 1.0).flat - 0.5).abs() < 1e-6);
    }

    #[test]
    fn shot_still_is_median_of_frames_after_the_first() {
        let mut s = [
            stat(0.0, 0.0, 0.0),
            stat(0.25, 0.01, 0.0),
            stat(0.5, 0.01, 0.0),
            stat(0.75, 0.01, 0.0),
        ];
        for (f, v) in s.iter_mut().zip([0.0, 0.9, 0.2, 0.95]) {
            f.still = v;
        }
        assert!((shot_visual(&s, 0.0, 1.0).still - 0.9).abs() < 1e-6);
    }

    #[test]
    fn shot_without_proxy_frames_has_zero_motion() {
        let s = [stat(0.0, 0.0, 0.1), stat(0.25, 0.3, 0.1)];
        assert_eq!(shot_visual(&s, 5.0, 6.0), VisualStats::default());
    }

    #[test]
    fn first_frame_of_shot_is_ignored_for_motion() {
        // Frame di 2,0 s melintasi potongan (diff besar); gerak shot 2..3 s dari sisanya.
        let s = [
            stat(1.75, 0.0, 0.0),
            stat(2.0, 0.9, 0.2),
            stat(2.25, 0.01, 0.2),
            stat(2.5, 0.03, 0.2),
            stat(2.75, 0.02, 0.2),
            stat(3.0, 0.8, 0.0),
        ];
        let v = shot_visual(&s, 2.0, 3.0);
        assert!((v.motion - 0.02).abs() < 1e-6, "{v:?}");
        assert!((v.change_rate - 1.0 / 3.0).abs() < 1e-6, "{v:?}");
        assert!((v.text_density - 0.2).abs() < 1e-6, "{v:?}");
    }
}
