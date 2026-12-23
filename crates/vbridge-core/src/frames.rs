//! M6 (Fase 1): ambil frame JPEG pada cap waktu terpilih.

use std::ffi::OsStr;
use std::path::Path;

use crate::cmd::run;
use crate::{Error, Result};

/// Sisi panjang frame bawaan.
pub const DEFAULT_LONG_SIDE: u32 = 768;

/// Ukuran keluaran: sisi panjang paling besar `long_side`, proporsional,
/// genap, tidak pernah lebih besar dari aslinya, minimal 2 px.
pub fn target_dims(w: u32, h: u32, long_side: u32) -> (u32, u32) {
    let longest = w.max(h).max(1) as f64;
    let scale = (long_side as f64 / longest).min(1.0);
    let even = |x: u32| {
        let n = (x as f64 * scale).round() as u32;
        (n - n % 2).max(2)
    };
    (even(w), even(h))
}

/// Ambil satu frame stream video `stream` (indeks ffprobe) di detik `t_s`
/// (dari awal file) ke JPEG `out`, berukuran `dims`.
pub fn extract_frame(
    path: &Path,
    stream: usize,
    t_s: f64,
    dims: (u32, u32),
    out: &Path,
) -> Result<()> {
    if !path.exists() {
        return Err(Error::NotFound(path.to_path_buf()));
    }
    if !(t_s.is_finite() && t_s >= 0.0) {
        return Err(Error::InvalidOption(format!(
            "cap waktu frame tidak valid: {t_s}"
        )));
    }
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    // Frame terakhir dimulai sebelum akhir durasi (misalnya 5,96 s pada video 6 s);
    // seek setelahnya tidak menghasilkan apa-apa, jadi mundur sedikit lalu coba lagi.
    for back in [0.0, 0.1, 0.25, 0.5, 1.0] {
        let at = t_s - back;
        if at < 0.0 {
            break;
        }
        grab(path, stream, at, dims, out)?;
        if std::fs::metadata(out).is_ok_and(|m| m.len() > 0) {
            return Ok(());
        }
        let _ = std::fs::remove_file(out);
    }
    Err(Error::Parse(format!(
        "tidak ada frame di sekitar detik {t_s:.3} pada {}",
        path.display()
    )))
}

fn grab(path: &Path, stream: usize, t_s: f64, dims: (u32, u32), out: &Path) -> Result<()> {
    // -ss sebelum -i: seek cepat, relatif terhadap awal file; FFmpeg memutar
    // frame sesuai metadata rotasi sebelum filter scale.
    let t = format!("{t_s:.3}");
    // setsar=1: piksel keluaran persegi; ukuran tampilan sudah dihitung dari SAR.
    // format=yuvj420p: rentang penuh yang diminta JPEG. Tanpa ini FFmpeg 8 ke
    // atas gagal membuka encoder bila seek melewati frame terakhir (tidak ada
    // frame yang menentukan formatnya), sehingga mundur di extract_frame tidak
    // pernah dicoba. Warna hasilnya sama dengan FFmpeg 6.
    let scale = format!("scale={}:{},setsar=1,format=yuvj420p", dims.0, dims.1);
    let input = crate::cmd::input(path);
    let map = format!("0:{stream}");
    let a = |s: &'static str| -> &OsStr { s.as_ref() };
    run(
        "ffmpeg",
        &[
            a("-nostdin"),
            a("-hide_banner"),
            a("-loglevel"),
            a("error"),
            a("-ss"),
            t.as_ref(),
            a("-i"),
            &input,
            a("-map"),
            map.as_ref(),
            a("-frames:v"),
            a("1"),
            a("-vf"),
            scale.as_ref(),
            a("-q:v"),
            a("3"),
            a("-update"),
            a("1"),
            a("-y"),
            out.as_os_str(),
        ],
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn landscape_full_hd_to_768() {
        assert_eq!(target_dims(1920, 1080, 768), (768, 432));
    }

    #[test]
    fn small_video_is_not_upscaled() {
        assert_eq!(target_dims(320, 240, 768), (320, 240));
    }

    #[test]
    fn portrait_uses_height_as_long_side() {
        assert_eq!(target_dims(1080, 1920, 512), (288, 512));
    }

    #[test]
    fn odd_sizes_round_to_even() {
        assert_eq!(target_dims(641, 361, 320), (320, 180));
        assert_eq!(target_dims(5, 3, 768), (4, 2));
    }

    #[test]
    fn extreme_aspect_ratio_keeps_minimum_two_pixels() {
        assert_eq!(target_dims(4000, 2, 400), (400, 2));
    }
}
