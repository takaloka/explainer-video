//! M2 Audio: ambil PCM 16 kHz mono untuk transkripsi.

use std::ffi::OsStr;
use std::path::Path;

use crate::cmd::run;
use crate::{Error, Result};

/// Laju sampel yang dibutuhkan Whisper.
pub const SAMPLE_RATE: u32 = 16_000;

/// Puncak di bawah ambang ini dianggap hening.
pub const SILENCE_DBFS: f32 = -60.0;

/// Ambil audio jalur pertama sebagai f32 16 kHz mono.
///
/// Sampel pertama selalu berada di detik 0 file; bila audio mulai lebih
/// lambat dari video, bagian depannya diisi hening. `None` bila tidak ada audio.
pub fn extract_pcm16k(path: &Path) -> Result<Option<Vec<f32>>> {
    if !path.exists() {
        return Err(Error::NotFound(path.to_path_buf()));
    }
    let input = crate::cmd::input(path);
    let a = |s: &'static str| -> &OsStr { s.as_ref() };
    let streams = run(
        "ffprobe",
        &[
            a("-v"),
            a("error"),
            a("-select_streams"),
            a("a"),
            a("-show_entries"),
            a("stream=index"),
            a("-of"),
            a("csv=p=0"),
            &input,
        ],
    )?;
    if String::from_utf8_lossy(&streams).trim().is_empty() {
        return Ok(None);
    }
    let rate = SAMPLE_RATE.to_string();
    let bytes = run(
        "ffmpeg",
        &[
            a("-nostdin"),
            a("-hide_banner"),
            a("-loglevel"),
            a("error"),
            a("-i"),
            &input,
            a("-map"),
            a("0:a:0"),
            a("-vn"),
            a("-ac"),
            a("1"),
            a("-ar"),
            rate.as_ref(),
            // Isi hening di depan bila audio mulai setelah detik 0 file.
            a("-af"),
            a("aresample=async=1:first_pts=0"),
            a("-f"),
            a("f32le"),
            a("-"),
        ],
    )?;
    Ok(Some(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
    ))
}

/// Puncak amplitudo dalam dBFS (`-inf` untuk masukan kosong atau hening total).
pub fn peak_dbfs(pcm: &[f32]) -> f32 {
    let peak = pcm.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    if peak > 0.0 {
        20.0 * peak.log10()
    } else {
        f32::NEG_INFINITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peak_of_half_amplitude_sine_is_minus_six_db() {
        let pcm: Vec<f32> = (0..16_000)
            .map(|i| 0.5 * (i as f32 * 440.0 * std::f32::consts::TAU / 16_000.0).sin())
            .collect();
        assert!((peak_dbfs(&pcm) + 6.02).abs() < 0.05, "{}", peak_dbfs(&pcm));
    }

    #[test]
    fn peak_of_empty_or_zero_is_negative_infinity() {
        assert_eq!(peak_dbfs(&[]), f32::NEG_INFINITY);
        assert_eq!(peak_dbfs(&[0.0; 10]), f32::NEG_INFINITY);
    }

    #[test]
    fn peak_uses_absolute_value() {
        assert!((peak_dbfs(&[0.1, -1.0, 0.2]) - 0.0).abs() < 1e-6);
    }
}
