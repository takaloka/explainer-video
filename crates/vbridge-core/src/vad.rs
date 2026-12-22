//! M2 VAD: cari rentang ucapan dan hitung rasio bicara.
//!
//! [`EnergyVad`] murni Rust dan selalu tersedia. Detektor berbasis model
//! (Silero, fitur `onnx`) memakai trait yang sama.

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::audio::SAMPLE_RATE;

/// Satu rentang ucapan (detik dari awal file).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpeechSpan {
    #[serde(serialize_with = "crate::timeline::ser::r3")]
    pub start_s: f64,
    #[serde(serialize_with = "crate::timeline::ser::r3")]
    pub end_s: f64,
}

/// Pendeteksi suara bicara. Masukan: PCM f32 16 kHz mono mulai detik 0 file.
pub trait VoiceDetector: Send + Sync {
    fn detect(&self, pcm16k: &[f32]) -> Result<Vec<SpeechSpan>>;
    /// Id untuk kunci cache: berubah bila hasilnya bisa berubah (model, bahasa,
    /// versi). `None` = hasil mesin ini tidak di-cache.
    fn cache_id(&self) -> Option<String> {
        None
    }
}

/// Ubah tanda bicara per frame menjadi rentang: celah lebih pendek dari
/// `min_gap_s` disambung, ucapan lebih pendek dari `min_speech_s` dibuang.
pub fn spans_from_flags(
    flags: &[bool],
    frame_s: f64,
    min_speech_s: f64,
    min_gap_s: f64,
) -> Vec<SpeechSpan> {
    let mut raw: Vec<SpeechSpan> = Vec::new();
    let mut start: Option<usize> = None;
    for (i, &f) in flags.iter().chain(std::iter::once(&false)).enumerate() {
        match (f, start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                raw.push(SpeechSpan {
                    start_s: s as f64 * frame_s,
                    end_s: i as f64 * frame_s,
                });
                start = None;
            }
            _ => {}
        }
    }
    let mut merged: Vec<SpeechSpan> = Vec::new();
    for sp in raw {
        match merged.last_mut() {
            Some(last) if sp.start_s - last.end_s < min_gap_s - 1e-9 => last.end_s = sp.end_s,
            _ => merged.push(sp),
        }
    }
    merged.retain(|s| s.end_s - s.start_s >= min_speech_s - 1e-9);
    merged
}

/// Porsi rentang `[start_s, end_s)` yang berisi ucapan, 0 sampai 1.
pub fn speech_ratio(spans: &[SpeechSpan], start_s: f64, end_s: f64) -> f32 {
    let len = end_s - start_s;
    if len.is_nan() || len <= 0.0 {
        return 0.0;
    }
    let covered: f64 = spans
        .iter()
        .map(|s| (s.end_s.min(end_s) - s.start_s.max(start_s)).max(0.0))
        .sum();
    // max(0.0) juga mengubah -0.0 dari jumlah kosong menjadi 0.0.
    (covered / len).clamp(0.0, 1.0).max(0.0) as f32
}

/// Energi RMS dalam dBFS pada rentang waktu; `None` bila rentang kosong
/// atau di luar audio.
pub fn rms_dbfs(pcm16k: &[f32], start_s: f64, end_s: f64) -> Option<f32> {
    let sr = SAMPLE_RATE as f64;
    let a = ((start_s.max(0.0) * sr) as usize).min(pcm16k.len());
    let b = ((end_s.max(0.0) * sr) as usize).min(pcm16k.len());
    if b <= a {
        return None;
    }
    let ms = pcm16k[a..b]
        .iter()
        .map(|x| f64::from(*x) * f64::from(*x))
        .sum::<f64>()
        / (b - a) as f64;
    Some((10.0 * (ms + 1e-12).log10()) as f32)
}

/// Panjang frame energi.
const ENERGY_FRAME_MS: usize = 20;
/// Frame aktif bila energinya sekian dB di atas lantai derau (persentil ke-10)…
pub const ENERGY_ABOVE_FLOOR_DB: f64 = 12.0;
/// …dan tidak di bawah ambang mutlak ini.
pub const ENERGY_MIN_DBFS: f64 = -50.0;
/// Rasio minimal frame berenergi rendah (di bawah separuh rerata jendela).
/// Ucapan naik turun per suku kata; nada musik dan derau stabil tidak.
pub const LSTER_MIN: f64 = 0.15;

/// VAD berbasis energi dan modulasi suku kata (LSTER), tanpa model.
///
/// Membedakan ucapan dari bunyi yang stabil, tetapi musik yang berdenyut kuat
/// (misalnya drum) bisa terbaca sebagai ucapan; untuk itu pakai Silero.
#[derive(Debug, Clone, Copy, Default)]
pub struct EnergyVad;

impl VoiceDetector for EnergyVad {
    fn cache_id(&self) -> Option<String> {
        Some("energy:1".into())
    }

    fn detect(&self, pcm16k: &[f32]) -> Result<Vec<SpeechSpan>> {
        let frame = (SAMPLE_RATE as usize) / 1000 * ENERGY_FRAME_MS;
        let energies: Vec<f64> = pcm16k
            .chunks_exact(frame)
            .map(|c| c.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>() / frame as f64)
            .collect();
        if energies.is_empty() {
            return Ok(Vec::new());
        }
        let db: Vec<f64> = energies
            .iter()
            .map(|e| 10.0 * (e + 1e-12).log10())
            .collect();
        let mut sorted = db.clone();
        sorted.sort_by(f64::total_cmp);
        let floor = sorted[sorted.len() / 10];
        let threshold = (floor + ENERGY_ABOVE_FLOOR_DB).max(ENERGY_MIN_DBFS);
        let active: Vec<bool> = db.iter().map(|d| *d > threshold).collect();

        // Satu langkah = 5 frame (100 ms); jendela analisis 25 frame (500 ms) di sekitarnya.
        const HOP: usize = 5;
        const HALF: usize = 10;
        let hops = energies.len().div_ceil(HOP);
        let mut flags = vec![false; hops];
        for (k, flag) in flags.iter_mut().enumerate() {
            let h0 = k * HOP;
            let h1 = (h0 + HOP).min(energies.len());
            if !active[h0..h1].iter().any(|a| *a) {
                continue;
            }
            let w0 = h0.saturating_sub(HALF);
            let w1 = (h1 + HALF).min(energies.len());
            let win = &energies[w0..w1];
            let n = win.len() as f64;
            let active_frac = active[w0..w1].iter().filter(|a| **a).count() as f64 / n;
            let mean = win.iter().sum::<f64>() / n;
            let lster = win.iter().filter(|e| **e < 0.5 * mean).count() as f64 / n;
            *flag = active_frac >= 0.3 && lster >= LSTER_MIN;
        }
        Ok(spans_from_flags(
            &flags,
            HOP as f64 * ENERGY_FRAME_MS as f64 / 1000.0,
            0.25,
            0.3,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(a: f64, b: f64) -> SpeechSpan {
        SpeechSpan {
            start_s: a,
            end_s: b,
        }
    }

    fn close(spans: &[SpeechSpan], want: &[(f64, f64)]) -> bool {
        spans.len() == want.len()
            && spans
                .iter()
                .zip(want)
                .all(|(s, w)| (s.start_s - w.0).abs() < 1e-9 && (s.end_s - w.1).abs() < 1e-9)
    }

    #[test]
    fn flags_merge_short_gaps_and_drop_blips() {
        let t = true;
        let f = false;
        let flags = [f, t, t, t, f, t, t, t, t, f, f, f, f, t, f];
        let got = spans_from_flags(&flags, 0.1, 0.25, 0.15);
        assert!(close(&got, &[(0.1, 0.9)]), "{got:?}");
    }

    #[test]
    fn speech_running_to_the_end_is_closed() {
        let got = spans_from_flags(&[false, true, true, true], 0.1, 0.2, 0.1);
        assert!(close(&got, &[(0.1, 0.4)]), "{got:?}");
    }

    #[test]
    fn ratio_counts_overlap_only() {
        let s = [span(1.0, 3.0), span(5.0, 6.0)];
        assert!((speech_ratio(&s, 2.0, 6.0) - 0.5).abs() < 1e-6);
        assert_eq!(speech_ratio(&s, 3.0, 5.0), 0.0);
        assert_eq!(speech_ratio(&s, 4.0, 4.0), 0.0);
        assert!(speech_ratio(&[], 0.0, 1.0).is_sign_positive());
    }

    #[test]
    fn rms_of_half_sine_is_minus_9_db() {
        let pcm: Vec<f32> = (0..32_000)
            .map(|i| 0.5 * (i as f32 * 440.0 * std::f32::consts::TAU / 16_000.0).sin())
            .collect();
        let db = rms_dbfs(&pcm, 0.5, 1.5).unwrap();
        assert!((db + 9.03).abs() < 0.05, "{db}");
        assert_eq!(rms_dbfs(&pcm, 3.0, 4.0), None);
    }

    #[test]
    fn silence_has_no_speech() {
        assert!(EnergyVad.detect(&[0.0; 48_000]).unwrap().is_empty());
        assert!(EnergyVad.detect(&[]).unwrap().is_empty());
    }
}
