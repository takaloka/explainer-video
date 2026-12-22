//! Fitur suara gaya Kaldi: filterbank log-mel 80 bin (setara
//! `kaldi.fbank` yang dipakai WeSpeaker) dan MFCC sederhana darinya.

/// Laju sampel yang diharapkan.
pub const SAMPLE_RATE: usize = 16_000;
/// Panjang frame 25 ms dan geser 10 ms.
pub const FRAME_LEN: usize = 400;
pub const FRAME_SHIFT: usize = 160;
/// Jumlah bin mel.
pub const NUM_MEL: usize = 80;
/// Panjang FFT (frame dipad ke pangkat dua).
pub const FFT_LEN: usize = 512;
/// Jumlah koefisien MFCC yang dipakai (c1..c19, tanpa c0 energi).
pub const NUM_MFCC: usize = 19;

/// Filterbank log-mel 80 bin per frame (jendela Hamming, praemfasis 0,97,
/// buang DC, tanpa dither, `snip_edges`). `samples` dalam skala yang sama
/// dengan masukan Kaldi (WeSpeaker: int16, yaitu ×32768).
pub fn fbank(samples: &[f32]) -> Vec<[f32; NUM_MEL]> {
    if samples.len() < FRAME_LEN {
        return Vec::new();
    }
    let n_frames = 1 + (samples.len() - FRAME_LEN) / FRAME_SHIFT;
    let window: Vec<f32> = (0..FRAME_LEN)
        .map(|i| {
            0.54 - 0.46
                * (2.0 * std::f64::consts::PI * i as f64 / (FRAME_LEN - 1) as f64).cos() as f32
        })
        .collect();
    let banks = mel_banks();
    let mut out = Vec::with_capacity(n_frames);
    let (mut re, mut im) = (vec![0f32; FFT_LEN], vec![0f32; FFT_LEN]);
    for f in 0..n_frames {
        let frame = &samples[f * FRAME_SHIFT..f * FRAME_SHIFT + FRAME_LEN];
        let mean = frame.iter().map(|v| f64::from(*v)).sum::<f64>() / FRAME_LEN as f64;
        let mut x: Vec<f32> = frame.iter().map(|v| v - mean as f32).collect();
        for i in (1..FRAME_LEN).rev() {
            x[i] -= 0.97 * x[i - 1];
        }
        x[0] -= 0.97 * x[0];
        re.fill(0.0);
        im.fill(0.0);
        for i in 0..FRAME_LEN {
            re[i] = x[i] * window[i];
        }
        fft(&mut re, &mut im);
        let power: Vec<f32> = (0..FFT_LEN / 2)
            .map(|k| re[k] * re[k] + im[k] * im[k])
            .collect();
        let mut mel = [0f32; NUM_MEL];
        for (b, (first, weights)) in banks.iter().enumerate() {
            let e: f32 = weights
                .iter()
                .enumerate()
                .map(|(j, w)| w * power[first + j])
                .sum();
            mel[b] = e.max(f32::EPSILON).ln();
        }
        out.push(mel);
    }
    out
}

/// Bobot segitiga mel Kaldi (20 Hz sampai Nyquist): (bin FFT pertama, bobot).
fn mel_banks() -> Vec<(usize, Vec<f32>)> {
    let mel = |f: f64| 1127.0 * (1.0 + f / 700.0).ln();
    let (low, high) = (mel(20.0), mel(SAMPLE_RATE as f64 / 2.0));
    let delta = (high - low) / (NUM_MEL + 1) as f64;
    let width = SAMPLE_RATE as f64 / FFT_LEN as f64;
    (0..NUM_MEL)
        .map(|b| {
            let (left, center, right) = (
                low + b as f64 * delta,
                low + (b + 1) as f64 * delta,
                low + (b + 2) as f64 * delta,
            );
            let mut first = None;
            let mut w = Vec::new();
            for i in 0..FFT_LEN / 2 {
                let m = mel(i as f64 * width);
                if m > left && m < right {
                    first.get_or_insert(i);
                    w.push(if m <= center {
                        ((m - left) / (center - left)) as f32
                    } else {
                        ((right - m) / (right - center)) as f32
                    });
                } else if first.is_some() {
                    break;
                }
            }
            (first.unwrap_or(0), w)
        })
        .collect()
}

/// FFT kompleks radix-2 di tempat; panjang harus pangkat dua.
pub fn fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    assert!(
        n.is_power_of_two() && im.len() == n,
        "panjang FFT harus pangkat dua"
    );
    // Pembalikan bit.
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = ((ang * k as f64).cos() as f32, (ang * k as f64).sin() as f32);
                let (a, b) = (start + k, start + k + len / 2);
                let (xr, xi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
        len <<= 1;
    }
}

/// MFCC c1..c19 dari filterbank (DCT-II tanpa normalisasi).
pub fn mfcc(fb: &[[f32; NUM_MEL]]) -> Vec<[f32; NUM_MFCC]> {
    let n = NUM_MEL as f64;
    let basis: Vec<[f32; NUM_MEL]> = (1..=NUM_MFCC)
        .map(|k| {
            let mut row = [0f32; NUM_MEL];
            for (i, v) in row.iter_mut().enumerate() {
                *v = (std::f64::consts::PI * k as f64 * (2.0 * i as f64 + 1.0) / (2.0 * n)).cos()
                    as f32;
            }
            row
        })
        .collect();
    fb.iter()
        .map(|frame| {
            let mut c = [0f32; NUM_MFCC];
            for (k, row) in basis.iter().enumerate() {
                c[k] = row.iter().zip(frame).map(|(a, b)| a * b).sum();
            }
            c
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_matches_dft() {
        let n = 16;
        let x: Vec<f32> = (0..n).map(|i| ((i * 7 % 5) as f32 - 2.0) * 0.3).collect();
        let (mut re, mut im) = (x.clone(), vec![0.0; n]);
        fft(&mut re, &mut im);
        for k in 0..n {
            let (mut r, mut i) = (0.0f64, 0.0f64);
            for (t, v) in x.iter().enumerate() {
                let a = -2.0 * std::f64::consts::PI * (k * t) as f64 / n as f64;
                r += f64::from(*v) * a.cos();
                i += f64::from(*v) * a.sin();
            }
            assert!((f64::from(re[k]) - r).abs() < 1e-4, "k={k}");
            assert!((f64::from(im[k]) - i).abs() < 1e-4, "k={k}");
        }
    }

    fn reference_signal() -> Vec<f32> {
        (0..4000)
            .map(|n| {
                let n = n as f64;
                let chirp = (2.0
                    * std::f64::consts::PI
                    * (100.0 * n / 16000.0 + 3000.0 * n * n / (2.0 * 4000.0 * 16000.0)))
                    .sin();
                let tone = (2.0 * std::f64::consts::PI * 4000.0 * n / 16000.0).sin();
                ((0.3 * chirp + 0.05 * tone) as f32) * 32768.0
            })
            .collect()
    }

    #[test]
    fn fbank_matches_kaldi_reference() {
        let reference: serde_json::Value =
            serde_json::from_str(include_str!("../tests/data/fbank_ref.json")).unwrap();
        let frames = reference["frames"].as_array().unwrap();
        let ours = fbank(&reference_signal());
        assert_eq!(ours.len(), frames.len());
        let mut worst = 0.0f32;
        for (a, b) in ours.iter().zip(frames) {
            for (x, y) in a.iter().zip(b.as_array().unwrap()) {
                worst = worst.max((x - y.as_f64().unwrap() as f32).abs());
            }
        }
        assert!(worst < 0.01, "selisih terbesar {worst}");
    }

    #[test]
    fn short_input_has_no_frames() {
        assert!(fbank(&[0.0; 399]).is_empty());
        assert_eq!(fbank(&[0.0; 400 + 160]).len(), 2);
    }

    #[test]
    fn silence_is_floored_not_nan() {
        let fb = fbank(&[0.0; 800]);
        assert!(fb.iter().flatten().all(|v| v.is_finite()));
    }

    #[test]
    fn mfcc_of_flat_spectrum_is_zero_beyond_c0() {
        let fb = vec![[3.0f32; NUM_MEL]; 2];
        let m = mfcc(&fb);
        assert_eq!(m.len(), 2);
        assert!(m[0].iter().all(|c| c.abs() < 1e-3), "{:?}", m[0]);
    }
}
