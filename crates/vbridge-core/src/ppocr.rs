//! M8 OCR kedua: PP-OCRv3 (PaddleOCR, salinan ONNX dari RapidOCR) lewat ONNX
//! Runtime (fitur `onnx`). Membaca judul bergaya yang gagal dibaca ocrs pada
//! video asli, dan memberi skor keyakinan per baris.

/// Sisi pendek masukan detektor paling sedikit sekian (gambar kecil diperbesar).
pub const DET_MIN_SIDE: u32 = 736;
/// Ambang peta peluang teks dan skor kotak minimal (bawaan PaddleOCR/RapidOCR).
pub const DET_THRESH: f32 = 0.3;
pub const DET_BOX_THRESH: f32 = 0.5;
/// Perluasan kotak: jarak = luas × rasio / keliling.
pub const DET_UNCLIP: f32 = 1.6;
/// Sisi pendek kotak minimal sebelum dan sesudah perluasan.
pub const DET_MIN_SIZE: f32 = 3.0;
/// Tinggi masukan pengenal dan lebar minimalnya (dengan isian).
pub const REC_HEIGHT: u32 = 48;
pub const REC_MIN_WIDTH: u32 = 320;
/// Skor rata-rata huruf minimal agar baris dipakai.
pub const REC_MIN_SCORE: f32 = 0.5;

/// Kotak teks dalam piksel peta peluang.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetBox {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub score: f32,
}

/// Ukuran masukan detektor: sisi pendek minimal [`DET_MIN_SIDE`], kelipatan 32.
pub fn det_input_dims(w: u32, h: u32) -> (u32, u32) {
    let short = w.min(h).max(1);
    let ratio = if short < DET_MIN_SIDE {
        f64::from(DET_MIN_SIDE) / f64::from(short)
    } else {
        1.0
    };
    let r32 = |x: u32| ((f64::from(x) * ratio / 32.0).round() as u32).max(1) * 32;
    (r32(w), r32(h))
}

/// Kotak teks dari peta peluang `w`×`h`: ambang, dilatasi 2×2, komponen
/// terhubung, skor rata-rata peluang di kotak, lalu perluasan (seperti
/// DBPostProcess PaddleOCR, dengan kotak tegak lurus).
pub fn boxes_from_prob(prob: &[f32], w: usize, h: usize) -> Vec<DetBox> {
    if w == 0 || h == 0 || prob.len() < w * h {
        return Vec::new();
    }
    let bin: Vec<bool> = prob[..w * h].iter().map(|&p| p > DET_THRESH).collect();
    let mut dil = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            dil[y * w + x] = bin[y * w + x]
                || (x > 0 && bin[y * w + x - 1])
                || (y > 0 && bin[(y - 1) * w + x])
                || (x > 0 && y > 0 && bin[(y - 1) * w + x - 1]);
        }
    }
    let mut seen = vec![false; w * h];
    let mut out = Vec::new();
    let mut stack = Vec::new();
    for start in 0..w * h {
        if !dil[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                        continue;
                    }
                    let j = ny as usize * w + nx as usize;
                    if dil[j] && !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        let (bw, bh) = ((x1 - x0) as f32, (y1 - y0) as f32);
        if bw.min(bh) < DET_MIN_SIZE {
            continue;
        }
        let mut sum = 0.0f32;
        for y in y0..=y1 {
            sum += prob[y * w + x0..=y * w + x1].iter().sum::<f32>();
        }
        let score = sum / ((x1 - x0 + 1) * (y1 - y0 + 1)) as f32;
        if score < DET_BOX_THRESH {
            continue;
        }
        let d = bw * bh * DET_UNCLIP / (2.0 * (bw + bh));
        let b = DetBox {
            x0: (x0 as f32 - d).max(0.0),
            y0: (y0 as f32 - d).max(0.0),
            x1: (x1 as f32 + d).min(w as f32),
            y1: (y1 as f32 + d).min(h as f32),
            score,
        };
        if (b.x1 - b.x0).min(b.y1 - b.y0) < DET_MIN_SIZE + 2.0 {
            continue;
        }
        out.push(b);
    }
    out
}

/// Kamus pengenal dari metadata model (`character`, satu huruf per baris),
/// ditambah spasi di akhir. Indeks kelas 0 adalah blank CTC.
pub fn dictionary(meta: &str) -> Vec<String> {
    let mut d: Vec<String> = meta.lines().map(str::to_string).collect();
    d.push(" ".to_string());
    d
}

/// Dekode CTC rakus: `probs` berukuran T×`classes`. Blank (0) dan pengulangan
/// dibuang; skor adalah rerata peluang huruf yang dipakai.
pub fn ctc_decode(probs: &[f32], classes: usize, dict: &[String]) -> (String, f32) {
    if classes == 0 {
        return (String::new(), 0.0);
    }
    let mut text = String::new();
    let mut scores = Vec::new();
    let mut prev = 0usize;
    for step in probs.chunks_exact(classes) {
        let (k, p) = step
            .iter()
            .copied()
            .enumerate()
            .fold(
                (0usize, f32::MIN),
                |b, (i, v)| if v > b.1 { (i, v) } else { b },
            );
        if k != 0
            && k != prev
            && let Some(ch) = dict.get(k - 1)
        {
            text.push_str(ch);
            scores.push(p);
        }
        prev = k;
    }
    let score = if scores.is_empty() {
        0.0
    } else {
        scores.iter().sum::<f32>() / scores.len() as f32
    };
    (text, score)
}

#[cfg(feature = "onnx")]
pub use reader::PpOcrReader;

#[cfg(feature = "onnx")]
mod reader {
    use std::path::Path;
    use std::sync::Mutex;

    use ort::session::Session;
    use ort::value::Tensor;

    use super::*;
    use crate::ocr::{OcrLine, TextReader};
    use crate::onnx::{model_err, open_session};
    use crate::{Error, Result};

    /// Pembaca teks PP-OCRv3: detektor DB (`ch_PP-OCRv3_det_infer.onnx`) dan
    /// pengenal CRNN/SVTR (`ch_PP-OCRv3_rec_infer.onnx`, kamus di metadatanya).
    pub struct PpOcrReader {
        det: Mutex<Session>,
        rec: Mutex<Session>,
        dict: Vec<String>,
    }

    impl PpOcrReader {
        pub fn new(det: &Path, rec: &Path) -> Result<Self> {
            let det = open_session(det)?;
            let rec_s = open_session(rec)?;
            let meta = rec_s
                .metadata()
                .map_err(|e| model_err("metadata pengenal PP-OCR", e))?
                .custom("character")
                .ok_or_else(|| {
                    Error::Model(format!(
                        "model pengenal PP-OCR tanpa kamus `character`: {}",
                        rec.display()
                    ))
                })?;
            Ok(Self {
                det: Mutex::new(det),
                rec: Mutex::new(rec_s),
                dict: dictionary(&meta),
            })
        }

        fn detect(&self, rgb: &image::RgbImage) -> Result<(Vec<DetBox>, f32, f32)> {
            let (w, h) = rgb.dimensions();
            let (iw, ih) = det_input_dims(w, h);
            let small = image::imageops::resize(rgb, iw, ih, image::imageops::FilterType::Triangle);
            let plane = (iw * ih) as usize;
            let mut chw = vec![0f32; 3 * plane];
            // Urutan BGR dengan rerata dan simpangan ImageNet (seperti PaddleOCR).
            let (mean, std) = ([0.485f32, 0.456, 0.406], [0.229f32, 0.224, 0.225]);
            for (i, px) in small.pixels().enumerate() {
                for c in 0..3 {
                    let v = f32::from(px[2 - c]) / 255.0;
                    chw[c * plane + i] = (v - mean[c]) / std[c];
                }
            }
            let err = |e: ort::Error| model_err("detektor PP-OCR gagal berjalan", e);
            let mut s = self.det.lock().unwrap_or_else(|e| e.into_inner());
            let out = s
                .run(ort::inputs![
                    "x" => Tensor::from_array(([1usize, 3, ih as usize, iw as usize], chw)).map_err(err)?
                ])
                .map_err(err)?;
            let (_, prob) = out[0].try_extract_tensor::<f32>().map_err(err)?;
            let boxes = boxes_from_prob(prob, iw as usize, ih as usize);
            Ok((boxes, w as f32 / iw as f32, h as f32 / ih as f32))
        }

        fn recognize(&self, crop: &image::RgbImage) -> Result<(String, f32)> {
            let (w, h) = crop.dimensions();
            let rw = ((REC_HEIGHT as f32 * w as f32 / h.max(1) as f32).ceil() as u32).max(1);
            let resized = image::imageops::resize(
                crop,
                rw,
                REC_HEIGHT,
                image::imageops::FilterType::Triangle,
            );
            let tw = rw.max(REC_MIN_WIDTH) as usize;
            let rh = REC_HEIGHT as usize;
            let plane = tw * rh;
            let mut chw = vec![0f32; 3 * plane];
            for (x, y, px) in resized.enumerate_pixels() {
                for c in 0..3 {
                    let v = f32::from(px[2 - c]) / 255.0;
                    chw[c * plane + y as usize * tw + x as usize] = (v - 0.5) / 0.5;
                }
            }
            let err = |e: ort::Error| model_err("pengenal PP-OCR gagal berjalan", e);
            let mut s = self.rec.lock().unwrap_or_else(|e| e.into_inner());
            let out = s
                .run(ort::inputs![
                    "x" => Tensor::from_array(([1usize, 3, rh, tw], chw)).map_err(err)?
                ])
                .map_err(err)?;
            let (shape, probs) = out[0].try_extract_tensor::<f32>().map_err(err)?;
            let classes = shape.last().copied().unwrap_or(0).max(0) as usize;
            Ok(ctc_decode(probs, classes, &self.dict))
        }
    }

    impl TextReader for PpOcrReader {
        fn read(&self, rgb: &image::RgbImage) -> Result<Vec<OcrLine>> {
            let (w, h) = rgb.dimensions();
            let (mut boxes, sx, sy) = self.detect(rgb)?;
            // Urutan baca: atas ke bawah (baris setinggi 10 px dianggap sama), kiri ke kanan.
            boxes.sort_by(|a, b| {
                ((a.y0 * sy / 10.0) as i64, a.x0 as i64)
                    .cmp(&((b.y0 * sy / 10.0) as i64, b.x0 as i64))
            });
            let mut out = Vec::new();
            for b in boxes {
                let x0 = ((b.x0 * sx).floor() as u32).min(w.saturating_sub(1));
                let y0 = ((b.y0 * sy).floor() as u32).min(h.saturating_sub(1));
                let x1 = ((b.x1 * sx).ceil() as u32).clamp(x0 + 1, w);
                let y1 = ((b.y1 * sy).ceil() as u32).clamp(y0 + 1, h);
                let (cw, ch) = (x1 - x0, y1 - y0);
                // Teks tegak (sisi tinggi 1,5 kali lebar) tidak dibaca.
                if cw < 4 || ch < 4 || ch as f32 >= 1.5 * cw as f32 {
                    continue;
                }
                let crop = image::imageops::crop_imm(rgb, x0, y0, cw, ch).to_image();
                let (text, score) = self.recognize(&crop)?;
                let text = text.trim().to_string();
                if score >= REC_MIN_SCORE && !text.is_empty() {
                    out.push(OcrLine {
                        text,
                        bbox: [x0, y0, x1, y1],
                    });
                }
            }
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detector_input_is_at_least_736_and_multiple_of_32() {
        assert_eq!(det_input_dims(1280, 720), (1312, 736));
        assert_eq!(det_input_dims(1920, 1080), (1920, 1088));
        assert_eq!(det_input_dims(720, 1280), (736, 1312));
    }

    #[test]
    fn text_region_becomes_one_box_and_weak_blobs_are_dropped() {
        let (w, h) = (40usize, 20usize);
        let mut p = vec![0f32; w * h];
        for y in 4..8 {
            for x in 5..15 {
                p[y * w + x] = 0.9;
            }
        }
        for y in 12..16 {
            for x in 25..35 {
                p[y * w + x] = 0.4; // di atas 0,3 tetapi skornya < 0,5
            }
        }
        p[18 * w + 2] = 0.9; // satu piksel
        let b = boxes_from_prob(&p, w, h);
        assert_eq!(b.len(), 1, "{b:?}");
        let b = b[0];
        assert!(
            b.x0 <= 5.0 && b.y0 <= 4.0 && b.x1 >= 15.0 && b.y1 >= 8.0,
            "{b:?}"
        );
        assert!(b.x1 < 20.0 && b.y1 < 12.0, "{b:?}");
        assert!(b.score > 0.6, "{b:?}");
    }

    #[test]
    fn ctc_drops_blanks_and_repeats() {
        let dict = dictionary("a\nb");
        assert_eq!(dict, vec!["a", "b", " "]);
        // Kelas: 0 blank, 1 a, 2 b, 3 spasi.
        let step = |k: usize, p: f32| {
            let mut v = vec![(1.0 - p) / 3.0; 4];
            v[k] = p;
            v
        };
        let probs: Vec<f32> = [
            (1, 0.9),
            (1, 0.8),
            (0, 0.9),
            (2, 0.7),
            (2, 0.9),
            (0, 0.9),
            (1, 0.6),
        ]
        .iter()
        .flat_map(|&(k, p)| step(k, p))
        .collect();
        let (text, score) = ctc_decode(&probs, 4, &dict);
        assert_eq!(text, "aba");
        assert!((score - (0.9 + 0.7 + 0.6) / 3.0).abs() < 1e-6, "{score}");
    }
}
