//! M4 Deteksi wajah: ada wajah atau tidak, berapa, dan seberapa besar.
//!
//! Detektor di balik trait; [`UltraFace`] (fitur `onnx`) memakai model
//! Ultra-Light-Fast-Generic-Face-Detector `version-RFB-320.onnx`.

use std::ffi::OsStr;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::cmd::run;
use crate::{Error, Result};

/// Lebar masukan detektor.
pub const DETECT_W: u32 = 320;
/// Tinggi masukan detektor.
pub const DETECT_H: u32 = 240;

/// Kotak wajah, koordinat ternormalisasi 0..1 terhadap frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub score: f32,
}

impl FaceBox {
    /// Luas kotak sebagai porsi frame.
    pub fn area(&self) -> f32 {
        ((self.x2 - self.x1).max(0.0) * (self.y2 - self.y1).max(0.0)).min(1.0)
    }
}

/// Pendeteksi wajah. Masukan: RGB24 berukuran [`DETECT_W`]×[`DETECT_H`].
pub trait FaceDetector: Send + Sync {
    fn detect(&self, rgb: &[u8], w: u32, h: u32) -> Result<Vec<FaceBox>>;
    /// Id untuk kunci cache: berubah bila hasilnya bisa berubah (model, bahasa,
    /// versi). `None` = hasil mesin ini tidak di-cache.
    fn cache_id(&self) -> Option<String> {
        None
    }
}

/// Non-maximum suppression: buang kotak yang tumpang tindih (IoU > `iou`)
/// dengan kotak berskor lebih tinggi.
pub fn nms(boxes: Vec<FaceBox>, iou: f32) -> Vec<FaceBox> {
    let mut boxes = boxes;
    boxes.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<FaceBox> = Vec::new();
    for b in boxes {
        if kept.iter().all(|k| iou_of(k, &b) <= iou) {
            kept.push(b);
        }
    }
    kept
}

fn iou_of(a: &FaceBox, b: &FaceBox) -> f32 {
    let inter = FaceBox {
        x1: a.x1.max(b.x1),
        y1: a.y1.max(b.y1),
        x2: a.x2.min(b.x2),
        y2: a.y2.min(b.y2),
        score: 0.0,
    }
    .area();
    let union = a.area() + b.area() - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

fn median_f32(mut v: Vec<f32>) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

/// Ringkasan wajah satu shot.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FaceStats {
    /// Median jumlah wajah di frame yang diperiksa.
    pub faces: u32,
    /// Median luas wajah terbesar (porsi frame), 0 bila tanpa wajah.
    pub largest_area: f32,
}

/// Ringkas hasil deteksi beberapa frame: median jumlah dan median luas terbesar.
pub fn summarize(per_frame: &[Vec<FaceBox>]) -> FaceStats {
    let counts: Vec<f32> = per_frame.iter().map(|f| f.len() as f32).collect();
    let largest: Vec<f32> = per_frame
        .iter()
        .map(|f| f.iter().map(FaceBox::area).fold(0.0, f32::max))
        .collect();
    FaceStats {
        faces: median_f32(counts) as u32,
        largest_area: median_f32(largest),
    }
}

/// Ambil satu frame di detik `t_s` sebagai RGB24 [`DETECT_W`]×[`DETECT_H`].
pub fn grab_rgb(path: &Path, stream: usize, t_s: f64) -> Result<Vec<u8>> {
    if !path.exists() {
        return Err(Error::NotFound(path.to_path_buf()));
    }
    // Frame terakhir video ber-fps rendah bisa mulai jauh sebelum akhir durasi;
    // seek setelahnya kosong, jadi mundur sedikit lalu coba lagi.
    let want = (DETECT_W * DETECT_H * 3) as usize;
    for back in [0.0, 0.1, 0.25, 0.5, 1.0, 2.0] {
        let at = t_s.max(0.0) - back;
        if at < 0.0 {
            break;
        }
        let out = grab_once(path, stream, at)?;
        if out.len() == want {
            return Ok(out);
        }
        if !out.is_empty() {
            return Err(Error::Parse(format!(
                "frame RGB di detik {at:.3} berukuran {} byte, bukan {want}",
                out.len()
            )));
        }
    }
    Err(Error::Parse(format!(
        "tidak ada frame di sekitar detik {t_s:.3} pada {}",
        path.display()
    )))
}

fn grab_once(path: &Path, stream: usize, t_s: f64) -> Result<Vec<u8>> {
    let t = format!("{t_s:.3}");
    let vf = format!("scale={DETECT_W}:{DETECT_H},format=rgb24");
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
            vf.as_ref(),
            a("-f"),
            a("rawvideo"),
            a("-"),
        ],
    )
}

/// Deteksi wajah pada frame di `times` lalu ringkas.
pub fn face_stats(
    det: &dyn FaceDetector,
    path: &Path,
    stream: usize,
    times: &[f64],
) -> Result<FaceStats> {
    let mut per_frame = Vec::with_capacity(times.len());
    for &t in times {
        let rgb = grab_rgb(path, stream, t)?;
        per_frame.push(det.detect(&rgb, DETECT_W, DETECT_H)?);
    }
    Ok(summarize(&per_frame))
}

#[cfg(feature = "onnx")]
pub use ultraface::UltraFace;

#[cfg(feature = "onnx")]
mod ultraface {
    use std::path::Path;
    use std::sync::Mutex;

    use ort::session::Session;
    use ort::value::Tensor;

    use super::{DETECT_H, DETECT_W, FaceBox, FaceDetector, nms};
    use crate::onnx::{model_err, open_session};
    use crate::{Error, Result};

    /// Skor wajah minimal.
    pub const FACE_THRESHOLD: f32 = 0.7;
    /// Ambang IoU untuk NMS.
    pub const FACE_NMS_IOU: f32 = 0.3;

    /// Detektor UltraFace RFB-320 (`version-RFB-320.onnx`): masukan
    /// `[1,3,240,320]` dengan normalisasi `(x-127)/128`, keluaran `scores`
    /// `[1,N,2]` dan `boxes` `[1,N,4]` (pojok ternormalisasi).
    pub struct UltraFace {
        session: Mutex<Session>,
        id: crate::cache::ModelId,
    }

    impl UltraFace {
        /// Muat model. Bila ONNX Runtime belum dimuat, dipakai `ORT_DYLIB_PATH`.
        pub fn new(model: &Path) -> Result<Self> {
            Ok(Self {
                session: Mutex::new(open_session(model)?),
                id: crate::cache::ModelId::new("ultraface:1", &[model]),
            })
        }
    }

    impl FaceDetector for UltraFace {
        fn cache_id(&self) -> Option<String> {
            self.id.get()
        }

        fn detect(&self, rgb: &[u8], w: u32, h: u32) -> Result<Vec<FaceBox>> {
            let (w, h) = (w as usize, h as usize);
            if (w, h) != (DETECT_W as usize, DETECT_H as usize) || rgb.len() != w * h * 3 {
                return Err(Error::InvalidOption(format!(
                    "UltraFace butuh RGB {DETECT_W}x{DETECT_H}, bukan {w}x{h} ({} byte)",
                    rgb.len()
                )));
            }
            let plane = w * h;
            let mut chw = vec![0f32; 3 * plane];
            for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
                for c in 0..3 {
                    chw[c * plane + i] = (f32::from(px[c]) - 127.0) / 128.0;
                }
            }
            let err = |e: ort::Error| model_err("UltraFace gagal berjalan", e);
            let mut session = self.session.lock().unwrap_or_else(|e| e.into_inner());
            let out = session
                .run(ort::inputs![
                    "input" => Tensor::from_array(([1usize, 3, h, w], chw)).map_err(err)?
                ])
                .map_err(err)?;
            let (_, scores) = out["scores"].try_extract_tensor::<f32>().map_err(err)?;
            let (_, boxes) = out["boxes"].try_extract_tensor::<f32>().map_err(err)?;
            let found = scores
                .as_chunks::<2>()
                .0
                .iter()
                .zip(boxes.as_chunks::<4>().0)
                .filter(|(s, _)| s[1] > FACE_THRESHOLD)
                .map(|(s, b)| FaceBox {
                    x1: b[0].clamp(0.0, 1.0),
                    y1: b[1].clamp(0.0, 1.0),
                    x2: b[2].clamp(0.0, 1.0),
                    y2: b[3].clamp(0.0, 1.0),
                    score: s[1],
                })
                .collect();
            Ok(nms(found, FACE_NMS_IOU))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bx(x1: f32, y1: f32, x2: f32, y2: f32, score: f32) -> FaceBox {
        FaceBox {
            x1,
            y1,
            x2,
            y2,
            score,
        }
    }

    #[test]
    fn area_is_fraction_of_frame() {
        assert!((bx(0.0, 0.0, 0.5, 0.5, 1.0).area() - 0.25).abs() < 1e-6);
        assert_eq!(bx(0.6, 0.6, 0.5, 0.5, 1.0).area(), 0.0);
    }

    #[test]
    fn nms_keeps_best_of_overlapping() {
        let kept = nms(
            vec![
                bx(0.10, 0.10, 0.40, 0.40, 0.8),
                bx(0.12, 0.11, 0.41, 0.42, 0.95),
                bx(0.60, 0.60, 0.80, 0.80, 0.9),
            ],
            0.3,
        );
        assert_eq!(kept.len(), 2, "{kept:?}");
        assert_eq!(kept[0].score, 0.95);
        assert_eq!(kept[1].score, 0.9);
    }

    #[test]
    fn summary_uses_medians() {
        let one = vec![bx(0.0, 0.0, 0.1, 1.0, 0.9)]; // luas 0,1
        let big = vec![bx(0.0, 0.0, 0.2, 1.0, 0.9)]; // luas 0,2
        let three = vec![
            bx(0.0, 0.0, 0.05, 1.0, 0.9),
            bx(0.2, 0.0, 0.25, 1.0, 0.9),
            bx(0.5, 0.0, 0.55, 1.0, 0.9),
        ];
        let s = summarize(&[one, big, three]);
        assert_eq!(s.faces, 1);
        assert!((s.largest_area - 0.1).abs() < 1e-6, "{s:?}");
    }

    #[test]
    fn summary_of_nothing_is_zero() {
        assert_eq!(
            summarize(&[]),
            FaceStats {
                faces: 0,
                largest_area: 0.0
            }
        );
    }
}
