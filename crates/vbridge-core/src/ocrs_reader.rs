//! OCR dengan ocrs (fitur `ocr`): model deteksi dan pengenalan teks ONNX
//! yang dijalankan rten (murni Rust). Hanya huruf Latin.

use std::path::Path;

use ocrs::{ImageSource, OcrEngine, OcrEngineParams, TextItem};

use crate::ocr::{OcrLine, TextReader};
use crate::{Error, Result};

/// Pembaca teks ocrs.
pub struct OcrsReader {
    engine: OcrEngine,
    id: crate::cache::ModelId,
}

fn load(path: &Path) -> Result<rten::Model> {
    if !path.is_file() {
        return Err(Error::NotFound(path.to_path_buf()));
    }
    rten::Model::load_file(path)
        .map_err(|e| Error::Model(format!("gagal memuat model OCR {}: {e}", path.display())))
}

impl OcrsReader {
    /// Muat model deteksi (`text-detection.onnx`) dan pengenalan (`text-recognition.onnx`).
    pub fn new(det: &Path, rec: &Path) -> Result<Self> {
        let engine = OcrEngine::new(OcrEngineParams {
            detection_model: Some(load(det)?),
            recognition_model: Some(load(rec)?),
            ..Default::default()
        })
        .map_err(|e| Error::Model(format!("mesin OCR: {e}")))?;
        Ok(Self {
            engine,
            id: crate::cache::ModelId::new("ocrs:1", &[det, rec]),
        })
    }
}

impl TextReader for OcrsReader {
    fn cache_id(&self) -> Option<String> {
        self.id.get()
    }

    fn read(&self, rgb: &image::RgbImage) -> Result<Vec<OcrLine>> {
        let err = |e: &dyn std::fmt::Display| Error::Model(format!("OCR: {e}"));
        let src = ImageSource::from_bytes(rgb.as_raw(), rgb.dimensions()).map_err(|e| err(&e))?;
        let input = self.engine.prepare_input(src).map_err(|e| err(&e))?;
        let words = self.engine.detect_words(&input).map_err(|e| err(&e))?;
        let lines = self.engine.find_text_lines(&input, &words);
        let text = self
            .engine
            .recognize_text(&input, &lines)
            .map_err(|e| err(&e))?;
        let (w, h) = rgb.dimensions();
        Ok(text
            .iter()
            .flatten()
            .filter_map(|l| {
                let t = l.to_string();
                let t = t.trim();
                if t.is_empty() {
                    return None;
                }
                let r = l.bounding_rect();
                let (left, top, right, bottom) = (r.left(), r.top(), r.right(), r.bottom());
                let clamp = |v: i32, max: u32| v.clamp(0, max as i32) as u32;
                Some(OcrLine {
                    text: t.to_string(),
                    bbox: [
                        clamp(left, w),
                        clamp(top, h),
                        clamp(right, w),
                        clamp(bottom, h),
                    ],
                })
            })
            .collect())
    }
}
