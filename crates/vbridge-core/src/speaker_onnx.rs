//! Embedding pembicara CAM++ WeSpeaker lewat ONNX Runtime (fitur `onnx`).

use std::path::Path;
use std::sync::Mutex;

use ort::session::Session;
use ort::value::Tensor;

use crate::Result;
use crate::diarize::SpeakerEmbedder;
use crate::fbank::{NUM_MEL, fbank};
use crate::onnx::{model_err, open_session};

/// Embedding CAM++ (`wespeaker_en_voxceleb_CAM++.onnx`): masukan fbank
/// 80 bin `[1, T, 80]` dari sampel ×32768, dikurangi rerata per bin;
/// keluaran `[1, 512]`.
pub struct CamEmbedder {
    session: Mutex<Session>,
    id: crate::cache::ModelId,
}

impl CamEmbedder {
    /// Muat model. Bila ONNX Runtime belum dimuat lewat
    /// [`crate::onnx::init_runtime`], dipakai `ORT_DYLIB_PATH`.
    pub fn new(model: &Path) -> Result<Self> {
        Ok(Self {
            session: Mutex::new(open_session(model)?),
            id: crate::cache::ModelId::new("cam:1", &[model]),
        })
    }
}

impl SpeakerEmbedder for CamEmbedder {
    fn cache_id(&self) -> Option<String> {
        self.id.get()
    }

    fn embed(&self, pcm16k: &[f32]) -> Result<Vec<f32>> {
        let scaled: Vec<f32> = pcm16k.iter().map(|v| v * 32768.0).collect();
        let fb = fbank(&scaled);
        if fb.is_empty() {
            return Ok(Vec::new());
        }
        let mut mean = [0f32; NUM_MEL];
        for f in &fb {
            for (m, v) in mean.iter_mut().zip(f) {
                *m += v;
            }
        }
        for m in &mut mean {
            *m /= fb.len() as f32;
        }
        let feats: Vec<f32> = fb
            .iter()
            .flat_map(|f| f.iter().zip(&mean).map(|(v, m)| v - m))
            .collect();
        let err = |e: ort::Error| model_err("CAM++ gagal berjalan", e);
        let mut session = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let out = session
            .run(ort::inputs![
                "feats" => Tensor::from_array(([1usize, fb.len(), NUM_MEL], feats)).map_err(err)?,
            ])
            .map_err(err)?;
        let (_, e) = out["embs"].try_extract_tensor::<f32>().map_err(err)?;
        Ok(e.to_vec())
    }

    /// Dikalibrasi pada suara sintetis flite: 0,6 sampai 0,65 memberi jumlah
    /// pembicara yang benar di 9 dari 10 kasus; perlu dikalibrasi ulang dengan
    /// suara asli (jarak WeSpeaker untuk suara asli biasanya lebih kecil).
    fn threshold(&self) -> f32 {
        0.6
    }
}
