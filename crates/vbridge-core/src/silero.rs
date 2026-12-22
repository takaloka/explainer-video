//! VAD Silero v5 lewat ONNX Runtime (fitur `onnx`).

use std::path::Path;
use std::sync::Mutex;

use ort::session::Session;
use ort::value::Tensor;

use crate::Result;
use crate::onnx::{model_err, open_session};
use crate::vad::{SpeechSpan, VoiceDetector, spans_from_flags};

/// Sampel per langkah pada 16 kHz (32 ms).
const CHUNK: usize = 512;
/// Silero v5 butuh 64 sampel terakhir langkah sebelumnya sebagai konteks.
const CONTEXT: usize = 64;
/// Probabilitas bicara minimal.
pub const SILERO_THRESHOLD: f32 = 0.5;

/// Silero VAD dengan model `silero_vad.onnx` (v5, 16 kHz).
pub struct SileroVad {
    session: Mutex<Session>,
    id: crate::cache::ModelId,
}

impl SileroVad {
    /// Muat model. Bila ONNX Runtime belum dimuat lewat
    /// [`crate::onnx::init_runtime`], dipakai `ORT_DYLIB_PATH`.
    pub fn new(model: &Path) -> Result<Self> {
        Ok(Self {
            session: Mutex::new(open_session(model)?),
            id: crate::cache::ModelId::new("silero:1", &[model]),
        })
    }

    /// Probabilitas bicara per langkah 32 ms.
    pub fn probabilities(&self, pcm16k: &[f32]) -> Result<Vec<f32>> {
        let mut session = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let err = |e: ort::Error| model_err("Silero gagal berjalan", e);
        let mut state = vec![0f32; 2 * 128];
        let mut context = vec![0f32; CONTEXT];
        let mut probs = Vec::with_capacity(pcm16k.len() / CHUNK);
        for chunk in pcm16k.as_chunks::<CHUNK>().0 {
            let mut input = Vec::with_capacity(CONTEXT + CHUNK);
            input.extend_from_slice(&context);
            input.extend_from_slice(chunk);
            let out = session
                .run(ort::inputs![
                    "input" => Tensor::from_array(([1usize, CONTEXT + CHUNK], input)).map_err(err)?,
                    "state" => Tensor::from_array(([2usize, 1, 128], state)).map_err(err)?,
                    "sr" => Tensor::from_array((Vec::<usize>::new(), vec![16_000i64])).map_err(err)?,
                ])
                .map_err(err)?;
            let (_, p) = out["output"].try_extract_tensor::<f32>().map_err(err)?;
            probs.push(p.first().copied().unwrap_or(0.0));
            let (_, st) = out["stateN"].try_extract_tensor::<f32>().map_err(err)?;
            state = st.to_vec();
            context.copy_from_slice(&chunk[CHUNK - CONTEXT..]);
        }
        Ok(probs)
    }
}

impl VoiceDetector for SileroVad {
    fn cache_id(&self) -> Option<String> {
        self.id.get()
    }

    fn detect(&self, pcm16k: &[f32]) -> Result<Vec<SpeechSpan>> {
        let flags: Vec<bool> = self
            .probabilities(pcm16k)?
            .into_iter()
            .map(|p| p >= SILERO_THRESHOLD)
            .collect();
        Ok(spans_from_flags(&flags, CHUNK as f64 / 16_000.0, 0.25, 0.1))
    }
}
