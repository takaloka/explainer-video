//! Tes model ONNX asli. Jalan hanya dengan `--features onnx`; tes yang butuh
//! runtime atau file model dilewati bila variabel lingkungannya kosong:
//! `VBRIDGE_ORT_LIB` (path libonnxruntime), `VBRIDGE_SILERO_MODEL`,
//! `VBRIDGE_FACE_MODEL`, `VBRIDGE_FACE_IMAGE` (PNG berisi satu wajah).
#![cfg(feature = "onnx")]

mod common;

use std::path::PathBuf;

use common::fixture;
use vbridge_core::audio::extract_pcm16k;
use vbridge_core::silero::SileroVad;
use vbridge_core::vad::{VoiceDetector, speech_ratio};

/// Path dari variabel lingkungan, atau `None` (tes dilewati) bila kosong.
fn env_path(var: &str) -> Option<PathBuf> {
    match std::env::var_os(var) {
        Some(v) if !v.is_empty() => Some(PathBuf::from(v)),
        _ => {
            eprintln!("dilewati: {var} kosong");
            None
        }
    }
}

fn runtime() -> Option<()> {
    let lib = env_path("VBRIDGE_ORT_LIB")?;
    vbridge_core::onnx::init_runtime(Some(&lib)).unwrap();
    Some(())
}

#[test]
fn missing_silero_model_is_reported_with_its_path() {
    let err = SileroVad::new(std::path::Path::new("/tidak/ada/silero.onnx"))
        .err()
        .expect("harus gagal");
    assert!(err.to_string().contains("/tidak/ada/silero.onnx"), "{err}");
}

#[test]
fn missing_runtime_library_is_an_error_not_a_panic() {
    // Path yang tidak ada: galat jelas. (Tidak memuat apa pun, jadi aman
    // berjalan bersama tes lain yang memuat runtime asli.)
    let err = vbridge_core::onnx::init_runtime(Some(std::path::Path::new(
        "/tidak/ada/libonnxruntime.so",
    )))
    .unwrap_err();
    assert!(
        err.to_string().contains("/tidak/ada/libonnxruntime.so"),
        "{err}"
    );
}

#[test]
fn silero_finds_flite_speech() {
    let (Some(()), Some(model)) = (runtime(), env_path("VBRIDGE_SILERO_MODEL")) else {
        return;
    };
    let vad = SileroVad::new(&model).unwrap();
    let pcm = extract_pcm16k(&fixture("speech.mp4")).unwrap().unwrap();
    let spans = vad.detect(&pcm).unwrap();
    assert!(speech_ratio(&spans, 0.0, 0.9) < 0.05, "{spans:?}");
    assert!(speech_ratio(&spans, 1.0, 9.0) >= 0.6, "{spans:?}");
}

#[test]
fn silero_ignores_steady_chord() {
    let (Some(()), Some(model)) = (runtime(), env_path("VBRIDGE_SILERO_MODEL")) else {
        return;
    };
    let vad = SileroVad::new(&model).unwrap();
    let pcm = extract_pcm16k(&fixture("chord.mp4")).unwrap().unwrap();
    let spans = vad.detect(&pcm).unwrap();
    assert!(speech_ratio(&spans, 0.0, 6.0) < 0.1, "{spans:?}");
}
