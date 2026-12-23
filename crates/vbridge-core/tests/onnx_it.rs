//! Tes model ONNX asli. Jalan hanya dengan `--features onnx`; tes yang butuh
//! runtime atau file model dilewati bila variabel lingkungannya kosong:
//! `VBRIDGE_ORT_LIB` (path libonnxruntime), `VBRIDGE_SILERO_MODEL`,
//! `VBRIDGE_FACE_MODEL`, `VBRIDGE_FACE_IMAGE` (PNG berisi satu wajah),
//! `VBRIDGE_SPEAKER_MODEL` (`wespeaker_en_voxceleb_CAM++.onnx`).
#![cfg(feature = "onnx")]

#[macro_use]
mod common;

use std::path::PathBuf;

use common::fixture;
use vbridge_core::audio::extract_pcm16k;
use vbridge_core::faces::{DETECT_H, DETECT_W, FaceDetector, UltraFace, grab_rgb};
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
    skip_without_fixtures!("speech.mp4");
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

#[test]
fn missing_face_model_is_reported_with_its_path() {
    let err = UltraFace::new(std::path::Path::new("/tidak/ada/wajah.onnx"))
        .err()
        .expect("harus gagal");
    assert!(err.to_string().contains("/tidak/ada/wajah.onnx"), "{err}");
}

#[test]
fn ultraface_finds_one_face_in_photo() {
    let (Some(()), Some(model), Some(image)) = (
        runtime(),
        env_path("VBRIDGE_FACE_MODEL"),
        env_path("VBRIDGE_FACE_IMAGE"),
    ) else {
        return;
    };
    let det = UltraFace::new(&model).unwrap();
    let rgb = grab_rgb(&image, 0, 0.0).unwrap();
    let faces = det.detect(&rgb, DETECT_W, DETECT_H).unwrap();
    assert_eq!(faces.len(), 1, "{faces:?}");
    let a = faces[0].area();
    assert!(a > 0.01 && a < 0.5, "{faces:?}");
}

#[test]
fn ultraface_finds_no_face_in_test_patterns() {
    let (Some(()), Some(model)) = (runtime(), env_path("VBRIDGE_FACE_MODEL")) else {
        return;
    };
    let det = UltraFace::new(&model).unwrap();
    for (name, t) in [
        ("three_scenes.mp4", 1.0),
        ("three_scenes.mp4", 5.0),
        ("pan.mp4", 2.0),
    ] {
        let rgb = grab_rgb(&fixture(name), 0, t).unwrap();
        let faces = det.detect(&rgb, DETECT_W, DETECT_H).unwrap();
        assert!(faces.is_empty(), "{name}@{t}: {faces:?}");
    }
}

#[test]
fn missing_speaker_model_is_reported_with_its_path() {
    let err =
        vbridge_core::speaker_onnx::CamEmbedder::new(std::path::Path::new("/tidak/ada/cam.onnx"))
            .err()
            .expect("harus gagal");
    assert!(err.to_string().contains("/tidak/ada/cam.onnx"), "{err}");
}

#[test]
fn cam_embedding_matches_python() {
    use vbridge_core::diarize::SpeakerEmbedder;
    let (Some(()), Some(model)) = (runtime(), env_path("VBRIDGE_SPEAKER_MODEL")) else {
        return;
    };
    let cam = vbridge_core::speaker_onnx::CamEmbedder::new(&model).unwrap();
    // Sinyal yang sama dengan tests/data/cam_ref.json (sebelum dikali 32768).
    let x: Vec<f32> = (0..24000)
        .map(|n| {
            let n = n as f64;
            let pi2 = 2.0 * std::f64::consts::PI;
            (0.3 * (pi2 * (100.0 * n / 16000.0 + 3000.0 * n * n / (2.0 * 24000.0 * 16000.0))).sin()
                + 0.05 * (pi2 * 4000.0 * n / 16000.0).sin()) as f32
        })
        .collect();
    let ours = cam.embed(&x).unwrap();
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("data/cam_ref.json")).unwrap();
    let theirs: Vec<f32> = reference["embedding"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    assert_eq!(ours.len(), theirs.len());
    let dot: f32 = ours.iter().zip(&theirs).map(|(a, b)| a * b).sum();
    let na = ours.iter().map(|v| v * v).sum::<f32>().sqrt();
    let nb = theirs.iter().map(|v| v * v).sum::<f32>().sqrt();
    let cos = dot / (na * nb);
    assert!(cos > 0.999, "kosinus {cos}");
}

fn cam_turns(name: &str) -> Vec<vbridge_core::diarize::Turn> {
    use vbridge_core::vad::EnergyVad;
    let model = env_path("VBRIDGE_SPEAKER_MODEL").unwrap();
    let cam = vbridge_core::speaker_onnx::CamEmbedder::new(&model).unwrap();
    let pcm = extract_pcm16k(&fixture(name)).unwrap().unwrap();
    let spans = EnergyVad.detect(&pcm).unwrap();
    vbridge_core::diarize::diarize(&pcm, &spans, &cam, None).unwrap()
}

#[test]
fn cam_separates_two_male_voices_and_keeps_one_voice_whole() {
    skip_without_fixtures!("one_voice.mp4", "two_male_voices.mp4");
    use vbridge_core::diarize::count_speakers;
    let (Some(()), Some(_)) = (runtime(), env_path("VBRIDGE_SPEAKER_MODEL")) else {
        return;
    };
    let two = cam_turns("two_male_voices.mp4");
    assert_eq!(count_speakers(&two), 2, "{two:?}");
    let one = cam_turns("one_voice.mp4");
    assert_eq!(count_speakers(&one), 1, "{one:?}");
}

#[test]
fn gpu_device_without_gpu_runtime_falls_back_to_cpu_with_the_same_spans() {
    skip_without_fixtures!("speech.mp4");
    use vbridge_core::gpu::OnnxDevice;
    let (Some(()), Some(model)) = (runtime(), env_path("VBRIDGE_SILERO_MODEL")) else {
        return;
    };
    let pcm = extract_pcm16k(&fixture("speech.mp4")).unwrap().unwrap();
    vbridge_core::onnx::set_device(OnnxDevice::Cpu);
    let cpu = SileroVad::new(&model).unwrap().detect(&pcm).unwrap();
    let report = vbridge_core::onnx::device_report(OnnxDevice::Cuda);
    let used = vbridge_core::onnx::effective_provider(OnnxDevice::Cuda);
    vbridge_core::onnx::set_device(OnnxDevice::Cuda);
    let gpu = SileroVad::new(&model).unwrap().detect(&pcm);
    vbridge_core::onnx::set_device(OnnxDevice::Cpu);
    if used == "CPU" {
        assert!(
            report.contains("CPU") && report.contains("CUDA"),
            "{report}"
        );
        assert_eq!(gpu.unwrap(), cpu);
    } else {
        assert!(gpu.is_ok());
    }
}
