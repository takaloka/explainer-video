#[macro_use]
mod common;

use common::fixture;
use vbridge_core::audio::extract_pcm16k;
use vbridge_core::vad::{EnergyVad, VoiceDetector, speech_ratio};

fn spans_of(name: &str) -> Vec<vbridge_core::vad::SpeechSpan> {
    let pcm = extract_pcm16k(&fixture(name)).unwrap().unwrap();
    EnergyVad.detect(&pcm).unwrap()
}

#[test]
fn energy_vad_finds_flite_speech() {
    skip_without_fixtures!("speech.mp4");
    let spans = spans_of("speech.mp4");
    assert!(speech_ratio(&spans, 0.0, 0.9) < 0.05, "{spans:?}");
    assert!(speech_ratio(&spans, 1.0, 9.0) >= 0.6, "{spans:?}");
}

#[test]
fn energy_vad_ignores_steady_chord() {
    let spans = spans_of("chord.mp4");
    assert!(speech_ratio(&spans, 0.0, 6.0) < 0.1, "{spans:?}");
}

#[test]
fn energy_vad_ignores_steady_noise() {
    let spans = spans_of("noise_audio.mp4");
    assert!(speech_ratio(&spans, 0.0, 6.0) < 0.1, "{spans:?}");
}
