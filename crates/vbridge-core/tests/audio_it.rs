mod common;

use common::fixture;
use vbridge_core::audio::{SAMPLE_RATE, SILENCE_DBFS, extract_pcm16k, peak_dbfs};

const SR: usize = SAMPLE_RATE as usize;
/// Sinus lavfi memakai amplitudo 1/8 (sekitar -18 dBFS), jauh di atas ambang hening.
const TONE_MIN_DBFS: f32 = -30.0;

#[test]
fn extracts_six_seconds_of_tone() {
    let pcm = extract_pcm16k(&fixture("three_scenes.mp4"))
        .unwrap()
        .unwrap();
    assert!(
        (pcm.len() as i64 - 6 * SR as i64).abs() <= SR as i64 / 10,
        "{} sampel",
        pcm.len()
    );
    assert!(
        peak_dbfs(&pcm) > TONE_MIN_DBFS,
        "puncak {}",
        peak_dbfs(&pcm)
    );
}

#[test]
fn video_without_audio_gives_none() {
    assert!(extract_pcm16k(&fixture("no_audio.mp4")).unwrap().is_none());
}

#[test]
fn silent_track_is_below_threshold() {
    let pcm = extract_pcm16k(&fixture("silent_audio.mp4"))
        .unwrap()
        .unwrap();
    assert!(!pcm.is_empty());
    assert!(peak_dbfs(&pcm) < SILENCE_DBFS);
}

#[test]
fn late_audio_is_padded_so_times_stay_aligned() {
    let pcm = extract_pcm16k(&fixture("late_audio.mp4")).unwrap().unwrap();
    // Audio mulai sekitar 0,98 s: 0,9 s pertama hening, detik ke-2 berbunyi.
    assert!(
        peak_dbfs(&pcm[..SR * 9 / 10]) < SILENCE_DBFS,
        "awal tidak hening"
    );
    assert!(
        peak_dbfs(&pcm[SR + SR / 4..2 * SR]) > TONE_MIN_DBFS,
        "detik kedua hening"
    );
    assert!(pcm.len() >= 2 * SR + SR / 2, "{} sampel", pcm.len());
}

#[test]
fn transport_stream_audio_starts_at_file_start() {
    let pcm = extract_pcm16k(&fixture("offset.ts")).unwrap().unwrap();
    assert!(
        (pcm.len() as i64 - 6 * SR as i64).abs() <= SR as i64 / 5,
        "{} sampel",
        pcm.len()
    );
    assert!(
        peak_dbfs(&pcm[..SR / 2]) > TONE_MIN_DBFS,
        "awal hening, berarti waktu bergeser"
    );
}
