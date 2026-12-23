//! Pembeda pembicara pada suara sintetis flite (tanpa model).

#[macro_use]
mod common;

use common::fixture;
use vbridge_core::audio::extract_pcm16k;
use vbridge_core::diarize::{MfccEmbedder, Turn, count_speakers, diarize};
use vbridge_core::vad::{EnergyVad, VoiceDetector};

fn turns_of(name: &str, n: Option<usize>) -> Vec<Turn> {
    let pcm = extract_pcm16k(&fixture(name)).unwrap().unwrap();
    let spans = EnergyVad.detect(&pcm).unwrap();
    diarize(&pcm, &spans, &MfccEmbedder, n).unwrap()
}

/// Porsi waktu bicara yang labelnya cocok dengan kebenaran (blok 3 s
/// bergantian A, B, A, B; label boleh tertukar).
pub fn alternating_accuracy(turns: &[Turn]) -> f64 {
    let truth = |t: f64| ((t / 3.0).floor() as usize) % 2;
    let (mut same, mut swap, mut total) = (0.0, 0.0, 0.0);
    for tr in turns {
        let mut t = tr.start_s;
        while t < tr.end_s {
            let step = 0.01f64.min(tr.end_s - t);
            let g = truth(t + step / 2.0);
            if tr.speaker == g {
                same += step;
            }
            if tr.speaker == 1 - g {
                swap += step;
            }
            total += step;
            t += step;
        }
    }
    f64::max(same, swap) / total
}

#[test]
fn two_flite_voices_are_two_speakers() {
    skip_without_fixtures!("two_voices.mp4");
    let turns = turns_of("two_voices.mp4", None);
    assert_eq!(count_speakers(&turns), 2, "{turns:?}");
    let acc = alternating_accuracy(&turns);
    assert!(acc >= 0.85, "akurasi {acc:.2}: {turns:?}");
}

#[test]
fn single_voice_is_one_speaker() {
    skip_without_fixtures!("one_voice.mp4");
    let turns = turns_of("one_voice.mp4", None);
    assert!(!turns.is_empty());
    assert_eq!(count_speakers(&turns), 1, "{turns:?}");
}

#[test]
fn num_speakers_splits_two_male_voices() {
    skip_without_fixtures!("two_male_voices.mp4");
    let turns = turns_of("two_male_voices.mp4", Some(2));
    assert_eq!(count_speakers(&turns), 2, "{turns:?}");
    let acc = alternating_accuracy(&turns);
    assert!(acc >= 0.85, "akurasi {acc:.2}: {turns:?}");
}
