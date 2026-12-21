mod common;

use common::fixture;
use vbridge_core::shots::{DEFAULT_THRESHOLD, detect_cuts};

fn assert_cuts_near(cuts: &[f64], expected: &[f64]) {
    assert_eq!(cuts.len(), expected.len(), "potongan {cuts:?}");
    for (c, e) in cuts.iter().zip(expected) {
        assert!(
            (c - e).abs() <= 0.1,
            "potongan {cuts:?}, harap {expected:?}"
        );
    }
}

#[test]
fn finds_two_cuts_in_three_scenes() {
    let cuts = detect_cuts(&fixture("three_scenes.mp4"), 0, DEFAULT_THRESHOLD).unwrap();
    assert_cuts_near(&cuts, &[2.0, 4.0]);
}

#[test]
fn transport_stream_cuts_are_relative_to_file_start() {
    let cuts = detect_cuts(&fixture("offset.ts"), 0, DEFAULT_THRESHOLD).unwrap();
    assert_cuts_near(&cuts, &[2.0, 4.0]);
}

#[test]
fn rotated_video_cuts_unchanged() {
    let cuts = detect_cuts(&fixture("rotated.mp4"), 0, DEFAULT_THRESHOLD).unwrap();
    assert_cuts_near(&cuts, &[2.0, 4.0]);
}

#[test]
fn single_long_shot_has_no_cuts() {
    let cuts = detect_cuts(&fixture("long_shot.mp4"), 0, DEFAULT_THRESHOLD).unwrap();
    assert!(cuts.is_empty(), "{cuts:?}");
}

#[test]
fn threshold_outside_0_to_100_is_rejected() {
    let p = fixture("three_scenes.mp4");
    for bad in [-1.0, 101.0, f64::NAN] {
        let err = detect_cuts(&p, 0, bad).unwrap_err();
        assert!(
            matches!(err, vbridge_core::Error::InvalidOption(_)),
            "{bad}: {err:?}"
        );
    }
}
