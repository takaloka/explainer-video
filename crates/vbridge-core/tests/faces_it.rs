mod common;

use common::fixture;
use vbridge_core::faces::{DETECT_H, DETECT_W, grab_rgb};

#[test]
fn grabs_rgb_frame_at_detector_size() {
    let rgb = grab_rgb(&fixture("three_scenes.mp4"), 0, 3.0).unwrap();
    assert_eq!(rgb.len(), (DETECT_W * DETECT_H * 3) as usize);
    // Adegan kedua merah: piksel tengah didominasi kanal R.
    let mid = ((DETECT_H / 2 * DETECT_W + DETECT_W / 2) * 3) as usize;
    assert!(
        rgb[mid] > 200 && rgb[mid + 1] < 60 && rgb[mid + 2] < 60,
        "{:?}",
        &rgb[mid..mid + 3]
    );
}

#[test]
fn grab_of_missing_file_is_not_found() {
    let err = grab_rgb(std::path::Path::new("/tidak/ada.mp4"), 0, 0.0).unwrap_err();
    assert!(matches!(err, vbridge_core::Error::NotFound(_)), "{err:?}");
}

#[test]
fn grab_near_the_end_of_a_low_fps_video_steps_back() {
    // Frame terakhir mulai di 5 s; seek ke 5,4 s di belakang frame itu.
    let rgb = grab_rgb(&fixture("one_fps.mp4"), 0, 5.4).unwrap();
    assert_eq!(rgb.len(), (DETECT_W * DETECT_H * 3) as usize);
}
