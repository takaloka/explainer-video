mod common;

use common::fixture;
use vbridge_core::frames::extract_frame;

fn centre_rgb(p: &std::path::Path) -> (u32, u32, [u8; 3]) {
    let img = image::open(p).unwrap().to_rgb8();
    let (w, h) = img.dimensions();
    let px = img.get_pixel(w / 2, h / 2).0;
    (w, h, px)
}

fn is_red(px: [u8; 3]) -> bool {
    px[0] > 200 && px[1] < 60 && px[2] < 60
}

#[test]
fn frame_in_middle_scene_is_red() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("f.jpg");
    extract_frame(&fixture("three_scenes.mp4"), 0, 3.0, (160, 120), &out).unwrap();
    let (w, h, px) = centre_rgb(&out);
    assert_eq!((w, h), (160, 120));
    assert!(is_red(px), "{px:?}");
}

#[test]
fn transport_stream_frame_uses_file_relative_time() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("f.jpg");
    extract_frame(&fixture("offset.ts"), 0, 3.0, (160, 120), &out).unwrap();
    let (_, _, px) = centre_rgb(&out);
    assert!(is_red(px), "{px:?}");
}

/// Banyaknya lompatan warna besar di sepanjang deretan piksel.
fn colour_jumps(px: impl Iterator<Item = [u8; 3]>) -> usize {
    let v: Vec<[u8; 3]> = px.collect();
    v.windows(2)
        .filter(|w| {
            (0..3)
                .map(|i| w[0][i].abs_diff(w[1][i]) as u32)
                .sum::<u32>()
                > 90
        })
        .count()
}

#[test]
fn rotated_video_frame_comes_out_upright() {
    // Detik 5 = smptebars: palang warna tegak. Setelah rotasi tampilan 90°,
    // palang itu harus jadi mendatar, jadi kolom tengah melintasi banyak warna.
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("f.jpg");
    extract_frame(&fixture("rotated.mp4"), 0, 5.0, (240, 320), &out).unwrap();
    let img = image::open(&out).unwrap().to_rgb8();
    assert_eq!(img.dimensions(), (240, 320));
    let (w, h) = img.dimensions();
    let col = colour_jumps((0..h).map(|y| img.get_pixel(w / 3, y).0));
    let row = colour_jumps((0..w).map(|x| img.get_pixel(x, h / 3).0));
    assert!(
        col > row,
        "kolom {col} lompatan, baris {row}: frame tidak diputar"
    );
}

#[test]
fn frame_near_the_end_still_extracts() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("f.jpg");
    extract_frame(&fixture("three_scenes.mp4"), 0, 5.97, (160, 120), &out).unwrap();
    assert!(out.exists());
}

#[test]
fn time_past_the_end_is_an_error_not_an_empty_file() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("f.jpg");
    let err = extract_frame(&fixture("three_scenes.mp4"), 0, 60.0, (160, 120), &out);
    assert!(err.is_err());
    assert!(!out.exists());
}

#[test]
fn output_folder_is_created() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("frames").join("000000.jpg");
    extract_frame(&fixture("three_scenes.mp4"), 0, 1.0, (160, 120), &out).unwrap();
    assert!(out.exists());
}

#[test]
fn anamorphic_frame_is_stretched_to_display_size() {
    // smptebars 720x576 dengan SAR 64:45: tampil 1024x576.
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("f.jpg");
    extract_frame(&fixture("anamorphic.mp4"), 0, 1.0, (1024, 576), &out).unwrap();
    let (w, h, _) = centre_rgb(&out);
    assert_eq!((w, h), (1024, 576));
}
