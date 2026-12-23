#[macro_use]
mod common;

use common::fixture;
use vbridge_core::probe::probe;
use vbridge_core::visual::{CHANGE_DIFF, FrameStat, proxy_dims, proxy_stats, shot_visual};

fn stats(name: &str) -> (Vec<FrameStat>, f64) {
    let p = fixture(name);
    let info = probe(&p).unwrap();
    (proxy_stats(&p, &info).unwrap(), info.duration_s)
}

#[test]
fn stats_cover_duration_at_4fps() {
    let (s, _) = stats("three_scenes.mp4");
    assert!((s.len() as i64 - 24).abs() <= 1, "{}", s.len());
    assert_eq!(s[0].t_s, 0.0);
    assert!((s[1].t_s - 0.25).abs() < 1e-9);
    // Potongan adegan di 2 s dan 4 s tampak sebagai selisih besar.
    let big: Vec<f64> = s.iter().filter(|f| f.diff > 0.1).map(|f| f.t_s).collect();
    assert_eq!(big, vec![2.0, 4.0], "{s:?}");
}

#[test]
fn proxy_keeps_display_aspect() {
    let p = fixture("rotated.mp4");
    assert_eq!(proxy_dims(&probe(&p).unwrap()), (160, 214));
    let a = fixture("anamorphic.mp4");
    assert_eq!(proxy_dims(&probe(&a).unwrap()), (160, 90));
}

#[test]
fn pan_has_high_motion() {
    let (s, d) = stats("pan.mp4");
    let v = shot_visual(&s, 0.0, d);
    assert!(v.motion >= 0.08, "{v:?}");
}

#[test]
fn text_page_is_still_and_dense() {
    skip_without_fixtures!("text_page.mp4");
    let (s, _) = stats("text_page.mp4");
    let v = shot_visual(&s, 0.5, 2.9);
    assert!(v.motion < 0.006, "{v:?}");
    assert!(v.text_density >= 0.06, "{v:?}");
    // Halaman berganti di 3 s dan 6 s.
    let changes: Vec<f64> = s
        .iter()
        .filter(|f| f.diff > CHANGE_DIFF)
        .map(|f| f.t_s)
        .collect();
    assert_eq!(changes, vec![3.0, 6.0], "{s:?}");
}

#[test]
fn promo_changes_often() {
    skip_without_fixtures!("promo.mp4");
    let (s, d) = stats("promo.mp4");
    let v = shot_visual(&s, 0.0, d);
    assert!(v.change_rate >= 0.5, "{v:?}");
    assert!(v.text_density >= 0.06, "{v:?}");
}

#[test]
fn still_color_has_no_motion_or_edges() {
    skip_without_fixtures!("speech.mp4");
    let (s, d) = stats("speech.mp4");
    let v = shot_visual(&s, 0.0, d);
    assert_eq!(v.motion, 0.0, "{v:?}");
    assert_eq!(v.text_density, 0.0, "{v:?}");
}
