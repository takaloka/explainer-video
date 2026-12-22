//! M6 Sampler adaptif: pilih cap waktu frame kunci per shot sesuai profilnya.

use crate::profile::Profile;
use crate::visual::{CHANGE_DIFF, FrameStat, hamming};

/// Frame pilihan dalam rentang ini dari akhir jalur video dianggap terlalu dekat.
pub const VIDEO_END_MARGIN_S: f64 = 0.05;
/// dHash yang berbeda paling banyak sekian bit dianggap duplikat.
pub const DUPLICATE_BITS: u32 = 4;
/// Shot cinematic dan musik mendapat satu frame `puncak_objek` per kejadian
/// gerak objek: saat objek yang bergerak tampak terbesar. Pada kamera diam
/// (pengawas, parkiran, kelas) frame awal, tengah dan akhir sering kosong;
/// orang atau mobil hanya lewat sebentar (set video asli `eval/`).
/// Frame bergerak yang berjarak paling lama sekian detik satu kejadian.
pub const OBJECT_EVENT_GAP_S: f64 = 1.0;
/// Kejadian dengan lebih sedikit frame bergerak dari ini dianggap derau.
pub const OBJECT_EVENT_MIN_FRAMES: usize = 2;
/// Frame `akhir_shot` diambil sekian detik sebelum batas shot, di luar
/// separuh dissolve (sampai 1 s).
pub const END_MARGIN_S: f64 = 1.0;
/// Jarak minimal frame puncak objek ke frame lain.
pub const OBJECT_MIN_GAP_S: f64 = 1.0;

/// Frame proxy dengan kepadatan tepi di bawah ini dianggap kosong (layar
/// terminal yang hanya berisi kursor: 0,001; terminal berteks 0,03 ke atas;
/// rekaman kamera di set asli 0,013 ke atas, kecuali langit lembut,
/// dinding polos dan frame kabur).
pub const BLANK_EDGES: f32 = 0.005;

/// Jarak minimal dua frame perubahan pada motion graphics (maksimal 3 fps).
pub const MG_MIN_GAP_S: f64 = 1.0 / 3.0;

/// Satu frame yang dipilih.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pick {
    pub t_s: f64,
    pub reason: &'static str,
}

/// Prioritas alasan frame untuk pemangkas token (lebih besar lebih penting).
pub fn reason_priority(reason: &str) -> u8 {
    match reason {
        "awal_shot" => 4,
        "perubahan_visual" | "puncak_objek" => 3,
        "puncak_gerak" | "tengah_shot" | "akhir_shot" | "tengah_segmen" | "akhir_video" => 2,
        r if r.starts_with("interval_") => 1,
        _ => 0,
    }
}

/// Kejadian gerak objek dalam `frames` (urut waktu): deret frame dengan objek
/// bergerak yang berjarak paling lama [`OBJECT_EVENT_GAP_S`], minimal
/// [`OBJECT_EVENT_MIN_FRAMES`] frame. Hasilnya `(waktu, luas)` saat objek
/// tiap kejadian terbesar.
fn object_events(frames: &[&FrameStat]) -> Vec<(f64, f32)> {
    let mut out = Vec::new();
    let mut run: Vec<(f64, f32)> = Vec::new();
    let flush = |run: &mut Vec<(f64, f32)>, out: &mut Vec<(f64, f32)>| {
        if run.len() >= OBJECT_EVENT_MIN_FRAMES {
            let best = run
                .iter()
                .copied()
                .reduce(|a, b| if b.1 > a.1 { b } else { a });
            out.extend(best);
        }
        run.clear();
    };
    for f in frames {
        let area = f.motion.and_then(|m| m.local).map_or(0.0, |l| l.area);
        if area <= 0.0 {
            continue;
        }
        if run
            .last()
            .is_some_and(|l| f.t_s - l.0 > OBJECT_EVENT_GAP_S + 1e-9)
        {
            flush(&mut run, &mut out);
        }
        run.push((f.t_s, area));
    }
    flush(&mut run, &mut out);
    out
}

/// Pilih frame untuk shot `[start_s, end_s)` berprofil `profile`.
///
/// `stats` adalah statistik proxy seluruh video; `video_end_s` adalah akhir
/// jalur video (frame setelahnya diganti frame terakhir, alasan `akhir_video`).
pub fn plan_picks(
    start_s: f64,
    end_s: f64,
    profile: Profile,
    stats: &[FrameStat],
    video_end_s: f64,
) -> Vec<Pick> {
    let dur = end_s - start_s;
    if dur.is_nan() || dur <= 0.0 {
        return Vec::new();
    }
    let awal = Pick {
        t_s: start_s + 0.5f64.min(dur / 4.0),
        reason: "awal_shot",
    };
    // Frame proxy di dalam shot, tanpa yang pertama (selisihnya melintasi potongan).
    let inner: Vec<&FrameStat> = stats
        .iter()
        .filter(|f| f.t_s >= start_s && f.t_s < end_s)
        .skip(1)
        .collect();
    let every = |step: f64, stop: f64, reason: &'static str| -> Vec<Pick> {
        let mut out = Vec::new();
        let mut k = 1;
        loop {
            let t = start_s + step * k as f64;
            if t >= stop - 1e-9 {
                break out;
            }
            out.push(Pick { t_s: t, reason });
            k += 1;
        }
    };

    let mut picks: Vec<Pick> = match profile {
        Profile::TalkingHead => {
            let mut v = vec![awal];
            v.extend(every(10.0, end_s - 1.0, "interval_10s"));
            v
        }
        Profile::Cinematic | Profile::Music => {
            if dur <= 4.0 {
                vec![Pick {
                    t_s: start_s + dur / 2.0,
                    reason: "tengah_shot",
                }]
            } else {
                let mut v = vec![
                    awal,
                    Pick {
                        t_s: start_s + dur / 2.0,
                        reason: "tengah_shot",
                    },
                    Pick {
                        t_s: end_s - END_MARGIN_S,
                        reason: "akhir_shot",
                    },
                ];
                for (t, _) in object_events(&inner) {
                    if v.iter()
                        .all(|p| (p.t_s - t).abs() >= OBJECT_MIN_GAP_S - 1e-9)
                    {
                        v.push(Pick {
                            t_s: t,
                            reason: "puncak_objek",
                        });
                    }
                }
                v
            }
        }
        Profile::MotionGraphics => {
            let mut v = vec![awal];
            let mut last: Option<f64> = None;
            for f in &inner {
                if f.diff >= CHANGE_DIFF && last.is_none_or(|l| f.t_s - l >= MG_MIN_GAP_S - 1e-9) {
                    v.push(Pick {
                        t_s: f.t_s,
                        reason: "perubahan_visual",
                    });
                    last = Some(f.t_s);
                }
            }
            v
        }
        Profile::ScreenRecording => {
            let mut v = vec![awal];
            let mut last = awal.t_s;
            let mut acc = 0.0f32;
            for f in &inner {
                acc += f.diff;
                if acc >= CHANGE_DIFF {
                    v.push(Pick {
                        t_s: f.t_s,
                        reason: "perubahan_visual",
                    });
                    last = f.t_s;
                    acc = 0.0;
                } else if f.t_s - last >= 5.0 - 1e-9 {
                    v.push(Pick {
                        t_s: f.t_s,
                        reason: "interval_5s",
                    });
                    last = f.t_s;
                }
            }
            v
        }
        Profile::Action => {
            let mut v = vec![awal];
            v.extend(every(1.0, end_s - 0.25, "interval_1s"));
            if let Some(peak) = inner
                .iter()
                .filter(|f| f.diff > 0.0)
                .max_by(|a, b| a.diff.total_cmp(&b.diff))
                && v.iter().all(|p| (p.t_s - peak.t_s).abs() >= 0.25 - 1e-9)
            {
                v.push(Pick {
                    t_s: peak.t_s,
                    reason: "puncak_gerak",
                });
            }
            v
        }
    };

    // Frame kosong mengalah pada frame berisi di shot yang sama; shot yang
    // seluruhnya kosong tetap mendapat frame-nya.
    if !stats.is_empty() {
        let edges_at = |t: f64| {
            stats
                .iter()
                .min_by(|a, b| (a.t_s - t).abs().total_cmp(&(b.t_s - t).abs()))
                .map_or(0.0, |f| f.edges)
        };
        if picks.iter().any(|p| edges_at(p.t_s) >= BLANK_EDGES) {
            picks.retain(|p| edges_at(p.t_s) >= BLANK_EDGES);
        }
    }

    // Buang frame yang nyaris sama dengan frame berprioritas sama atau lebih tinggi.
    if !stats.is_empty() {
        let hash_at = |t: f64| {
            stats
                .iter()
                .min_by(|a, b| (a.t_s - t).abs().total_cmp(&(b.t_s - t).abs()))
                .map(|f| f.hash)
                .unwrap_or_default()
        };
        // Di antara prioritas sama, frame yang lebih akhir menang: teks dan
        // gambar sering bertambah sepanjang shot. Frame puncak objek tidak
        // pernah dibuang: dHash seluruh frame tidak melihat objek kecil.
        let mut order: Vec<Pick> = picks.clone();
        order.sort_by(|a, b| {
            reason_priority(b.reason)
                .cmp(&reason_priority(a.reason))
                .then(b.t_s.total_cmp(&a.t_s))
        });
        let mut kept: Vec<(Pick, u64)> = Vec::new();
        for p in order {
            let h = hash_at(p.t_s);
            if p.reason == "puncak_objek"
                || kept.iter().all(|(_, k)| hamming(*k, h) > DUPLICATE_BITS)
            {
                kept.push((p, h));
            }
        }
        picks = kept.into_iter().map(|(p, _)| p).collect();
    }

    // Jepit ke akhir jalur video, urutkan, dan buang waktu kembar.
    let last_ok = (video_end_s - VIDEO_END_MARGIN_S).max(0.0);
    for p in &mut picks {
        if p.t_s > last_ok {
            *p = Pick {
                t_s: last_ok,
                reason: "akhir_video",
            };
        }
    }
    picks.sort_by(|a, b| a.t_s.total_cmp(&b.t_s));
    picks.dedup_by(|b, a| (a.t_s - b.t_s).abs() < 1e-6);
    picks
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Statistik 4 fps; `hash` dibuat unik per frame kecuali diisi sendiri.
    fn stats(dur: f64, diff_at: &[(f64, f32)]) -> Vec<FrameStat> {
        let n = (dur * 4.0).round() as usize;
        (0..n)
            .map(|i| {
                let t = i as f64 / 4.0;
                let diff = diff_at
                    .iter()
                    .find(|(at, _)| (at - t).abs() < 1e-9)
                    .map_or(0.0, |(_, d)| *d);
                FrameStat {
                    t_s: t,
                    diff,
                    // Pola bit berbeda jauh antar frame.
                    hash: (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                    edges: 0.0,
                    still: 0.0,
                    flat: 0.0,
                    dissolve: 0.0,
                    motion: None,
                }
            })
            .collect()
    }

    fn times(p: &[Pick]) -> Vec<(f64, &'static str)> {
        p.iter()
            .map(|x| ((x.t_s * 1000.0).round() / 1000.0, x.reason))
            .collect()
    }

    #[test]
    fn priorities_follow_the_document() {
        assert_eq!(reason_priority("awal_shot"), 4);
        assert_eq!(reason_priority("perubahan_visual"), 3);
        for r in [
            "puncak_gerak",
            "tengah_shot",
            "akhir_shot",
            "tengah_segmen",
            "akhir_video",
        ] {
            assert_eq!(reason_priority(r), 2, "{r}");
        }
        for r in ["interval_10s", "interval_5s", "interval_1s"] {
            assert_eq!(reason_priority(r), 1, "{r}");
        }
        assert_eq!(reason_priority("tidak_dikenal"), 0);
    }

    #[test]
    fn talking_head_takes_start_and_every_10s() {
        let p = plan_picks(0.0, 25.0, Profile::TalkingHead, &stats(25.0, &[]), 25.0);
        assert_eq!(
            times(&p),
            vec![
                (0.5, "awal_shot"),
                (10.0, "interval_10s"),
                (20.0, "interval_10s")
            ]
        );
    }

    #[test]
    fn short_cinematic_shot_takes_its_middle() {
        let p = plan_picks(2.0, 5.0, Profile::Cinematic, &stats(6.0, &[]), 6.0);
        assert_eq!(times(&p), vec![(3.5, "tengah_shot")]);
    }

    #[test]
    fn long_cinematic_shot_takes_start_middle_end() {
        // Akhir 1 s sebelum batas: dissolve sampai 1 s di kedua sisi pusatnya
        // (iklan Chrome asli: frame 0,5 s sebelum batas sudah setengah campuran).
        let p = plan_picks(0.0, 6.0, Profile::Music, &stats(6.0, &[]), 6.0);
        assert_eq!(
            times(&p),
            vec![
                (0.5, "awal_shot"),
                (3.0, "tengah_shot"),
                (5.0, "akhir_shot")
            ]
        );
    }

    #[test]
    fn screen_picks_on_change_and_every_5s() {
        let s = stats(14.0, &[(3.0, 0.05), (4.0, 0.01), (4.25, 0.015)]);
        let p = plan_picks(0.0, 14.0, Profile::ScreenRecording, &s, 14.0);
        assert_eq!(
            times(&p),
            vec![
                (0.5, "awal_shot"),
                (3.0, "perubahan_visual"),
                (4.25, "perubahan_visual"),
                (9.25, "interval_5s"),
            ]
        );
    }

    #[test]
    fn motion_graphics_takes_changes_at_most_3_per_second() {
        let s = stats(2.0, &[(0.75, 0.1), (1.0, 0.1), (1.25, 0.1), (1.5, 0.1)]);
        let p = plan_picks(0.0, 2.0, Profile::MotionGraphics, &s, 2.0);
        assert_eq!(
            times(&p),
            vec![
                (0.5, "awal_shot"),
                (0.75, "perubahan_visual"),
                (1.25, "perubahan_visual"),
            ]
        );
    }

    #[test]
    fn first_proxy_frame_of_a_shot_is_not_a_change() {
        // Selisih besar di 2,0 s adalah potongan dari shot sebelumnya.
        let s = stats(4.0, &[(2.0, 0.9)]);
        let p = plan_picks(2.0, 4.0, Profile::MotionGraphics, &s, 4.0);
        assert_eq!(times(&p), vec![(2.5, "awal_shot")]);
    }

    #[test]
    fn action_takes_every_second_and_the_motion_peak() {
        let s = stats(4.0, &[(1.5, 0.3), (2.25, 0.6)]);
        let p = plan_picks(0.0, 4.0, Profile::Action, &s, 4.0);
        assert_eq!(
            times(&p),
            vec![
                (0.5, "awal_shot"),
                (1.0, "interval_1s"),
                (2.0, "interval_1s"),
                (2.25, "puncak_gerak"),
                (3.0, "interval_1s"),
            ]
        );
    }

    #[test]
    fn near_duplicates_are_dropped_keeping_higher_priority() {
        // Video diam: semua frame proxy punya hash sama.
        let mut s = stats(25.0, &[]);
        for f in &mut s {
            f.hash = 0xF0F0;
        }
        let p = plan_picks(0.0, 25.0, Profile::TalkingHead, &s, 25.0);
        assert_eq!(times(&p), vec![(0.5, "awal_shot")]);
    }

    #[test]
    fn picks_never_pass_video_end() {
        // Audio 10 s, video hanya sampai 4 s.
        let p = plan_picks(0.0, 10.0, Profile::Cinematic, &stats(4.0, &[]), 4.0);
        assert!(
            p.iter().all(|x| x.t_s <= 4.0 - VIDEO_END_MARGIN_S + 1e-9),
            "{p:?}"
        );
        assert_eq!(p.last().unwrap().reason, "akhir_video");
        // Dua pilihan yang sama-sama terjepit di akhir video jadi satu.
        assert_eq!(
            p.iter().filter(|x| x.reason == "akhir_video").count(),
            1,
            "{p:?}"
        );
    }

    #[test]
    fn very_short_shot_still_gets_a_frame_inside_it() {
        let p = plan_picks(1.0, 1.4, Profile::TalkingHead, &stats(2.0, &[]), 2.0);
        assert_eq!(p.len(), 1);
        assert!(p[0].t_s >= 1.0 && p[0].t_s < 1.4, "{p:?}");
    }

    #[test]
    fn without_proxy_stats_nothing_is_deduplicated() {
        let p = plan_picks(0.0, 25.0, Profile::TalkingHead, &[], 25.0);
        assert_eq!(p.len(), 3);
    }
    /// Pasang gerak objek seluas `area` pada frame proxy ke-`i` (4 fps).
    fn with_objects(st: &mut [FrameStat], areas: &[(usize, f32)]) {
        for &(i, area) in areas {
            st[i].motion = Some(crate::motion::GlobalMotion {
                valid: 0.9,
                local: Some(crate::motion::LocalMotion {
                    area,
                    ..Default::default()
                }),
                ..Default::default()
            });
        }
    }

    #[test]
    fn cinematic_takes_one_object_peak_per_motion_event() {
        // Kamera parkir diam (set asli person-bicycle-car): orang lewat di
        // 1..3 s, lalu mobil yang lebih besar di 4,5..6,5 s, masih dalam 15 s yang
        // sama. Tiap kejadian mendapat frame di saat objeknya terbesar; satu
        // frame bergerak sendirian (9 s) dianggap derau.
        let mut st = stats(20.0, &[]);
        let mut areas: Vec<(usize, f32)> = (4..=12)
            .map(|i| (i, if i == 8 { 0.12 } else { 0.1 }))
            .collect();
        areas.extend((18..=26).map(|i| (i, if i == 22 { 0.35 } else { 0.3 })));
        areas.push((36, 0.2));
        with_objects(&mut st, &areas);
        let p = plan_picks(0.0, 20.0, Profile::Cinematic, &st, 20.0);
        let peaks: Vec<f64> = p
            .iter()
            .filter(|x| x.reason == "puncak_objek")
            .map(|x| x.t_s)
            .collect();
        assert_eq!(peaks, vec![2.0, 5.5]);
        assert_eq!(reason_priority("puncak_objek"), 3);
    }

    #[test]
    fn object_peaks_are_kept_when_the_frame_hash_does_not_change() {
        // Ruang kelas (set asli): kamera diam, pria berdiri dari kursi di 4,75 s.
        // dHash seluruh frame tidak berubah karena orangnya kecil di frame.
        let mut st = stats(16.0, &[]);
        for f in &mut st {
            f.hash = 0xF0F0;
        }
        with_objects(&mut st, &[(18, 0.1), (19, 0.13), (20, 0.11)]);
        let p = plan_picks(0.0, 16.0, Profile::Cinematic, &st, 16.0);
        assert_eq!(times(&p), vec![(0.5, "awal_shot"), (4.75, "puncak_objek")]);
    }

    #[test]
    fn blank_frames_give_way_to_frames_with_content() {
        // Rekaman terminal asli: 0..5 s layar kosong (hanya kursor), lalu
        // perintah muncul. Frame awal yang kosong dulu menjadi satu-satunya
        // gambar di payload.
        let mut st = stats(12.0, &[(8.0, 0.05)]);
        for f in &mut st {
            f.edges = if f.t_s < 5.0 { 0.001 } else { 0.04 };
        }
        let p = plan_picks(0.0, 12.0, Profile::ScreenRecording, &st, 12.0);
        assert_eq!(
            times(&p),
            vec![(5.5, "interval_5s"), (8.0, "perubahan_visual")]
        );
    }

    #[test]
    fn a_shot_that_is_all_blank_keeps_its_frames() {
        let mut st = stats(12.0, &[(8.0, 0.05)]);
        for f in &mut st {
            f.edges = 0.001;
        }
        let p = plan_picks(0.0, 12.0, Profile::ScreenRecording, &st, 12.0);
        assert_eq!(p.first().map(|x| x.reason), Some("awal_shot"));
    }

    #[test]
    fn later_of_two_equal_priority_duplicates_is_kept() {
        // Iklan Chrome asli: teks kedua muncul pelan di akhir shot. Frame
        // tengah dan akhir nyaris sama; frame akhir sudah memuat lebih banyak.
        let mut st = stats(8.0, &[]);
        for f in &mut st {
            if f.t_s >= 2.0 {
                f.hash = 0xF0F0;
            }
        }
        let p = plan_picks(0.0, 8.0, Profile::Cinematic, &st, 8.0);
        assert_eq!(times(&p), vec![(0.5, "awal_shot"), (7.0, "akhir_shot")]);
    }
}
