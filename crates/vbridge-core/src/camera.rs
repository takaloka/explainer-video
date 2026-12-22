//! M7 deskripsi gerak: ubah gerak global per pasang frame proxy menjadi
//! kalimat gerak kamera dan gerak objek per segmen.

use crate::motion::{GlobalMotion, LocalMotion};
use crate::visual::PROXY_FPS;

/// Gerak satu pasang frame proxy; `t_s` adalah waktu frame kedua.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionSample {
    pub t_s: f64,
    pub m: GlobalMotion,
    /// Rerata |selisih| piksel pasang ini, 0..1.
    pub diff: f32,
}

/// Kalimat gerak satu segmen; `None` bila tidak bisa diukur atau tidak ada.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MotionText {
    pub camera: Option<String>,
    pub objects: Option<String>,
}

/// Pasang dengan porsi blok valid di bawah ini tidak bisa diukur.
pub const MIN_VALID: f32 = 0.2;
/// Ambang geser/tilt, porsi lebar/tinggi frame per detik.
pub const PAN_MIN: f32 = 0.04;
pub const PAN_SLOW: f32 = 0.10;
pub const PAN_FAST: f32 = 0.25;
/// Ambang zoom, ln(skala) per detik.
pub const ZOOM_MIN: f32 = 0.02;
pub const ZOOM_SLOW: f32 = 0.05;
pub const ZOOM_FAST: f32 = 0.10;
/// Ambang putar, derajat per detik.
pub const ROLL_MIN: f32 = 3.0;
/// Median |laju − laju dihaluskan| (lebar/detik) mulai disebut goyang.
pub const SHAKE_MIN: f32 = 0.05;
/// Durasi pasang terukur minimal agar segmen yang sebagian besar polos tetap dideskripsikan.
pub const MIN_KNOWN_S: f64 = 2.0;
/// Run label yang lebih pendek dari ini digabung ke tetangganya.
pub const MIN_RUN_S: f64 = 1.0;
/// Objek disebut bila ada di porsi pasang valid sebanyak ini.
pub const OBJECT_MIN_SHARE: f32 = 0.3;
/// Kecepatan objek (lebar/detik) minimal agar arahnya disebut.
pub const OBJECT_DIR_MIN: f32 = 0.05;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Label {
    Static,
    /// Tanda geser (kamera ke kanan = +1) dan tilt (kamera ke atas = +1).
    Move(i8, i8),
    Zoom(i8),
    Roll(i8),
}

/// Laju per detik: geser kamera, tilt kamera, zoom, putar (derajat).
fn rates(m: &GlobalMotion, w: usize, h: usize) -> [f32; 4] {
    let fps = PROXY_FPS as f32;
    [
        -m.dx / w as f32 * fps,
        m.dy / h as f32 * fps,
        m.scale.max(1e-3).ln() * fps,
        m.rot.to_degrees() * fps,
    ]
}

/// Median 3 lalu rerata 5 (jendela menyusut di tepi).
fn smooth(x: &[f32]) -> Vec<f32> {
    let n = x.len();
    let med: Vec<f32> = (0..n)
        .map(|i| {
            if i == 0 || i + 1 == n {
                x[i]
            } else {
                let mut w = [x[i - 1], x[i], x[i + 1]];
                w.sort_by(|a, b| a.total_cmp(b));
                w[1]
            }
        })
        .collect();
    (0..n)
        .map(|i| {
            let (a, b) = (i.saturating_sub(2), (i + 3).min(n));
            med[a..b].iter().sum::<f32>() / (b - a) as f32
        })
        .collect()
}

fn sign(x: f32, min: f32) -> i8 {
    if x >= min {
        1
    } else if x <= -min {
        -1
    } else {
        0
    }
}

fn label(r: [f32; 4]) -> Label {
    let [pan, tilt, zoom, roll] = r;
    if zoom.abs() >= ZOOM_MIN {
        Label::Zoom(sign(zoom, ZOOM_MIN))
    } else if roll.abs() >= ROLL_MIN {
        Label::Roll(sign(roll, ROLL_MIN))
    } else {
        match (sign(pan, PAN_MIN), sign(tilt, PAN_MIN)) {
            (0, 0) => Label::Static,
            (p, t) => Label::Move(p, t),
        }
    }
}

fn speed(x: f32, slow: f32, fast: f32) -> &'static str {
    if x < slow {
        " pelan"
    } else if x >= fast {
        " cepat"
    } else {
        ""
    }
}

fn phrase(l: Label, mag: f32, screen: bool) -> String {
    let lr = |p: i8| if p > 0 { "kanan" } else { "kiri" };
    let ud = |t: i8| if t > 0 { "atas" } else { "bawah" };
    if screen {
        return match l {
            Label::Static | Label::Roll(_) => "layar diam".into(),
            // Kamera "tilt ke bawah" = konten naik = gulir ke bawah.
            Label::Move(_, t) if t != 0 => format!("layar digulir ke {}", ud(t)),
            Label::Move(p, _) => format!("layar digeser ke {}", lr(p)),
            Label::Zoom(z) if z > 0 => "tampilan diperbesar".into(),
            Label::Zoom(_) => "tampilan diperkecil".into(),
        };
    }
    match l {
        Label::Static => "statis".into(),
        Label::Move(p, 0) => format!("geser ke {}{}", lr(p), speed(mag, PAN_SLOW, PAN_FAST)),
        Label::Move(0, t) => format!("tilt ke {}{}", ud(t), speed(mag, PAN_SLOW, PAN_FAST)),
        Label::Move(p, t) => format!(
            "geser ke {} dan ke {}{}",
            lr(p),
            ud(t),
            speed(mag, PAN_SLOW, PAN_FAST)
        ),
        Label::Zoom(z) => format!(
            "zoom {}{}",
            if z > 0 { "in" } else { "out" },
            speed(mag, ZOOM_SLOW, ZOOM_FAST)
        ),
        Label::Roll(r) => format!(
            "gambar berputar {} jarum jam",
            if r > 0 { "searah" } else { "berlawanan arah" }
        ),
    }
}

/// Besaran yang menentukan kata kecepatan label.
fn magnitude(l: Label, r: [f32; 4]) -> f32 {
    match l {
        Label::Move(..) => r[0].abs().max(r[1].abs()),
        Label::Zoom(_) => r[2].abs(),
        Label::Roll(_) => r[3].abs(),
        Label::Static => 0.0,
    }
}

/// Run gerak kamera dengan median porsi blok bertekstur yang diam setinggi ini
/// dianggap diam. Kamera yang bergerak pada video asli: 0 sampai 0,01; kamera
/// diam berlatar polos yang kepalanya bergerak: per pasang 0 sampai 0,6.
pub const RUN_STILL_SHARE: f32 = 0.03;

/// Selisih piksel median minimal pasang yang tak terukur agar disebut gerak
/// cepat. Kamera genggam cepat asli: 0,12 sampai 0,23; pasang tak terukur
/// pada kamera diam muncul sendiri-sendiri.
pub const FAST_MIN_DIFF: f32 = 0.1;

/// Bila sekurangnya separuh pasang tidak bisa dicocokkan (gerak di luar
/// jangkauan cari atau buram), gambarnya berubah banyak, dan tidak ada blok
/// bertekstur yang diam: kamera bergerak cepat tanpa arah yang terukur.
fn fast_unmeasured(inside: &[&MotionSample], screen: bool) -> Option<String> {
    if screen || inside.is_empty() {
        return None;
    }
    let mut unk: Vec<&MotionSample> = inside
        .iter()
        .copied()
        .filter(|s| s.m.valid < MIN_VALID)
        .collect();
    if unk.len() * 2 < inside.len() {
        return None;
    }
    let med = |v: &mut Vec<f32>| {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };
    let mut diffs: Vec<f32> = unk.iter().map(|s| s.diff).collect();
    let mut still: Vec<f32> = unk.iter_mut().map(|s| s.m.still).collect();
    (med(&mut diffs) >= FAST_MIN_DIFF && med(&mut still) < RUN_STILL_SHARE)
        .then(|| "bergerak cepat (arah tidak terukur)".to_string())
}

/// Pasang frame sedekat ini ke pusat dissolve tidak dipakai: frame campuran
/// dua shot terbaca zoom atau geser palsu.
pub const TRANSITION_MARGIN_S: f64 = 1.0;

/// Buang pasang yang berada dalam [`TRANSITION_MARGIN_S`] dari pusat dissolve.
pub fn without_transitions(samples: Vec<MotionSample>, centers: &[f64]) -> Vec<MotionSample> {
    samples
        .into_iter()
        .filter(|s| {
            centers
                .iter()
                .all(|c| (s.t_s - c).abs() > TRANSITION_MARGIN_S)
        })
        .collect()
}

/// Kalimat gerak untuk pasang frame yang seluruhnya di dalam `[start_s, end_s]`.
/// `w`×`h` ukuran proxy; `screen` = profil rekaman layar (gulir, bukan kamera).
pub fn describe(
    samples: &[MotionSample],
    start_s: f64,
    end_s: f64,
    w: usize,
    h: usize,
    screen: bool,
) -> MotionText {
    let dt = 1.0 / PROXY_FPS;
    let inside: Vec<&MotionSample> = samples
        .iter()
        .filter(|s| s.t_s - dt >= start_s - 1e-6 && s.t_s <= end_s + 1e-6)
        .collect();
    if inside.is_empty() || w == 0 || h == 0 {
        return MotionText::default();
    }
    let known: Vec<&MotionSample> = inside
        .iter()
        .copied()
        .filter(|s| s.m.valid >= MIN_VALID)
        .collect();
    let objects = describe_objects(&known, w, h);
    // Cukup bila separuh pasang terukur, atau bila bagian terukur sendiri
    // cukup panjang (misalnya potongan ke layar polos yang tidak terdeteksi).
    // Kurang dari satu run minimal (1 s) terukur: tidak cukup untuk disebut gerak.
    let min_known = (MIN_KNOWN_S * PROXY_FPS).round() as usize;
    let min_run = (MIN_RUN_S * PROXY_FPS).round() as usize;
    if known.len() < min_run || (known.len() * 2 < inside.len() && known.len() < min_known) {
        return MotionText {
            camera: fast_unmeasured(&inside, screen),
            objects,
        };
    }

    let raw: Vec<[f32; 4]> = known.iter().map(|s| rates(&s.m, w, h)).collect();
    let mut sm = vec![[0f32; 4]; raw.len()];
    for k in 0..4 {
        let col: Vec<f32> = raw.iter().map(|r| r[k]).collect();
        for (i, v) in smooth(&col).into_iter().enumerate() {
            sm[i][k] = v;
        }
    }

    // Run label berurutan: (label, jumlah pasang, jumlah besaran).
    let mut labelled: Vec<(Label, usize, f32, Vec<f32>)> = Vec::new();
    for (r, k) in sm.iter().zip(&known) {
        let l = label(*r);
        let mag = magnitude(l, *r);
        match labelled.last_mut() {
            Some(last) if last.0 == l => {
                last.1 += 1;
                last.2 += mag;
                last.3.push(k.m.still);
            }
            _ => labelled.push((l, 1, mag, vec![k.m.still])),
        }
    }
    // Run gerak yang mediannya masih punya blok bertekstur diam: kamera diam,
    // yang bergerak objek (kepala, mobil) di depan latar polos.
    let mut runs: Vec<(Label, usize, f32)> = Vec::new();
    for (l, n, mag, mut st) in labelled {
        st.sort_by(|a, b| a.total_cmp(b));
        let l = if l != Label::Static && st[st.len() / 2] >= RUN_STILL_SHARE {
            Label::Static
        } else {
            l
        };
        let mag = if l == Label::Static { 0.0 } else { mag };
        match runs.last_mut() {
            Some(last) if last.0 == l => {
                last.1 += n;
                last.2 += mag;
            }
            _ => runs.push((l, n, mag)),
        }
    }
    // Gabung run pendek ke tetangga yang lebih panjang, terpendek dulu.
    let min_n = (MIN_RUN_S * PROXY_FPS).round() as usize;
    while runs.len() > 1 {
        let Some((i, _)) = runs
            .iter()
            .enumerate()
            .filter(|(_, r)| r.1 < min_n)
            .min_by_key(|(_, r)| r.1)
        else {
            break;
        };
        let j = match (i.checked_sub(1), (i + 1 < runs.len()).then_some(i + 1)) {
            (Some(a), Some(b)) => {
                if runs[a].1 >= runs[b].1 {
                    a
                } else {
                    b
                }
            }
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => break,
        };
        let n = runs[i].1;
        runs[j].1 += n;
        // Besaran run pendek tidak dipakai untuk label lain.
        let avg = runs[j].2 / (runs[j].1 - n) as f32;
        runs[j].2 += avg * n as f32;
        runs.remove(i);
        // Run bertetangga yang kini sama digabung.
        let mut k = 1;
        while k < runs.len() {
            if runs[k].0 == runs[k - 1].0 {
                let (_, n2, m2) = runs.remove(k);
                runs[k - 1].1 += n2;
                runs[k - 1].2 += m2;
            } else {
                k += 1;
            }
        }
    }
    let mut camera = runs
        .iter()
        .map(|(l, n, m)| phrase(*l, m / *n as f32, screen))
        .collect::<Vec<_>>()
        .join(", lalu ");

    if !screen {
        // Median, supaya satu pasang yang meleset tidak terbaca goyang.
        let mut dev: Vec<f32> = raw
            .iter()
            .zip(&sm)
            .map(|(r, s)| (r[0] - s[0]).hypot(r[1] - s[1]))
            .collect();
        dev.sort_by(|a, b| a.total_cmp(b));
        let jitter = dev[dev.len() / 2];
        if jitter >= SHAKE_MIN {
            camera.push_str(", goyang (kamera genggam)");
        }
    }
    MotionText {
        camera: Some(camera),
        objects,
    }
}

/// Pasang berobjek yang berjarak paling lama sekian detik satu kejadian.
pub const OBJECT_EVENT_GAP_S: f64 = 1.0;
/// Kejadian objek yang lebih singkat dari ini tidak disebut.
pub const OBJECT_EVENT_MIN_S: f64 = 1.0;
/// Paling banyak sekian kejadian objek per segmen (yang terpanjang).
pub const OBJECT_EVENT_MAX: usize = 4;
/// Arah miring (`kiri atas`) bila komponen yang lebih kecil sekurangnya
/// porsi ini dari yang lebih besar.
pub const OBJECT_DIAGONAL: f32 = 0.5;

/// Posisi dan arah sekelompok pasang berobjek: `di kanan frame, ke arah kiri atas`.
fn object_phrase(with: &[LocalMotion], w: usize, h: usize) -> String {
    let mut cxs: Vec<f32> = with.iter().map(|l| l.cx).collect();
    cxs.sort_by(|a, b| a.total_cmp(b));
    let cx = cxs[cxs.len() / 2];
    let pos = if cx < 1.0 / 3.0 {
        "kiri"
    } else if cx > 2.0 / 3.0 {
        "kanan"
    } else {
        "tengah"
    };
    let n = with.len() as f32;
    let fps = PROXY_FPS as f32;
    let vx = with.iter().map(|l| l.vx).sum::<f32>() / n / w as f32 * fps;
    let vy = with.iter().map(|l| l.vy).sum::<f32>() / n / h as f32 * fps;
    let mut s = format!("di {pos} frame");
    if vx.hypot(vy) >= OBJECT_DIR_MIN {
        let hor = if vx > 0.0 { "kanan" } else { "kiri" };
        let ver = if vy > 0.0 { "bawah" } else { "atas" };
        let (big, small) = (vx.abs().max(vy.abs()), vx.abs().min(vy.abs()));
        let dir = if small >= OBJECT_DIAGONAL * big {
            format!("{hor} {ver}")
        } else if vx.abs() >= vy.abs() {
            hor.to_string()
        } else {
            ver.to_string()
        };
        s.push_str(&format!(", ke arah {dir}"));
    }
    s
}

/// Kalimat gerak objek: satu kalimat tanpa waktu bila objek ada hampir
/// sepanjang segmen, selain itu tiap kejadian objek dengan rentang waktunya.
fn describe_objects(known: &[&MotionSample], w: usize, h: usize) -> Option<String> {
    if known.is_empty() {
        return None;
    }
    // Kejadian: deret pasang berobjek yang berjarak paling lama OBJECT_EVENT_GAP_S.
    let mut events: Vec<Vec<(f64, LocalMotion)>> = Vec::new();
    for smp in known {
        let Some(l) = smp.m.local else { continue };
        match events.last_mut() {
            Some(e) if smp.t_s - e.last().unwrap().0 <= OBJECT_EVENT_GAP_S + 1e-9 => {
                e.push((smp.t_s, l))
            }
            _ => events.push(vec![(smp.t_s, l)]),
        }
    }
    let span = |e: &Vec<(f64, LocalMotion)>| e.last().unwrap().0 - e[0].0;
    events.retain(|e| span(e) >= OBJECT_EVENT_MIN_S - 1e-9);
    if events.is_empty() {
        return None;
    }
    let with_count: usize = events.iter().map(Vec::len).sum();
    if events.len() == 1 && with_count as f32 >= OBJECT_MIN_SHARE * known.len() as f32 {
        let locals: Vec<LocalMotion> = events[0].iter().map(|x| x.1).collect();
        return Some(format!(
            "ada objek bergerak {}",
            object_phrase(&locals, w, h)
        ));
    }
    if events.len() > OBJECT_EVENT_MAX {
        events.sort_by(|a, b| span(b).total_cmp(&span(a)));
        events.truncate(OBJECT_EVENT_MAX);
        events.sort_by(|a, b| a[0].0.total_cmp(&b[0].0));
    }
    let parts: Vec<String> = events
        .iter()
        .map(|e| {
            let locals: Vec<LocalMotion> = e.iter().map(|x| x.1).collect();
            format!(
                "{:.1}–{:.1} s {}",
                e[0].0,
                e.last().unwrap().0,
                object_phrase(&locals, w, h)
            )
        })
        .collect();
    Some(format!("ada objek bergerak: {}", parts.join("; ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn move_run_with_some_unchanged_blocks_is_static() {
        // Kamera diam berlatar polos (dua wajah asli): kepala yang bergerak
        // terbaca zoom out pelan, tetapi sebagian blok bertekstur tetap diam.
        let s = seq(0.0, 16, |_| GlobalMotion {
            still: 0.05,
            ..m(0.0, 0.0, 0.995)
        });
        assert_eq!(cam(&s, 0.0, 4.0).as_deref(), Some("statis"));
        // Kamera yang benar-benar zoom: tidak ada blok yang diam.
        let s = seq(0.0, 16, |_| m(0.0, 0.0, 0.995));
        assert_eq!(cam(&s, 0.0, 4.0).as_deref(), Some("zoom out pelan"));
    }

    #[test]
    fn fast_unmeasurable_change_is_fast_camera_motion() {
        // Kamera genggam cepat (video-uji-1 asli): pasang tidak bisa dicocokkan,
        // tetapi gambar berubah banyak dan tidak ada blok yang diam.
        let fast = |diff: f32, still: f32| -> Vec<MotionSample> {
            seq(0.0, 8, |_| GlobalMotion {
                valid: 0.0,
                still,
                ..m(0.0, 0.0, 1.0)
            })
            .into_iter()
            .map(|mut x| {
                x.diff = diff;
                x
            })
            .collect()
        };
        assert_eq!(
            cam(&fast(0.2, 0.0), 0.0, 2.0).as_deref(),
            Some("bergerak cepat (arah tidak terukur)")
        );
        // Perubahan kecil (frame polos) atau ada blok diam: tetap tidak disebut.
        assert_eq!(cam(&fast(0.02, 0.0), 0.0, 2.0), None);
        assert_eq!(cam(&fast(0.2, 0.2), 0.0, 2.0), None);
        // Rekaman layar tidak punya kamera.
        assert_eq!(describe(&fast(0.2, 0.0), 0.0, 2.0, W, H, true).camera, None);
    }

    #[test]
    fn pairs_inside_a_dissolve_are_dropped() {
        // Campuran dua shot terbaca zoom palsu (Big Buck Bunny asli).
        let s: Vec<MotionSample> = (0..41)
            .map(|i| MotionSample {
                t_s: i as f64 * 0.25,
                m: GlobalMotion::default(),
                diff: 0.0,
            })
            .collect();
        let kept: Vec<f64> = without_transitions(s, &[5.0])
            .iter()
            .map(|x| x.t_s)
            .collect();
        assert!(
            kept.iter().all(|t| (t - 5.0).abs() > TRANSITION_MARGIN_S),
            "{kept:?}"
        );
        assert_eq!(kept.len(), 41 - 9);
    }
    use crate::motion::LocalMotion;

    const W: usize = 160;
    const H: usize = 90;

    fn m(dx: f32, dy: f32, scale: f32) -> GlobalMotion {
        GlobalMotion {
            dx,
            dy,
            scale,
            rot: 0.0,
            valid: 0.8,
            still: 0.0,
            local: None,
        }
    }

    /// `n` pasang frame mulai `start` (frame kedua di start + 0,25·(i+1)).
    fn seq(start: f64, n: usize, f: impl Fn(usize) -> GlobalMotion) -> Vec<MotionSample> {
        (0..n)
            .map(|i| MotionSample {
                t_s: start + 0.25 * (i + 1) as f64,
                m: f(i),
                diff: 0.0,
            })
            .collect()
    }

    fn cam(s: &[MotionSample], start: f64, end: f64) -> Option<String> {
        describe(s, start, end, W, H, false).camera
    }

    #[test]
    fn static_shot() {
        let s = seq(0.0, 16, |_| m(0.0, 0.0, 1.0));
        assert_eq!(cam(&s, 0.0, 4.0).as_deref(), Some("statis"));
    }

    #[test]
    fn slow_pan_right() {
        // Konten ke kiri 1,6 px per pasang = 0,04 lebar/detik... di atas ambang:
        // 2 px/pasang = 8 px/s = 0,05 lebar/s (pelan).
        let s = seq(0.0, 16, |_| m(-2.0, 0.0, 1.0));
        assert_eq!(cam(&s, 0.0, 4.0).as_deref(), Some("geser ke kanan pelan"));
    }

    #[test]
    fn fast_pan_left() {
        // 12 px/pasang = 48 px/s = 0,3 lebar/s (cepat).
        let s = seq(0.0, 16, |_| m(12.0, 0.0, 1.0));
        assert_eq!(cam(&s, 0.0, 4.0).as_deref(), Some("geser ke kiri cepat"));
    }

    #[test]
    fn medium_pan_has_no_speed_word() {
        // 6 px/pasang = 0,15 lebar/s.
        let s = seq(0.0, 16, |_| m(6.0, 0.0, 1.0));
        assert_eq!(cam(&s, 0.0, 4.0).as_deref(), Some("geser ke kiri"));
    }

    #[test]
    fn tilt_up() {
        // Konten turun 3 px/pasang = 12 px/s = 0,133 tinggi/s.
        let s = seq(0.0, 16, |_| m(0.0, 3.0, 1.0));
        assert_eq!(cam(&s, 0.0, 4.0).as_deref(), Some("tilt ke atas"));
    }

    #[test]
    fn diagonal_move() {
        let s = seq(0.0, 16, |_| m(-6.0, 3.0, 1.0));
        assert_eq!(
            cam(&s, 0.0, 4.0).as_deref(),
            Some("geser ke kanan dan ke atas")
        );
    }

    #[test]
    fn zoom_in_after_static() {
        // 2 s statis, lalu 2 s zoom in 1% per pasang (0,04/s, pelan).
        let s = seq(0.0, 16, |i| {
            if i < 8 {
                m(0.0, 0.0, 1.0)
            } else {
                m(0.0, 0.0, 1.01)
            }
        });
        assert_eq!(
            cam(&s, 0.0, 4.0).as_deref(),
            Some("statis, lalu zoom in pelan")
        );
    }

    #[test]
    fn zoom_out_fast() {
        let s = seq(0.0, 16, |_| m(0.0, 0.0, 0.96));
        assert_eq!(cam(&s, 0.0, 4.0).as_deref(), Some("zoom out cepat"));
    }

    #[test]
    fn rotation_clockwise() {
        let s = seq(0.0, 16, |_| GlobalMotion {
            rot: 2f32.to_radians(),
            ..m(0.0, 0.0, 1.0)
        });
        assert_eq!(
            cam(&s, 0.0, 4.0).as_deref(),
            Some("gambar berputar searah jarum jam")
        );
    }

    #[test]
    fn short_blip_is_ignored() {
        // Satu pasang geser di tengah shot statis bukan gerak kamera.
        let s = seq(0.0, 16, |i| {
            if i == 7 {
                m(-10.0, 0.0, 1.0)
            } else {
                m(0.0, 0.0, 1.0)
            }
        });
        assert_eq!(cam(&s, 0.0, 4.0).as_deref(), Some("statis"));
    }

    #[test]
    fn screen_scroll_down() {
        // Konten naik = layar digulir ke bawah.
        let s = seq(0.0, 16, |_| m(0.0, -4.0, 1.0));
        let t = describe(&s, 0.0, 4.0, W, H, true);
        assert_eq!(t.camera.as_deref(), Some("layar digulir ke bawah"));
        let still = seq(0.0, 16, |_| m(0.0, 0.0, 1.0));
        let t = describe(&still, 0.0, 4.0, W, H, true);
        assert_eq!(t.camera.as_deref(), Some("layar diam"));
    }

    #[test]
    fn untextured_segment_has_no_camera() {
        let s = seq(0.0, 16, |i| GlobalMotion {
            valid: if i < 5 { 0.8 } else { 0.05 },
            ..m(0.0, 0.0, 1.0)
        });
        assert_eq!(cam(&s, 0.0, 4.0), None);
    }

    #[test]
    fn measured_part_of_a_mostly_flat_segment_is_still_described() {
        // 3 s geser bertekstur, lalu 5 s layar polos (seperti potongan yang tak terdeteksi).
        let s = seq(0.0, 32, |i| {
            if i < 12 {
                m(-6.0, 0.0, 1.0)
            } else {
                GlobalMotion {
                    valid: 0.0,
                    ..m(0.0, 0.0, 1.0)
                }
            }
        });
        assert_eq!(cam(&s, 0.0, 8.0).as_deref(), Some("geser ke kanan"));
    }

    #[test]
    fn very_short_segment_has_no_camera() {
        // 0,75 s: hanya 2 pasang terukur, terlalu sedikit untuk disebut gerak.
        let s = seq(0.0, 3, |_| m(-12.0, 0.0, 1.0));
        assert_eq!(cam(&s, 0.0, 0.75), None);
        // 1 s (4 pasang) sudah cukup.
        let s = seq(0.0, 4, |_| m(-12.0, 0.0, 1.0));
        assert_eq!(cam(&s, 0.0, 1.0).as_deref(), Some("geser ke kanan cepat"));
    }

    #[test]
    fn cut_pair_is_ignored() {
        // Shot mulai 2,1 s; pasang yang frame pertamanya sebelum 2,1 s melintasi potongan.
        let mut s = seq(0.0, 24, |_| m(0.0, 0.0, 1.0));
        for x in &mut s {
            if (x.t_s - 2.25).abs() < 1e-9 || (x.t_s - 2.5).abs() < 1e-9 {
                x.m = m(-30.0, 10.0, 1.2);
            }
        }
        // Pasang 2,25 (frame 2,0 → 2,25) melintasi potongan; pasang 2,5 tidak,
        // tetapi satu pasang saja tetap tidak cukup untuk disebut gerak.
        assert_eq!(cam(&s, 2.1, 6.0).as_deref(), Some("statis"));
    }

    #[test]
    fn no_samples_means_nothing() {
        assert_eq!(describe(&[], 0.0, 4.0, W, H, false), MotionText::default());
    }

    #[test]
    fn shaky_handheld() {
        // Rata-rata diam, tetapi bolak-balik 3 px tiap pasang.
        let s = seq(0.0, 16, |i| {
            let d = if i % 2 == 0 { 3.0 } else { -3.0 };
            m(d, d * 0.5, 1.0)
        });
        assert_eq!(
            cam(&s, 0.0, 4.0).as_deref(),
            Some("statis, goyang (kamera genggam)")
        );
    }

    #[test]
    fn object_on_the_right() {
        let s = seq(0.0, 16, |i| GlobalMotion {
            local: (i % 3 != 0).then_some(LocalMotion {
                cx: 0.8,
                cy: 0.5,
                vx: 4.0,
                vy: 0.0,
                area: 0.1,
            }),
            ..m(0.0, 0.0, 1.0)
        });
        let t = describe(&s, 0.0, 4.0, W, H, false);
        assert_eq!(t.camera.as_deref(), Some("statis"));
        assert_eq!(
            t.objects.as_deref(),
            Some("ada objek bergerak di kanan frame, ke arah kanan")
        );
    }

    /// Objek di `cx` dengan kecepatan `(vx, vy)` px per pasang pada pasang `i` di `range`.
    fn objects_at(
        n: usize,
        events: &[(std::ops::RangeInclusive<usize>, f32, f32, f32)],
    ) -> Vec<MotionSample> {
        seq(0.0, n, |i| GlobalMotion {
            local: events
                .iter()
                .find(|e| e.0.contains(&i))
                .map(|e| LocalMotion {
                    cx: e.1,
                    cy: 0.5,
                    vx: e.2,
                    vy: e.3,
                    area: 0.1,
                }),
            ..m(0.0, 0.0, 1.0)
        })
    }

    #[test]
    fn separate_object_events_are_listed_with_times() {
        // Kamera parkir asli: orang lewat di kanan, lalu mobil putih masuk
        // dari bawah dan keluar ke kiri atas.
        let s = objects_at(80, &[(3..=23, 0.8, 4.0, 0.0), (55..=75, 0.2, -3.0, -2.0)]);
        assert_eq!(
            describe(&s, 0.0, 20.0, W, H, false).objects.as_deref(),
            Some(
                "ada objek bergerak: 1.0–6.0 s di kanan frame, ke arah kanan; \
                 14.0–19.0 s di kiri frame, ke arah kiri atas"
            )
        );
    }

    #[test]
    fn one_brief_object_event_gets_its_time() {
        // Dulu tidak disebut karena kurang dari 30% pasang.
        let s = objects_at(80, &[(3..=23, 0.8, 4.0, 0.0)]);
        assert_eq!(
            describe(&s, 0.0, 20.0, W, H, false).objects.as_deref(),
            Some("ada objek bergerak: 1.0–6.0 s di kanan frame, ke arah kanan")
        );
    }

    #[test]
    fn rare_object_is_not_reported() {
        let s = seq(0.0, 16, |i| GlobalMotion {
            local: (i == 3).then_some(LocalMotion {
                cx: 0.5,
                cy: 0.5,
                vx: 4.0,
                vy: 0.0,
                area: 0.1,
            }),
            ..m(0.0, 0.0, 1.0)
        });
        assert_eq!(describe(&s, 0.0, 4.0, W, H, false).objects, None);
    }
}
