//! M7 gerak global: block matching piramida pada frame proxy abu-abu, lalu
//! model similaritas (geser, skala, putar) yang dicocokkan dengan kuadrat
//! terkecil berulang. Blok yang tidak ikut model adalah objek bergerak.
//!
//! Pengganti optical flow Farneback (OpenCV) yang disebut dokumen arsitektur
//! sebagai alternatif tanpa OpenCV.

/// Gerak sisa (objek) terbesar dalam satu pasang frame.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub struct LocalMotion {
    /// Pusat objek, 0..1 dari lebar.
    pub cx: f32,
    /// Pusat objek, 0..1 dari tinggi.
    pub cy: f32,
    /// Kecepatan sisa, piksel proxy per pasang frame.
    pub vx: f32,
    pub vy: f32,
    /// Porsi blok bertekstur yang termasuk objek, 0..1.
    pub area: f32,
}

/// Gerak konten dari frame sebelumnya ke frame sekarang.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GlobalMotion {
    /// Geser konten, piksel proxy per pasang frame (positif = ke kanan / ke bawah).
    pub dx: f32,
    pub dy: f32,
    /// Skala konten di sekitar pusat frame (> 1 = membesar, zoom in).
    pub scale: f32,
    /// Putaran konten, radian (positif = searah jarum jam di layar).
    pub rot: f32,
    /// Porsi blok bertekstur yang tercocokkan dan ikut model, 0..1
    /// (0 = tidak bisa diukur, misalnya frame rata).
    pub valid: f32,
    /// Porsi blok bertekstur (bersudut) yang tidak berubah di tempatnya, 0..1.
    pub still: f32,
    pub local: Option<LocalMotion>,
}

impl Default for GlobalMotion {
    fn default() -> Self {
        Self {
            dx: 0.0,
            dy: 0.0,
            scale: 1.0,
            rot: 0.0,
            valid: 0.0,
            still: 0.0,
            local: None,
        }
    }
}

/// Sisi blok dan langkah antar blok (piksel proxy).
const BLOCK: usize = 12;
const STEP: usize = 8;
/// Simpangan baku minimal agar blok dianggap bertekstur.
const MIN_STD: f32 = 6.0;
/// Nilai eigen terkecil tensor struktur per piksel (Shi-Tomasi) minimal:
/// blok dengan tepi satu arah saja (tepi bar, gradasi) tidak bisa memberi
/// gerak dua arah (masalah aperture) dan dilewati.
const MIN_CORNER: f32 = 4.0;
/// Jangkauan cari per blok di sekitar geser global (piksel).
const BLOCK_SEARCH: i32 = 5;
/// Jangkauan cari geser global di tingkat paling kasar (÷4).
const COARSE_SEARCH: i32 = 5;
/// Sisa (piksel) yang masih dianggap ikut model.
const INLIER_PX: f32 = 1.0;
/// Sisa (piksel) yang dianggap objek bergerak.
const LOCAL_PX: f32 = 1.5;
/// Blok bertekstur yang rerata |selisih| per pikselnya di posisi yang sama
/// tidak lebih dari ini dianggap tidak berubah.
pub const STILL_DIFF: f32 = 1.5;
/// Bila sekurangnya porsi blok bertekstur ini tidak berubah, kamera diam dan
/// yang bergerak adalah objek. Pada video asli, kamera yang bergerak memberi
/// porsi 0 sampai 0,01; kamera diam dengan orang atau mobil besar yang
/// bergerak 0,1 sampai 0,7 (latar polos memberi sedikit blok bertekstur).
/// Dikalibrasi dengan set video asli `eval/`. Batasan: logo atau teks diam
/// yang menutupi 10% blok bertekstur membuat geser kamera terbaca diam.
pub const STATIC_SHARE: f32 = 0.10;

/// Perkirakan gerak global dari `prev` ke `cur` (abu-abu, `w`×`h`).
pub fn estimate(prev: &[u8], cur: &[u8], w: usize, h: usize) -> GlobalMotion {
    if w < BLOCK + 4 || h < BLOCK + 4 || prev.len() < w * h || cur.len() < w * h {
        return GlobalMotion::default();
    }
    let a0: Vec<f32> = prev[..w * h].iter().map(|&p| f32::from(p)).collect();
    let b0: Vec<f32> = cur[..w * h].iter().map(|&p| f32::from(p)).collect();

    // Blok bertekstur.
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut y = 2;
    while y + BLOCK + 2 <= h {
        let mut x = 2;
        while x + BLOCK + 2 <= w {
            if block_std(&a0, w, x, y) >= MIN_STD && corner_strength(&a0, w, x, y) >= MIN_CORNER {
                blocks.push((x, y));
            }
            x += STEP;
        }
        y += STEP;
    }
    if blocks.len() < 4 {
        return GlobalMotion::default();
    }

    // Kamera diam bila cukup banyak blok bertekstur persis di tempatnya.
    let still = blocks
        .iter()
        .filter(|&&(x, y)| {
            block_sad(&a0, &b0, w, x, y, x as i32, y as i32) / (BLOCK * BLOCK) as f32 <= STILL_DIFF
        })
        .count() as f32
        / blocks.len() as f32;
    let camera_still = still >= STATIC_SHARE;
    let (gx, gy) = if camera_still {
        (0, 0)
    } else {
        global_translation(&a0, &b0, w, h)
    };

    // Vektor per blok: (pusat x, pusat y terpusat, u, v).
    let (cx, cy) = ((w as f32 - 1.0) / 2.0, (h as f32 - 1.0) / 2.0);
    let mut vecs: Vec<[f32; 4]> = Vec::with_capacity(blocks.len());
    for &(x, y) in &blocks {
        if let Some((u, v)) = match_block(&a0, &b0, w, h, x, y, gx, gy) {
            let half = (BLOCK as f32 - 1.0) / 2.0;
            vecs.push([x as f32 + half - cx, y as f32 + half - cy, u, v]);
        }
    }
    if vecs.len() < 4 {
        return GlobalMotion::default();
    }

    // Awal yang tahan pencilan: median geser, lalu similaritas dengan ambang mengecil.
    let mut us: Vec<f32> = vecs.iter().map(|v| v[2]).collect();
    let mut vs: Vec<f32> = vecs.iter().map(|v| v[3]).collect();
    let mut model = [1.0, 0.0, median(&mut us), median(&mut vs)];
    let mut inliers: Vec<bool> = vec![true; vecs.len()];
    if camera_still {
        model = [1.0, 0.0, 0.0, 0.0];
    }
    let rounds: &[f32] = if camera_still {
        &[]
    } else {
        &[3.0, 2.0, 1.5, INLIER_PX, INLIER_PX]
    };
    for &thr in rounds {
        for (i, v) in vecs.iter().enumerate() {
            inliers[i] = residual(&model, v) <= thr;
        }
        if inliers.iter().filter(|b| **b).count() < 3 {
            break;
        }
        if let Some(m) = fit_similarity(&vecs, &inliers) {
            model = m;
        }
    }
    for (i, v) in vecs.iter().enumerate() {
        inliers[i] = residual(&model, v) <= INLIER_PX;
    }
    let n_in = inliers.iter().filter(|b| **b).count();

    let [a, b, tx, ty] = model;
    let local = local_motion(&vecs, &model, blocks.len(), w, h, cx, cy);
    GlobalMotion {
        dx: tx,
        dy: ty,
        scale: (a * a + b * b).sqrt(),
        rot: b.atan2(a),
        valid: if camera_still {
            (n_in as f32 / vecs.len() as f32).max(still)
        } else {
            n_in as f32 / vecs.len() as f32
        },
        still,
        local,
    }
}

fn block_std(img: &[f32], w: usize, x: usize, y: usize) -> f32 {
    let (mut s, mut s2) = (0.0f32, 0.0f32);
    for yy in y..y + BLOCK {
        for xx in x..x + BLOCK {
            let p = img[yy * w + xx];
            s += p;
            s2 += p * p;
        }
    }
    let n = (BLOCK * BLOCK) as f32;
    let mean = s / n;
    (s2 / n - mean * mean).max(0.0).sqrt()
}

/// Nilai eigen terkecil tensor struktur blok, dibagi jumlah piksel.
fn corner_strength(img: &[f32], w: usize, x: usize, y: usize) -> f32 {
    let (mut sxx, mut syy, mut sxy) = (0.0f32, 0.0f32, 0.0f32);
    for yy in y..y + BLOCK {
        for xx in x..x + BLOCK {
            let p = img[yy * w + xx];
            let gx = img[yy * w + xx + 1] - p;
            let gy = img[(yy + 1) * w + xx] - p;
            sxx += gx * gx;
            syy += gy * gy;
            sxy += gx * gy;
        }
    }
    let n = (BLOCK * BLOCK) as f32;
    let (a, b, c) = (sxx / n, syy / n, sxy / n);
    let half = (a + b) / 2.0;
    half - (((a - b) / 2.0).powi(2) + c * c).sqrt()
}

fn median(v: &mut [f32]) -> f32 {
    v.sort_by(|a, b| a.total_cmp(b));
    if v.is_empty() { 0.0 } else { v[v.len() / 2] }
}

fn residual(m: &[f32; 4], v: &[f32; 4]) -> f32 {
    let [a, b, tx, ty] = *m;
    let [x, y, u, v] = *v;
    let px = a * x - b * y + tx - x;
    let py = b * x + a * y + ty - y;
    ((px - u).powi(2) + (py - v).powi(2)).sqrt()
}

/// Kuadrat terkecil untuk x+u = a·x − b·y + tx, y+v = b·x + a·y + ty.
fn fit_similarity(vecs: &[[f32; 4]], use_: &[bool]) -> Option<[f32; 4]> {
    let mut ata = [[0f64; 4]; 4];
    let mut atb = [0f64; 4];
    for (v, &ok) in vecs.iter().zip(use_) {
        if !ok {
            continue;
        }
        let (x, y) = (f64::from(v[0]), f64::from(v[1]));
        let (xp, yp) = (x + f64::from(v[2]), y + f64::from(v[3]));
        for (row, rhs) in [([x, -y, 1.0, 0.0], xp), ([y, x, 0.0, 1.0], yp)] {
            for i in 0..4 {
                atb[i] += row[i] * rhs;
                for j in 0..4 {
                    ata[i][j] += row[i] * row[j];
                }
            }
        }
    }
    let s = solve4(ata, atb)?;
    Some([s[0] as f32, s[1] as f32, s[2] as f32, s[3] as f32])
}

/// Eliminasi Gauss dengan pivot parsial.
#[allow(clippy::needless_range_loop)]
fn solve4(mut m: [[f64; 4]; 4], mut r: [f64; 4]) -> Option<[f64; 4]> {
    for c in 0..4 {
        let p = (c..4).max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs()))?;
        if m[p][c].abs() < 1e-9 {
            return None;
        }
        m.swap(c, p);
        r.swap(c, p);
        for i in c + 1..4 {
            let f = m[i][c] / m[c][c];
            for j in c..4 {
                m[i][j] -= f * m[c][j];
            }
            r[i] -= f * r[c];
        }
    }
    let mut x = [0f64; 4];
    for i in (0..4).rev() {
        let mut s = r[i];
        for j in i + 1..4 {
            s -= m[i][j] * x[j];
        }
        x[i] = s / m[i][i];
    }
    Some(x)
}

fn downsample(img: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let (nw, nh) = (w / 2, h / 2);
    let mut out = vec![0.0; nw * nh];
    for y in 0..nh {
        for x in 0..nw {
            let i = 2 * y * w + 2 * x;
            out[y * nw + x] = (img[i] + img[i + 1] + img[i + w] + img[i + w + 1]) / 4.0;
        }
    }
    (out, nw, nh)
}

/// Rerata |a(x,y) − b(x+dx, y+dy)| di daerah yang tumpang tindih.
fn mean_sad(a: &[f32], b: &[f32], w: usize, h: usize, dx: i32, dy: i32) -> f32 {
    let (x0, x1) = (0.max(-dx), (w as i32).min(w as i32 - dx));
    let (y0, y1) = (0.max(-dy), (h as i32).min(h as i32 - dy));
    if x1 - x0 < 4 || y1 - y0 < 4 {
        return f32::INFINITY;
    }
    let mut s = 0.0;
    for y in y0..y1 {
        for x in x0..x1 {
            let pa = a[y as usize * w + x as usize];
            let pb = b[(y + dy) as usize * w + (x + dx) as usize];
            s += (pa - pb).abs();
        }
    }
    s / ((x1 - x0) * (y1 - y0)) as f32
}

/// Geser global bilangan bulat dari kasar ke halus (÷4, ÷2, penuh).
fn global_translation(a0: &[f32], b0: &[f32], w: usize, h: usize) -> (i32, i32) {
    let (a1, w1, h1) = downsample(a0, w, h);
    let (b1, _, _) = downsample(b0, w, h);
    let (a2, w2, h2) = downsample(&a1, w1, h1);
    let (b2, _, _) = downsample(&b1, w1, h1);
    let search = |a: &[f32], b: &[f32], w: usize, h: usize, (px, py): (i32, i32), r: i32| {
        let mut best = (px, py, f32::INFINITY);
        for dy in py - r..=py + r {
            for dx in px - r..=px + r {
                let c = mean_sad(a, b, w, h, dx, dy);
                if c < best.2 {
                    best = (dx, dy, c);
                }
            }
        }
        (best.0, best.1)
    };
    let g2 = search(&a2, &b2, w2, h2, (0, 0), COARSE_SEARCH);
    let g1 = search(&a1, &b1, w1, h1, (g2.0 * 2, g2.1 * 2), 2);
    search(a0, b0, w, h, (g1.0 * 2, g1.1 * 2), 2)
}

fn block_sad(a: &[f32], b: &[f32], w: usize, x: usize, y: usize, bx: i32, by: i32) -> f32 {
    let mut s = 0.0;
    for yy in 0..BLOCK {
        let ra = (y + yy) * w + x;
        let rb = (by as usize + yy) * w + bx as usize;
        for xx in 0..BLOCK {
            s += (a[ra + xx] - b[rb + xx]).abs();
        }
    }
    s
}

/// Cari blok `prev(x,y)` di `cur` sekitar geser global; hasil sub-piksel.
#[allow(clippy::too_many_arguments)]
fn match_block(
    a: &[f32],
    b: &[f32],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    gx: i32,
    gy: i32,
) -> Option<(f32, f32)> {
    let inside = |bx: i32, by: i32| {
        bx >= 0 && by >= 0 && bx as usize + BLOCK <= w && by as usize + BLOCK <= h
    };
    // Blok yang menurut geser global keluar dari frame tidak bisa dicocokkan:
    // isinya sudah tidak tampak, jadi cocokan terbaiknya pasti keliru.
    if !inside(x as i32 + gx, y as i32 + gy) {
        return None;
    }
    let r = BLOCK_SEARCH;
    let mut costs = vec![f32::INFINITY; ((2 * r + 1) * (2 * r + 1)) as usize];
    let idx = |dx: i32, dy: i32| ((dy + r) * (2 * r + 1) + (dx + r)) as usize;
    let mut best: Option<(i32, i32, f32)> = None;
    for dy in -r..=r {
        for dx in -r..=r {
            let (bx, by) = (x as i32 + gx + dx, y as i32 + gy + dy);
            if !inside(bx, by) {
                continue;
            }
            let c = block_sad(a, b, w, x, y, bx, by);
            costs[idx(dx, dy)] = c;
            if best.is_none_or(|bst| c < bst.2) {
                best = Some((dx, dy, c));
            }
        }
    }
    let (dx, dy, c0) = best?;
    let sub = |cm: f32, cp: f32| {
        if !cm.is_finite() || !cp.is_finite() {
            return 0.0;
        }
        let d = cm - 2.0 * c0 + cp;
        if d <= 1e-6 {
            0.0
        } else {
            ((cm - cp) / (2.0 * d)).clamp(-0.5, 0.5)
        }
    };
    let get = |dx: i32, dy: i32| {
        if dx.abs() > r || dy.abs() > r {
            f32::INFINITY
        } else {
            costs[idx(dx, dy)]
        }
    };
    let sx = sub(get(dx - 1, dy), get(dx + 1, dy));
    let sy = sub(get(dx, dy - 1), get(dx, dy + 1));
    Some(((gx + dx) as f32 + sx, (gy + dy) as f32 + sy))
}

/// Kelompok blok bersisa besar terbanyak di sekitar mediannya.
fn local_motion(
    vecs: &[[f32; 4]],
    model: &[f32; 4],
    textured: usize,
    w: usize,
    h: usize,
    cx: f32,
    cy: f32,
) -> Option<LocalMotion> {
    let [a, b, tx, ty] = *model;
    let out: Vec<[f32; 4]> = vecs
        .iter()
        .filter(|v| residual(model, v) > LOCAL_PX)
        .map(|v| {
            let [x, y, u, vv] = *v;
            let px = a * x - b * y + tx - x;
            let py = b * x + a * y + ty - y;
            [x, y, u - px, vv - py]
        })
        .collect();
    if out.len() < 3 || (out.len() as f32) < 0.05 * textured as f32 {
        return None;
    }
    let mut xs: Vec<f32> = out.iter().map(|v| v[0]).collect();
    let mut ys: Vec<f32> = out.iter().map(|v| v[1]).collect();
    let (mx, my) = (median(&mut xs), median(&mut ys));
    let near: Vec<&[f32; 4]> = out
        .iter()
        .filter(|v| (v[0] - mx).abs() <= 0.25 * w as f32 && (v[1] - my).abs() <= 0.35 * h as f32)
        .collect();
    if near.len() < 3 {
        return None;
    }
    let n = near.len() as f32;
    let mean = |k: usize| near.iter().map(|v| v[k]).sum::<f32>() / n;
    Some(LocalMotion {
        cx: (mean(0) + cx) / w as f32,
        cy: (mean(1) + cy) / h as f32,
        vx: mean(2),
        vy: mean(3),
        area: n / textured as f32,
    })
}

#[cfg(test)]
pub(crate) mod testutil {
    /// Tekstur halus deterministik (beberapa sinus dan derau terfilter).
    pub fn texture(w: usize, h: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2654435761).max(1);
        let mut rnd = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state % 1000) as f32 / 1000.0
        };
        let raw: Vec<f32> = (0..w * h).map(|_| rnd()).collect();
        // Blur kotak 3x3 dua kali agar bisa diinterpolasi.
        let blur = |src: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0; w * h];
            for y in 0..h {
                for x in 0..w {
                    let mut s = 0.0;
                    let mut n = 0.0;
                    for dy in -1i32..=1 {
                        for dx in -1i32..=1 {
                            let (xx, yy) = (x as i32 + dx, y as i32 + dy);
                            if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h {
                                s += src[yy as usize * w + xx as usize];
                                n += 1.0;
                            }
                        }
                    }
                    out[y * w + x] = s / n;
                }
            }
            out
        };
        let b = blur(&blur(&raw));
        b.iter().map(|v| v * 255.0).collect()
    }

    /// Sampel bilinear dengan tepi dijepit.
    pub fn sample(img: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
        let x = x.clamp(0.0, (w - 1) as f32);
        let y = y.clamp(0.0, (h - 1) as f32);
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let a = img[y0 * w + x0] * (1.0 - fx) + img[y0 * w + x1] * fx;
        let b = img[y1 * w + x0] * (1.0 - fx) + img[y1 * w + x1] * fx;
        a * (1.0 - fy) + b * fy
    }

    /// Frame `w`×`h` dari tekstur besar `big` (`bw`×`bh`): piksel keluaran (x, y)
    /// mengambil titik sumber `src(x, y)`.
    pub fn render(
        big: &[f32],
        bw: usize,
        bh: usize,
        w: usize,
        h: usize,
        src: impl Fn(f32, f32) -> (f32, f32),
    ) -> Vec<u8> {
        let mut out = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let (sx, sy) = src(x as f32, y as f32);
                out[y * w + x] = sample(big, bw, bh, sx, sy).round().clamp(0.0, 255.0) as u8;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::testutil::*;
    use super::*;

    const W: usize = 160;
    const H: usize = 90;

    /// Tekstur besar dengan margin, frame diambil dari tengahnya.
    fn big() -> (Vec<f32>, usize, usize) {
        let (bw, bh) = (240, 170);
        (texture(bw, bh, 7), bw, bh)
    }

    /// Frame dengan transformasi konten: titik konten p tampil di
    /// c + s·R(rot)·(p − c) + (tx, ty).
    fn frame(tx: f32, ty: f32, s: f32, rot: f32) -> Vec<u8> {
        let (b, bw, bh) = big();
        let (ox, oy) = (40.0, 40.0);
        let (cx, cy) = ((W as f32 - 1.0) / 2.0, (H as f32 - 1.0) / 2.0);
        let (cs, sn) = (rot.cos(), rot.sin());
        render(&b, bw, bh, W, H, |x, y| {
            // Balikkan: p = c + R(-rot)·((x,y) − c − t)/s.
            let (u, v) = ((x - cx - tx) / s, (y - cy - ty) / s);
            let (px, py) = (cs * u + sn * v, -sn * u + cs * v);
            (px + cx + ox, py + cy + oy)
        })
    }

    #[test]
    fn identical_frames_are_static() {
        let a = frame(0.0, 0.0, 1.0, 0.0);
        let m = estimate(&a, &a, W, H);
        assert!(m.valid > 0.8, "{m:?}");
        assert!(m.dx.abs() < 0.1 && m.dy.abs() < 0.1, "{m:?}");
        assert!(
            (m.scale - 1.0).abs() < 0.002 && m.rot.abs() < 0.002,
            "{m:?}"
        );
        assert!(m.local.is_none(), "{m:?}");
    }

    #[test]
    fn translation_is_recovered() {
        let a = frame(0.0, 0.0, 1.0, 0.0);
        let b = frame(3.0, -2.0, 1.0, 0.0);
        let m = estimate(&a, &b, W, H);
        assert!(
            (m.dx - 3.0).abs() < 0.3 && (m.dy + 2.0).abs() < 0.3,
            "{m:?}"
        );
        assert!((m.scale - 1.0).abs() < 0.004, "{m:?}");
    }

    #[test]
    fn large_translation_is_recovered() {
        let a = frame(0.0, 0.0, 1.0, 0.0);
        let b = frame(-14.0, 5.0, 1.0, 0.0);
        let m = estimate(&a, &b, W, H);
        assert!(
            (m.dx + 14.0).abs() < 0.5 && (m.dy - 5.0).abs() < 0.5,
            "{m:?}"
        );
    }

    #[test]
    fn zoom_is_recovered() {
        let a = frame(0.0, 0.0, 1.0, 0.0);
        let b = frame(0.0, 0.0, 1.03, 0.0);
        let m = estimate(&a, &b, W, H);
        assert!((m.scale - 1.03).abs() < 0.006, "{m:?}");
        assert!(m.dx.abs() < 0.3 && m.dy.abs() < 0.3, "{m:?}");
    }

    #[test]
    fn rotation_is_recovered() {
        let a = frame(0.0, 0.0, 1.0, 0.0);
        let r = 2f32.to_radians();
        let b = frame(0.0, 0.0, 1.0, r);
        let m = estimate(&a, &b, W, H);
        assert!((m.rot - r).abs() < 0.006, "{m:?}");
    }

    #[test]
    fn pan_does_not_invent_an_object_at_the_edge() {
        for d in [-6.0, 6.0, -14.0] {
            let a = frame(0.0, 0.0, 1.0, 0.0);
            let b = frame(d, 0.0, 1.0, 0.0);
            let m = estimate(&a, &b, W, H);
            assert!(m.local.is_none(), "d={d} {m:?}");
        }
    }

    #[test]
    fn mostly_flat_frame_with_texture_is_still_valid() {
        // Hanya pita atas 30 px bertekstur, sisanya rata (seperti bar warna).
        let flatten = |mut f: Vec<u8>| {
            for p in f.iter_mut().skip(30 * W) {
                *p = 128;
            }
            f
        };
        let a = flatten(frame(0.0, 0.0, 1.0, 0.0));
        let b = flatten(frame(-5.0, 0.0, 1.0, 0.0));
        let m = estimate(&a, &b, W, H);
        assert!((m.dx + 5.0).abs() < 0.3, "{m:?}");
        assert!(m.valid > 0.5, "{m:?}");
    }

    #[test]
    fn straight_edges_do_not_fake_vertical_motion() {
        // Bar warna rata tegak (tepi 1D, seperti testsrc) dan satu pita
        // gradasi mendatar; konten bergeser 8 px ke kiri saja.
        let scene = |x: f32, y: f32| -> f32 {
            if (55.0..75.0).contains(&y) {
                // Gradasi mendatar halus, sama di setiap baris.
                return ((x + 100.0) * 0.8).rem_euclid(255.0);
            }
            let bar = ((x + 1000.0) / 37.0).floor() as i32;
            [30.0, 200.0, 90.0, 160.0, 240.0][bar.rem_euclid(5) as usize]
        };
        let render_at = |off: f32| -> Vec<u8> {
            (0..W * H)
                .map(|i| scene((i % W) as f32 + off, (i / W) as f32) as u8)
                .collect()
        };
        let m = estimate(&render_at(0.0), &render_at(8.0), W, H);
        assert!((m.dx + 8.0).abs() < 0.3, "{m:?}");
        assert!(m.dy.abs() < 0.3, "{m:?}");
    }

    #[test]
    fn flat_frames_are_not_valid() {
        let a = vec![120u8; W * H];
        let m = estimate(&a, &a, W, H);
        assert!(m.valid < 0.1, "{m:?}");
        assert!(m.local.is_none(), "{m:?}");
    }

    #[test]
    fn moving_object_is_local() {
        // Latar bertekstur diam, kotak bertekstur lain 24 px bergeser 4 px ke kanan
        // di bagian kanan frame.
        let bg = frame(0.0, 0.0, 1.0, 0.0);
        let obj = texture(24, 24, 99);
        let paste = |x0: usize| {
            let mut f = bg.clone();
            for y in 0..24 {
                for x in 0..24 {
                    f[(33 + y) * W + x0 + x] = obj[y * 24 + x] as u8;
                }
            }
            f
        };
        let m = estimate(&paste(110), &paste(114), W, H);
        assert!(m.dx.abs() < 0.3 && m.dy.abs() < 0.3, "{m:?}");
        let l = m.local.expect("objek bergerak harus terdeteksi");
        assert!(l.cx > 0.6, "{l:?}");
        assert!(l.vx > 2.0 && l.vy.abs() < 1.0, "{l:?}");
    }
    #[test]
    fn static_background_beats_large_moving_object() {
        // Kamera diam: hanya pita kiri 40 px yang latar; objek bertekstur besar
        // (3/4 frame) bergeser (3, 1) px. Dulu model mengikuti objek.
        let bg = frame(0.0, 0.0, 1.0, 0.0);
        let (b, bw, bh) = (texture(200, 120, 31), 200, 120);
        let paste = |tx: f32, ty: f32| {
            let obj = render(&b, bw, bh, W, H, |x, y| (x - tx + 20.0, y - ty + 15.0));
            let mut f = bg.clone();
            for y in 0..H {
                for x in 40..W {
                    f[y * W + x] = obj[y * W + x];
                }
            }
            f
        };
        let m = estimate(&paste(0.0, 0.0), &paste(3.0, 1.0), W, H);
        assert!(m.dx.abs() < 0.3 && m.dy.abs() < 0.3, "{m:?}");
        assert!((m.scale - 1.0).abs() < 0.002, "{m:?}");
        let l = m.local.expect("objek besar harus terbaca objek");
        assert!(l.vx > 2.0, "{l:?}");
    }

    #[test]
    fn small_static_logo_does_not_stop_a_pan() {
        // Logo diam 16x16 di pojok (sekitar 3% blok) di atas kamera yang geser.
        let logo = texture(16, 16, 5);
        let stamp = |mut f: Vec<u8>| {
            for y in 0..16 {
                for x in 0..16 {
                    f[(4 + y) * W + 4 + x] = logo[y * 16 + x] as u8;
                }
            }
            f
        };
        let a = stamp(frame(0.0, 0.0, 1.0, 0.0));
        let b = stamp(frame(-4.0, 0.0, 1.0, 0.0));
        let m = estimate(&a, &b, W, H);
        assert!((m.dx + 4.0).abs() < 0.3, "{m:?}");
    }
}
