//! M10 pemangkas: bahan untuk memangkas isi payload sesuai anggaran token.

/// Kata pengisi yang dibuang dari transkrip saat memangkas (bahasa Indonesia dan Inggris).
pub const FILLERS: &[&str] = &["eh", "em", "ehm", "emm", "hmm", "uh", "um", "umm", "eee"];

/// Tingkat sisi panjang frame saat diturunkan, dari besar ke kecil.
pub const TIERS: &[u32] = &[1280, 1024, 768, 512];

/// Buang kata pengisi dan kata yang terulang langsung ("saya saya" → "saya").
pub fn clean_transcript(text: &str) -> String {
    let bare = |w: &str| {
        w.trim_matches(|c: char| !c.is_alphanumeric())
            .to_lowercase()
    };
    let mut out: Vec<&str> = Vec::new();
    let mut last: Option<String> = None;
    for word in text.split_whitespace() {
        let b = bare(word);
        if FILLERS.contains(&b.as_str()) {
            continue;
        }
        if !b.is_empty() && last.as_deref() == Some(b.as_str()) {
            continue;
        }
        last = Some(b);
        out.push(word);
    }
    out.join(" ")
}

/// Urutan masuk frame: prioritas turun; di dalam satu prioritas, berulang kali
/// frame yang paling jauh dalam waktu dari semua frame yang sudah masuk
/// (termasuk yang berprioritas lebih tinggi), seri: yang lebih awal.
pub fn priority_order(frames: &[(f64, u8)]) -> Vec<usize> {
    let mut priorities: Vec<u8> = frames.iter().map(|f| f.1).collect();
    priorities.sort_unstable_by(|a, b| b.cmp(a));
    priorities.dedup();
    let mut order: Vec<usize> = Vec::with_capacity(frames.len());
    for p in priorities {
        let mut left: Vec<usize> = (0..frames.len()).filter(|&i| frames[i].1 == p).collect();
        left.sort_by(|&a, &b| frames[a].0.total_cmp(&frames[b].0));
        while !left.is_empty() {
            // Paling jauh dari semua frame yang sudah masuk (seri: yang lebih awal).
            let gap = |i: usize| {
                order
                    .iter()
                    .map(|&j| (frames[i].0 - frames[j].0).abs())
                    .fold(f64::INFINITY, f64::min)
            };
            let mut best = 0;
            for k in 1..left.len() {
                if gap(left[k]) > gap(left[best]) {
                    best = k;
                }
            }
            order.push(left.remove(best));
        }
    }
    order
}

/// Urutan yang menyebar dalam waktu: yang pertama, lalu berulang kali yang
/// paling jauh dari semua yang sudah terpilih (seri: yang lebih awal). Momen
/// yang terpencil masuk sebelum frame ke-sekian dari deretan yang rapat.
pub fn time_spread_order(times: &[f64]) -> Vec<usize> {
    let n = times.len();
    let mut order = Vec::with_capacity(n);
    if n == 0 {
        return order;
    }
    let mut dist = vec![f64::INFINITY; n];
    let mut taken = vec![false; n];
    let mut next = 0;
    for _ in 0..n {
        taken[next] = true;
        order.push(next);
        for i in 0..n {
            dist[i] = dist[i].min((times[i] - times[next]).abs());
        }
        let mut best: Option<usize> = None;
        for i in (0..n).filter(|&i| !taken[i]) {
            if best.is_none_or(|b| dist[i] > dist[b]) {
                best = Some(i);
            }
        }
        match best {
            Some(b) => next = b,
            None => break,
        }
    }
    order
}

/// Tingkat sisi panjang berikutnya di bawah `long_side` (paling kecil 512).
pub fn next_tier(long_side: u32) -> Option<u32> {
    TIERS.iter().copied().find(|&t| t < long_side)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_spread_reaches_an_isolated_moment_before_a_dense_burst() {
        // Rekaman layar asli: perintah `cat` sendirian di 17 s, lalu banyak
        // frame berdekatan saat layar digulir (21..29 s).
        let t = [
            9.5, 17.0, 21.0, 21.5, 21.75, 22.25, 22.5, 23.0, 23.25, 24.5, 25.0, 28.0, 34.25,
        ];
        let order = time_spread_order(&t);
        assert_eq!(order.len(), t.len());
        assert_eq!(&order[..2], &[0, 12]);
        let pos = order.iter().position(|&i| i == 1).unwrap();
        assert!(pos <= 4, "{order:?}");
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..t.len()).collect::<Vec<_>>());
    }

    #[test]
    fn fillers_and_repeats_are_removed() {
        assert_eq!(
            clean_transcript("Eh, saya saya mau, um, bilang bahwa bahwa sungai itu ehm penting."),
            "saya mau, bilang bahwa sungai itu penting."
        );
        assert_eq!(
            clean_transcript("So so I think, uh, we we should go"),
            "So I think, we should go"
        );
    }

    #[test]
    fn meaningful_words_are_kept() {
        let t = "Hemat energi itu penting, emas naik, umur panjang.";
        assert_eq!(clean_transcript(t), t);
        assert_eq!(clean_transcript("  "), "");
    }

    #[test]
    fn lower_priority_frames_fill_the_largest_time_gaps() {
        // Kamera parkir asli: awal shot di 3,25 s (orang), lalu puncak objek
        // 7,75 (orang lagi), 16,25 (mobil putih), 28,25 (pesepeda), 46,25.
        // Dulu tersebar per indeks: 7,75 dan 46,25 dulu, mobil putih kalah.
        let frames = [(3.25, 4), (7.75, 3), (16.25, 3), (28.25, 3), (46.25, 3)];
        assert_eq!(&priority_order(&frames)[..4], &[0, 4, 3, 2]);
    }

    #[test]
    fn priority_then_spread() {
        // Waktu dan prioritas; indeks 1 dan 4 berprioritas tertinggi.
        let frames = [
            (0.0, 1),
            (1.0, 4),
            (2.0, 1),
            (3.0, 1),
            (4.0, 4),
            (5.0, 1),
            (6.0, 1),
        ];
        let order = priority_order(&frames);
        assert_eq!(order.len(), 7);
        assert_eq!(&order[..2], &[1, 4]);
        // Lalu celah terbesar dari 1 s dan 4 s: 6 s (jarak 2), kemudian yang
        // berjarak 1 dari urutan paling awal.
        assert_eq!(&order[2..4], &[6, 0]);
        assert_eq!(order[4], 2);
        let mut sorted = order.clone();
        sorted.sort();
        assert_eq!(sorted, (0..7).collect::<Vec<_>>());
    }

    #[test]
    fn tiers_step_down_once_and_stop_at_512() {
        assert_eq!(next_tier(1568), Some(1280));
        assert_eq!(next_tier(1280), Some(1024));
        assert_eq!(next_tier(800), Some(768));
        assert_eq!(next_tier(768), Some(512));
        assert_eq!(next_tier(600), Some(512));
        assert_eq!(next_tier(512), None);
        assert_eq!(next_tier(320), None);
    }
}
