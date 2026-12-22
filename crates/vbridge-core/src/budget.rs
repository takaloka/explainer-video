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

/// Urutan masuk frame: prioritas turun; di dalam satu prioritas, urutan yang
/// membuat setiap awalan tersebar merata dalam waktu.
pub fn priority_order(frames: &[(f64, u8)]) -> Vec<usize> {
    let mut priorities: Vec<u8> = frames.iter().map(|f| f.1).collect();
    priorities.sort_unstable_by(|a, b| b.cmp(a));
    priorities.dedup();
    let mut order = Vec::with_capacity(frames.len());
    for p in priorities {
        let mut group: Vec<usize> = (0..frames.len()).filter(|&i| frames[i].1 == p).collect();
        group.sort_by(|&a, &b| frames[a].0.total_cmp(&frames[b].0));
        let n = group.len();
        let mut taken = vec![false; n];
        for k in 1..=n {
            for pos in crate::pack::select_evenly(n, k) {
                if !taken[pos] {
                    taken[pos] = true;
                    order.push(group[pos]);
                }
            }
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
        // Interval: awalan dua yang pertama adalah ujung-ujungnya, lalu yang di tengah.
        assert_eq!(&order[2..4], &[0, 6]);
        assert_eq!(order[4], 3);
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
