//! M8 OCR: pemilihan frame yang layak dibaca, pembersihan baris, dan
//! penghapus teks layar yang berulang. Mesin OCR-nya di balik trait
//! [`TextReader`] (ocrs di fitur `ocr`).

use crate::Result;
use crate::timeline::ScreenText;

/// Satu baris teks terbaca, kotak dalam piksel gambar yang dibaca.
#[derive(Debug, Clone, PartialEq)]
pub struct OcrLine {
    pub text: String,
    /// `[x0, y0, x1, y1]`.
    pub bbox: [u32; 4],
}

/// Mesin OCR: baca semua baris teks pada satu gambar RGB.
pub trait TextReader: Send + Sync {
    fn read(&self, rgb: &image::RgbImage) -> Result<Vec<OcrLine>>;
}

/// Teks terbaca pada satu frame.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameText {
    pub t_s: f64,
    /// Indeks segmen tempat frame berada.
    pub segment: usize,
    pub lines: Vec<OcrLine>,
}

/// Hasil penghapus duplikat.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Deduped {
    /// Teks baru per segmen, berurutan waktu.
    pub per_segment: Vec<Vec<ScreenText>>,
    /// Teks yang tampil hampir sepanjang video (watermark, nama kanal).
    pub persistent: Vec<String>,
}

/// Ambang kepadatan tepi tajam satu petak (kisi 4×4) agar frame dibaca OCR.
/// Dikalibrasi: watermark 10 px di frame 512 px ≈ 0,027, teks bawah layar ≈ 0,1,
/// layar polos 0. Frame alami yang detail ikut terbaca (biaya waktu, bukan galat).
pub const OCR_TILE_EDGES: f32 = 0.02;
/// Rasio kemiripan Levenshtein minimal agar dua baris dianggap sama.
pub const SIMILAR_RATIO: f32 = 0.85;
/// Teks dianggap selalu tampil bila ada di porsi frame ber-OCR sebanyak ini...
pub const PERSISTENT_SHARE: f32 = 0.5;
/// ...di sekurangnya sekian segmen...
pub const PERSISTENT_SEGMENTS: usize = 3;
/// ...dari sekurangnya sekian frame ber-OCR.
pub const PERSISTENT_MIN_FRAMES: usize = 4;

/// Apakah frame abu-abu ini perlu dibaca OCR: ada petak (kisi 4×4) yang
/// tepi tajamnya cukup padat, seperti teks.
pub fn ocr_candidate(gray: &[u8], w: usize, h: usize) -> bool {
    if w < 8 || h < 8 || gray.len() < w * h {
        return false;
    }
    (0..16).any(|t| {
        let (tx, ty) = (t % 4, t / 4);
        let (x0, x1) = (tx * w / 4, (tx + 1) * w / 4);
        let (y0, y1) = (ty * h / 4, (ty + 1) * h / 4);
        let mut tile = Vec::with_capacity((x1 - x0) * (y1 - y0));
        for y in y0..y1 {
            tile.extend_from_slice(&gray[y * w + x0..y * w + x1]);
        }
        crate::visual::edge_density(&tile, x1 - x0, y1 - y0) >= OCR_TILE_EDGES
    })
}

/// Bersihkan satu baris hasil OCR; `None` bila sampah (kurang dari dua
/// huruf/angka, atau kurang dari separuhnya huruf/angka).
pub fn clean_line(s: &str) -> Option<String> {
    let text = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let chars = text.chars().filter(|c| !c.is_whitespace()).count();
    let alnum = text.chars().filter(|c| c.is_alphanumeric()).count();
    (alnum >= 2 && alnum * 2 >= chars).then_some(text)
}

/// Huruf kecil, hanya huruf/angka dan satu spasi.
pub fn normalize(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_alphanumeric() {
                c.to_lowercase().next().unwrap_or(c)
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn levenshtein(a: &[char], b: &[char]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let sub = prev[j] + usize::from(ca != cb);
            cur[j + 1] = sub.min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// Dua baris dianggap sama: angkanya persis sama (harga, tanggal) dan
/// teks ternormalisasinya mirip (rasio Levenshtein ≥ [`SIMILAR_RATIO`]).
pub fn similar(a: &str, b: &str) -> bool {
    let (na, nb) = (normalize(a), normalize(b));
    let digits = |s: &str| s.chars().filter(char::is_ascii_digit).collect::<String>();
    if digits(&na) != digits(&nb) {
        return false;
    }
    let (ca, cb): (Vec<char>, Vec<char>) = (na.chars().collect(), nb.chars().collect());
    let longest = ca.len().max(cb.len());
    if longest == 0 {
        return true;
    }
    1.0 - levenshtein(&ca, &cb) as f32 / longest as f32 >= SIMILAR_RATIO
}

/// Buang teks yang berulang; pindahkan teks yang hampir selalu tampil ke `persistent`.
pub fn dedupe(frames: &[FrameText], n_segments: usize) -> Deduped {
    let mut order: Vec<&FrameText> = frames.iter().collect();
    order.sort_by(|a, b| a.t_s.total_cmp(&b.t_s));

    // Kelompok baris mirip: wakil, frame yang memuatnya, segmennya.
    struct Group {
        text: String,
        frames: usize,
        segments: Vec<usize>,
    }
    let mut groups: Vec<Group> = Vec::new();
    for f in &order {
        let mut seen_here: Vec<usize> = Vec::new();
        for l in &f.lines {
            let gi = match groups.iter().position(|g| similar(&g.text, &l.text)) {
                Some(i) => i,
                None => {
                    groups.push(Group {
                        text: l.text.clone(),
                        frames: 0,
                        segments: Vec::new(),
                    });
                    groups.len() - 1
                }
            };
            if !seen_here.contains(&gi) {
                seen_here.push(gi);
                groups[gi].frames += 1;
                if !groups[gi].segments.contains(&f.segment) {
                    groups[gi].segments.push(f.segment);
                }
            }
        }
    }
    let n_frames = order.iter().filter(|f| !f.lines.is_empty()).count();
    let persistent: Vec<String> = if n_frames >= PERSISTENT_MIN_FRAMES {
        groups
            .iter()
            .filter(|g| {
                g.frames as f32 >= PERSISTENT_SHARE * n_frames as f32
                    && g.segments.len() >= PERSISTENT_SEGMENTS
            })
            .map(|g| g.text.clone())
            .collect()
    } else {
        Vec::new()
    };

    let mut per_segment: Vec<Vec<ScreenText>> = vec![Vec::new(); n_segments];
    let mut emitted: Vec<String> = Vec::new();
    for f in &order {
        for l in &f.lines {
            if persistent
                .iter()
                .chain(&emitted)
                .any(|e| similar(e, &l.text))
            {
                continue;
            }
            emitted.push(l.text.clone());
            if let Some(seg) = per_segment.get_mut(f.segment) {
                seg.push(ScreenText {
                    t_s: f.t_s,
                    text: l.text.clone(),
                    bbox: l.bbox,
                });
            }
        }
    }
    Deduped {
        per_segment,
        persistent,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(t: &str) -> OcrLine {
        OcrLine {
            text: t.to_string(),
            bbox: [0, 0, 10, 10],
        }
    }

    fn ft(t_s: f64, segment: usize, lines: &[&str]) -> FrameText {
        FrameText {
            t_s,
            segment,
            lines: lines.iter().map(|l| line(l)).collect(),
        }
    }

    fn texts(v: &[ScreenText]) -> Vec<(f64, &str)> {
        v.iter().map(|s| (s.t_s, s.text.as_str())).collect()
    }

    #[test]
    fn garbage_lines_are_dropped() {
        for g in ["", "|", " a ", "~~##", "-- . ,", "1"] {
            assert_eq!(clean_line(g), None, "{g:?}");
        }
        assert_eq!(
            clean_line("  Ketua   Komunitas "),
            Some("Ketua Komunitas".to_string())
        );
        assert_eq!(clean_line("!!ab"), Some("!!ab".to_string()));
        assert_eq!(clean_line("Rp 25.000"), Some("Rp 25.000".to_string()));
    }

    #[test]
    fn normalize_keeps_letters_and_digits() {
        assert_eq!(
            normalize("  Narasumber:  Ketua-Komunitas! "),
            "narasumber ketua komunitas"
        );
    }

    #[test]
    fn similar_ignores_case_punctuation_and_small_ocr_errors() {
        assert!(similar(
            "Narasumber: Ketua Komunitas",
            "narasumber ketua komunitas"
        ));
        assert!(similar(
            "Narasumber: Ketua Komunitas",
            "Narasumber: Ketua Kornunitas"
        ));
        assert!(!similar("Narasumber: Ketua Komunitas", "Ketua RT"));
        assert!(!similar("Diskon 10%", "Diskon 50%"));
    }

    #[test]
    fn repeated_line_kept_once_at_first_time() {
        let frames = [
            ft(1.0, 0, &["Narasumber: Ketua Komunitas", "Bojonegoro"]),
            ft(2.0, 0, &["Narasumber: Ketua Kornunitas"]),
            ft(
                5.0,
                1,
                &["narasumber ketua komunitas", "Sungai Bengawan Solo"],
            ),
        ];
        let d = dedupe(&frames, 2);
        assert_eq!(
            texts(&d.per_segment[0]),
            vec![(1.0, "Narasumber: Ketua Komunitas"), (1.0, "Bojonegoro")]
        );
        assert_eq!(
            texts(&d.per_segment[1]),
            vec![(5.0, "Sungai Bengawan Solo")]
        );
        assert!(d.persistent.is_empty());
    }

    #[test]
    fn persistent_text_moves_to_media() {
        let frames = [
            ft(1.0, 0, &["takaloka.in", "Babak satu"]),
            ft(4.0, 1, &["takaloka.in"]),
            ft(7.0, 2, &["takaloka.in", "Babak dua"]),
            ft(9.0, 2, &["Babak tiga"]),
            ft(11.0, 3, &["takaloka.in"]),
        ];
        let d = dedupe(&frames, 4);
        assert_eq!(d.persistent, vec!["takaloka.in".to_string()]);
        let all: Vec<&str> = d
            .per_segment
            .iter()
            .flatten()
            .map(|s| s.text.as_str())
            .collect();
        assert_eq!(all, vec!["Babak satu", "Babak dua", "Babak tiga"]);
    }

    #[test]
    fn text_in_few_frames_is_not_persistent() {
        // Tampil di 2 dari 2 frame ber-OCR, tetapi terlalu sedikit frame.
        let frames = [ft(1.0, 0, &["Judul"]), ft(4.0, 1, &["Judul"])];
        let d = dedupe(&frames, 2);
        assert!(d.persistent.is_empty());
        assert_eq!(texts(&d.per_segment[0]), vec![(1.0, "Judul")]);
    }

    #[test]
    fn flat_frame_is_not_candidate() {
        assert!(!ocr_candidate(&[128; 320 * 180], 320, 180));
    }

    #[test]
    fn lower_third_frame_is_candidate() {
        // Rata kecuali satu pita teks (garis-garis tajam) di bawah kiri.
        let (w, h) = (320, 180);
        let mut f = vec![90u8; w * h];
        for y in 140..160 {
            for x in 20..140 {
                if (x / 2 + y / 3) % 3 == 0 {
                    f[y * w + x] = 250;
                }
            }
        }
        assert!(ocr_candidate(&f, w, h));
    }

    #[test]
    fn soft_gradient_is_not_candidate() {
        let (w, h) = (320, 180);
        let f: Vec<u8> = (0..w * h).map(|i| ((i % w) * 255 / w) as u8).collect();
        assert!(!ocr_candidate(&f, w, h));
    }
}
