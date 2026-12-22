//! M8 OCR: pemilihan frame yang layak dibaca, pembersihan baris, dan
//! penghapus teks layar yang berulang. Mesin OCR-nya di balik trait
//! [`TextReader`] (ocrs di fitur `ocr`).

use crate::Result;
use crate::timeline::ScreenText;

/// Satu baris teks terbaca, kotak dalam piksel gambar yang dibaca.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct OcrLine {
    pub text: String,
    /// `[x0, y0, x1, y1]`.
    pub bbox: [u32; 4],
}

/// Mesin OCR: baca semua baris teks pada satu gambar RGB.
pub trait TextReader: Send + Sync {
    fn read(&self, rgb: &image::RgbImage) -> Result<Vec<OcrLine>>;
    /// Id untuk kunci cache: berubah bila hasilnya bisa berubah (model, bahasa,
    /// versi). `None` = hasil mesin ini tidak di-cache.
    fn cache_id(&self) -> Option<String> {
        None
    }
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
/// Baris yang sebagian besar angka dan hanya berbeda angka di kotak yang
/// sama (jam, skor, penghitung) dicatat paling banyak sekian kali.
pub const COUNTER_MAX: usize = 5;

/// Jarak tegak terbesar antara dua baris satu blok, relatif tinggi baris.
pub const TITLE_GAP: f32 = 0.6;
/// Selisih titik tengah mendatar terbesar, relatif lebar baris yang lebih lebar.
pub const TITLE_CENTER: f32 = 0.15;
/// Rasio tinggi baris terbesar dalam satu blok.
pub const TITLE_HEIGHT_RATIO: f32 = 1.6;

/// Gabungkan baris yang bertumpuk rapat dan rata tengah (judul beberapa
/// baris) menjadi satu baris, berurutan dari atas. Baris lain tetap.
/// Dipakai di luar rekaman layar: baris terminal rata kiri tidak digabung.
pub fn join_title_lines(lines: Vec<OcrLine>) -> Vec<OcrLine> {
    let n = lines.len();
    let mut by_y: Vec<usize> = (0..n).collect();
    by_y.sort_by_key(|&i| (lines[i].bbox[1], lines[i].bbox[0]));
    let h = |b: [u32; 4]| (b[3].saturating_sub(b[1])).max(1) as f32;
    let w = |b: [u32; 4]| (b[2].saturating_sub(b[0])).max(1) as f32;
    let cx = |b: [u32; 4]| (b[0] + b[2]) as f32 / 2.0;
    // Tiap blok: indeks baris dari atas ke bawah.
    let mut blocks: Vec<Vec<usize>> = Vec::new();
    for i in by_y {
        let b = lines[i].bbox;
        let host = blocks.iter_mut().find(|blk| {
            let a = lines[*blk.last().unwrap()].bbox;
            let (ha, hb) = (h(a), h(b));
            let gap = b[1] as f32 - a[3] as f32;
            gap >= -0.3 * ha.min(hb)
                && gap <= TITLE_GAP * ha.min(hb)
                && ha.max(hb) / ha.min(hb) <= TITLE_HEIGHT_RATIO
                && (cx(a) - cx(b)).abs() <= TITLE_CENTER * w(a).max(w(b))
        });
        match host {
            Some(blk) => blk.push(i),
            None => blocks.push(vec![i]),
        }
    }
    blocks.sort_by_key(|blk| *blk.iter().min().unwrap());
    blocks
        .into_iter()
        .map(|blk| {
            let text = blk
                .iter()
                .map(|&i| lines[i].text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let mut bbox = lines[blk[0]].bbox;
            for &i in &blk[1..] {
                let o = lines[i].bbox;
                bbox = [
                    bbox[0].min(o[0]),
                    bbox[1].min(o[1]),
                    bbox[2].max(o[2]),
                    bbox[3].max(o[3]),
                ];
            }
            OcrLine { text, bbox }
        })
        .collect()
}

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

/// Bersihkan satu baris hasil OCR; `None` bila sampah: kurang dari tiga
/// huruf/angka (dua boleh bila ada angka, misalnya "50%"), atau kurang dari
/// separuhnya huruf/angka.
pub fn clean_line(s: &str) -> Option<String> {
    let text = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let chars = text.chars().filter(|c| !c.is_whitespace()).count();
    let alnum = text.chars().filter(|c| c.is_alphanumeric()).count();
    let digit = text.chars().any(|c| c.is_ascii_digit());
    // Dua huruf tanpa angka hampir selalu potongan salah baca.
    let enough = alnum >= 3 || (alnum >= 2 && digit);
    (enough && alnum * 2 >= chars && word_shapes_ok(&text)).then_some(text)
}

/// Sekurangnya separuh huruf baris ada di kata yang bentuknya wajar.
/// ocrs tidak memberi skor keyakinan; sampah dari tekstur dan huruf bergaya
/// di video asli punya bentuk khas (lihat [`plausible_word`]).
fn word_shapes_ok(text: &str) -> bool {
    let (mut ok, mut all) = (0usize, 0usize);
    for word in text
        .split(|c: char| !c.is_alphabetic())
        .filter(|w| !w.is_empty())
    {
        let n = word.chars().count();
        all += n;
        if plausible_word(word) {
            ok += n;
        }
    }
    ok * 2 >= all
}

/// Kata wajar: huruf kecil semua, besar semua, atau gabungan kata berawal
/// huruf besar (`YouTube`, `iPhone`); tanpa huruf yang berulang 4 kali; dan
/// punya vokal, kecuali singkatan huruf besar sampai 5 huruf (`HTML`).
fn plausible_word(word: &str) -> bool {
    let cs: Vec<char> = word.chars().collect();
    if cs
        .windows(4)
        .any(|w| w.iter().all(|c| c.to_lowercase().eq(w[0].to_lowercase())))
    {
        return false;
    }
    let upper = cs.iter().all(|c| !c.is_lowercase());
    let lower = cs.iter().all(|c| !c.is_uppercase());
    // Awalan kecil opsional, lalu potongan Besar+kecil (minimal 2 kecil),
    // atau satu huruf besar di awal kata saja (`Load`, `I`).
    let camel = {
        let start = cs.iter().take_while(|c| !c.is_uppercase()).count();
        let mut i = start;
        let mut good = true;
        let mut chunks = 0;
        while i < cs.len() {
            let tail = cs[i + 1..].iter().take_while(|c| !c.is_uppercase()).count();
            if tail < 2 && !(start == 0 && i == 0 && i + 1 + tail == cs.len()) {
                good = false;
                break;
            }
            chunks += 1;
            i += 1 + tail;
        }
        good && chunks >= 1
    };
    if !(upper || lower || camel) {
        return false;
    }
    let vowel = cs.iter().any(|c| "aeiouyAEIOUY".contains(*c));
    vowel || (upper && cs.len() <= 5) || cs.len() < 3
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

/// Baris yang sudah dinormalisasi sekali, untuk perbandingan cepat.
struct Key {
    chars: Vec<char>,
    digits: String,
    /// Teks ternormalisasi dengan angka diganti `#` (pola jam/penghitung).
    masked: String,
}

impl Key {
    fn new(s: &str) -> Self {
        let n = normalize(s);
        Self {
            digits: n.chars().filter(char::is_ascii_digit).collect(),
            masked: n
                .chars()
                .map(|c| if c.is_ascii_digit() { '#' } else { c })
                .collect(),
            chars: n.chars().collect(),
        }
    }

    /// Sama dengan [`similar`], tanpa menormalisasi ulang.
    fn similar(&self, other: &Key) -> bool {
        if self.digits != other.digits {
            return false;
        }
        let (a, b) = (self.chars.len(), other.chars.len());
        let longest = a.max(b);
        if longest == 0 {
            return true;
        }
        // Selisih panjang saja sudah melewati batas rasio.
        if (a.abs_diff(b) as f32) > (1.0 - SIMILAR_RATIO) * longest as f32 {
            return false;
        }
        1.0 - levenshtein(&self.chars, &other.chars) as f32 / longest as f32 >= SIMILAR_RATIO
    }
}

/// Dua baris dianggap sama: angkanya persis sama (harga, tanggal) dan
/// teks ternormalisasinya mirip (rasio Levenshtein ≥ [`SIMILAR_RATIO`]).
pub fn similar(a: &str, b: &str) -> bool {
    Key::new(a).similar(&Key::new(b))
}

/// Irisan dibagi gabungan dua kotak.
fn iou(a: [u32; 4], b: [u32; 4]) -> f32 {
    let area =
        |r: [u32; 4]| f64::from(r[2].saturating_sub(r[0])) * f64::from(r[3].saturating_sub(r[1]));
    let inter = [
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ];
    let i = area(inter);
    let u = area(a) + area(b) - i;
    if u <= 0.0 { 0.0 } else { (i / u) as f32 }
}

/// Indeks yang dikelompokkan menurut angka baris: hanya baris berangka sama
/// yang bisa mirip, jadi pencarian cukup di satu ember.
#[derive(Default)]
struct Index {
    keys: Vec<Key>,
    by_digits: std::collections::HashMap<String, Vec<usize>>,
}

impl Index {
    fn find(&self, k: &Key) -> Option<usize> {
        self.by_digits
            .get(&k.digits)?
            .iter()
            .copied()
            .find(|&i| self.keys[i].similar(k))
    }

    fn push(&mut self, k: Key) -> usize {
        let i = self.keys.len();
        self.by_digits.entry(k.digits.clone()).or_default().push(i);
        self.keys.push(k);
        i
    }
}

/// Buang teks yang berulang; pindahkan teks yang hampir selalu tampil ke `persistent`.
pub fn dedupe(frames: &[FrameText], n_segments: usize) -> Deduped {
    let mut order: Vec<&FrameText> = frames.iter().collect();
    order.sort_by(|a, b| a.t_s.total_cmp(&b.t_s));

    // Kelompok baris mirip: wakil, jumlah frame yang memuatnya, segmennya.
    let mut groups = Index::default();
    let mut texts: Vec<String> = Vec::new();
    let mut counts: Vec<(usize, Vec<usize>)> = Vec::new();
    for f in &order {
        let mut seen_here: Vec<usize> = Vec::new();
        for l in &f.lines {
            let k = Key::new(&l.text);
            let gi = match groups.find(&k) {
                Some(i) => i,
                None => {
                    texts.push(l.text.clone());
                    counts.push((0, Vec::new()));
                    groups.push(k)
                }
            };
            if !seen_here.contains(&gi) {
                seen_here.push(gi);
                counts[gi].0 += 1;
                if !counts[gi].1.contains(&f.segment) {
                    counts[gi].1.push(f.segment);
                }
            }
        }
    }
    let n_frames = order.iter().filter(|f| !f.lines.is_empty()).count();
    let persistent_idx: Vec<usize> = if n_frames >= PERSISTENT_MIN_FRAMES {
        (0..texts.len())
            .filter(|&g| {
                counts[g].0 as f32 >= PERSISTENT_SHARE * n_frames as f32
                    && counts[g].1.len() >= PERSISTENT_SEGMENTS
            })
            .collect()
    } else {
        Vec::new()
    };
    let persistent: Vec<String> = persistent_idx.iter().map(|&g| texts[g].clone()).collect();
    let mut emitted = Index::default();
    for t in &persistent {
        emitted.push(Key::new(t));
    }

    // Pola angka yang berganti di kotak yang sama (jam, penghitung).
    let mut counters: Vec<(String, [u32; 4], usize)> = Vec::new();
    let mut per_segment: Vec<Vec<ScreenText>> = vec![Vec::new(); n_segments];
    for f in &order {
        for l in &f.lines {
            let k = Key::new(&l.text);
            if emitted.find(&k).is_some() {
                continue;
            }
            // Hanya baris yang sebagian besar angka (jam, skor, penghitung).
            let alnum = k.chars.iter().filter(|c| c.is_alphanumeric()).count();
            if !k.digits.is_empty() && k.digits.len() * 2 >= alnum {
                match counters
                    .iter_mut()
                    .find(|(m, b, _)| *m == k.masked && iou(*b, l.bbox) >= 0.5)
                {
                    Some(c) if c.2 >= COUNTER_MAX => continue,
                    Some(c) => {
                        c.1 = l.bbox;
                        c.2 += 1;
                    }
                    None => counters.push((k.masked.clone(), l.bbox, 1)),
                }
            }
            emitted.push(k);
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

    fn boxed(t: &str, bbox: [u32; 4]) -> OcrLine {
        OcrLine {
            text: t.to_string(),
            bbox,
        }
    }

    #[test]
    fn stacked_centered_title_lines_become_one_line() {
        // Video asli video-uji-1: judul tiga baris di tengah layar.
        let lines = vec![
            boxed("Judul", [433, 853, 636, 896]),
            boxed("tiga baris", [334, 894, 749, 936]),
            boxed("di tengah?", [342, 934, 733, 977]),
            boxed("takaloka", [40, 60, 200, 90]),
        ];
        let got = join_title_lines(lines);
        let t: Vec<&str> = got.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(t, ["Judul tiga baris di tengah?", "takaloka"]);
        assert_eq!(got[0].bbox, [334, 853, 749, 977]);
    }

    #[test]
    fn left_aligned_lines_and_far_lines_stay_apart() {
        // Terminal: rata kiri, lebar beda. Teks bawah jauh dari judul.
        let lines = vec![
            boxed("$ cat README.md", [10, 100, 300, 120]),
            boxed("# vbridge: bridge video ke token", [10, 122, 620, 142]),
            boxed("Judul", [300, 100, 420, 140]),
            boxed("teks penutup!", [280, 600, 440, 640]),
        ];
        let got = join_title_lines(lines.clone());
        assert_eq!(got, lines);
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
        assert_eq!(clean_line("Rp 25.000"), Some("Rp 25.000".to_string()));
        // Potongan dua huruf dari teks bergaya (video asli) adalah sampah;
        // angka pendek tetap disimpan.
        for g in ["in", "MO", "iA", "!!ab"] {
            assert_eq!(clean_line(g), None, "{g:?}");
        }
        assert_eq!(clean_line("50%"), Some("50%".to_string()));
        assert_eq!(clean_line("abc"), Some("abc".to_string()));
    }

    #[test]
    fn word_shape_garbage_is_dropped() {
        // Sampah ocrs pada tekstur dan huruf bergaya di video asli: huruf besar
        // kecil yang berselang-seling, huruf yang berulang, kata tanpa vokal.
        for g in [
            "PtReY",
            "OvIu aEB",
            "Ko vdiC",
            "51pnbw",
            "Mwwwwwwwwwwwwwosample label",
            "osIn",
        ] {
            assert_eq!(clean_line(g), None, "{g:?}");
        }
        for k in [
            "decoration sample",
            "BGOLDENLAP STUDIOS)",
            "cargo 1.97.0",
            "pay Load.json' (perintah 'pack')",
            "YouTube",
            "iPhone 15",
            "HTML",
            "Open a new browser. Chrome fast.",
        ] {
            assert_eq!(clean_line(k).as_deref(), Some(k), "{k:?}");
        }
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
    fn dedupe_is_fast_for_long_screen_recordings() {
        // 500 frame x 30 baris; halaman kode berganti tiap 10 frame (1.500 baris unik).
        let frames: Vec<FrameText> = (0..500)
            .map(|f| {
                let page = f / 10;
                FrameText {
                    t_s: f as f64,
                    segment: f / 50,
                    lines: (0..30)
                        .map(|k| {
                            line(&format!(
                                "fungsi_{page:03}_{k:03}(argumen) mengembalikan nilai"
                            ))
                        })
                        .collect(),
                }
            })
            .collect();
        let t0 = std::time::Instant::now();
        let d = dedupe(&frames, 10);
        let took = t0.elapsed();
        let n: usize = d.per_segment.iter().map(Vec::len).sum();
        assert_eq!(n, 1500);
        assert!(took.as_secs_f64() < 5.0, "{took:?}");
    }

    #[test]
    fn burned_in_clock_is_not_repeated_every_frame() {
        let frames: Vec<FrameText> = (0..20)
            .map(|i| FrameText {
                t_s: i as f64,
                segment: 0,
                lines: vec![
                    OcrLine {
                        text: format!("00:00:{i:02}"),
                        bbox: [10, 10, 90, 30],
                    },
                    line("Judul acara"),
                ],
            })
            .collect();
        let d = dedupe(&frames, 1);
        let clock = d.per_segment[0]
            .iter()
            .filter(|t| t.text.starts_with("00:00"))
            .count();
        assert!(clock <= COUNTER_MAX, "{clock}");
        // Angka yang berganti di tempat lain (bukan jam) tetap dicatat.
        assert!(d.per_segment[0].iter().any(|t| t.text == "Judul acara"));
    }

    #[test]
    fn numbered_steps_are_not_counters() {
        // "Langkah 1".."Langkah 8" di tempat yang sama adalah isi, bukan jam.
        let frames: Vec<FrameText> = (1..=8)
            .map(|i| {
                ft(
                    i as f64,
                    0,
                    &[&format!("Langkah {i}: buka menu pengaturan")],
                )
            })
            .collect();
        let d = dedupe(&frames, 1);
        assert_eq!(d.per_segment[0].len(), 8);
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
