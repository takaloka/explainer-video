//! M10 (Fase 1): susun badan permintaan Claude Messages API dari timeline.
//!
//! Fase 1 belum memangkas berdasarkan anggaran token; hanya membatasi jumlah
//! gambar (dipilih merata) dan melaporkan perkiraan token.

use std::path::{Component, Path};

use base64::Engine;
use serde_json::{Value, json};

use crate::timeline::Timeline;
use crate::{Error, Result};

/// Batas gambar per permintaan untuk model berkonteks 200 ribu token.
pub const DEFAULT_MAX_IMAGES: usize = 100;

/// Model tujuan payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Target {
    /// Claude Messages API (`POST /v1/messages`).
    #[default]
    Claude,
    /// Gemini API (`models/<model>:generateContent`).
    Gemini,
}

/// Token Gemini per gambar kecil atau per petak 768x768.
pub const GEMINI_TILE_TOKENS: u64 = 258;
/// Sisi petak gambar Gemini.
pub const GEMINI_TILE: u32 = 768;
/// Gambar Gemini yang kedua sisinya paling besar ini dihitung satu gambar kecil.
pub const GEMINI_SMALL: u32 = 384;
/// Perkiraan token video Gemini per detik: resolusi bawaan dan rendah, tanpa audio.
pub const GEMINI_VIDEO_TOKENS_PER_S: u64 = 263;
pub const GEMINI_VIDEO_LOW_TOKENS_PER_S: u64 = 66;
/// Token audio Gemini per detik.
pub const GEMINI_AUDIO_TOKENS_PER_S: u64 = 32;

impl Target {
    /// Perkiraan token satu gambar `w`x`h`. Claude: ⌈w/28⌉×⌈h/28⌉. Gemini:
    /// 258 bila kedua sisi ≤ 384 px, selain itu 258 per petak 768x768
    /// (perkiraan: Gemini memotong dan menskalakan gambar menjadi petak).
    pub fn image_tokens(self, w: u32, h: u32) -> u64 {
        match self {
            Self::Claude => estimate_image_tokens(w, h),
            Self::Gemini if w <= GEMINI_SMALL && h <= GEMINI_SMALL => GEMINI_TILE_TOKENS,
            Self::Gemini => {
                u64::from(w.div_ceil(GEMINI_TILE).max(1))
                    * u64::from(h.div_ceil(GEMINI_TILE).max(1))
                    * GEMINI_TILE_TOKENS
            }
        }
    }
}

impl std::fmt::Display for Target {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Claude => "claude",
            Self::Gemini => "gemini",
        })
    }
}

impl std::str::FromStr for Target {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "claude" => Ok(Self::Claude),
            "gemini" => Ok(Self::Gemini),
            _ => Err(Error::InvalidOption(format!(
                "target tidak dikenal: {s:?} (pilihan: claude, gemini)"
            ))),
        }
    }
}

/// Opsi penyusunan payload.
#[derive(Debug, Clone)]
pub struct PackOptions {
    /// ID model tujuan, wajib diisi pengguna.
    pub model: String,
    /// Pertanyaan atau instruksi di akhir pesan.
    pub prompt: String,
    pub max_tokens: u32,
    pub max_images: usize,
    /// Model tujuan: bentuk badan permintaan dan rumus token gambar.
    pub target: Target,
    /// Frame yang lebih besar dikecilkan ke sisi panjang ini (pemangkas saja;
    /// dipakai tahap 1 video panjang).
    pub max_long_side: Option<u32>,
    /// Sisipkan judul potongan setiap sekian detik (tahap 1 video panjang).
    pub chunk_s: Option<f64>,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self {
            model: String::new(),
            prompt: "Ringkas isi video ini secara berurutan dan sebut waktu (detik) tiap kejadian."
                .into(),
            max_tokens: 4096,
            max_images: DEFAULT_MAX_IMAGES,
            target: Target::Claude,
            max_long_side: None,
            chunk_s: None,
        }
    }
}

/// Ringkasan isi payload.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PackStats {
    pub images: usize,
    pub images_dropped: usize,
    /// Perkiraan token gambar: satu token per petak 28x28 piksel.
    pub image_tokens_est: u64,
    /// Perkiraan kasar token teks: sekitar 4 karakter per token.
    pub text_tokens_est: u64,
    /// Gambar yang resolusinya diturunkan satu tingkat oleh pemangkas.
    pub images_downscaled: usize,
    /// Anggaran yang dipakai pemangkas, bila ada.
    pub budget_tokens: Option<u64>,
    /// Baris teks Fase 3 (kalimat gerak/pembicara, teks layar) yang dibuang pemangkas.
    pub text_lines_dropped: usize,
    /// Perkiraan token (gambar + teks) per menit video.
    pub tokens_per_min: f64,
}

/// Perkiraan token satu gambar: ⌈w/28⌉ × ⌈h/28⌉.
pub fn estimate_image_tokens(w: u32, h: u32) -> u64 {
    u64::from(w.div_ceil(28)) * u64::from(h.div_ceil(28))
}

/// Pilih `k` indeks yang tersebar merata dari `0..n`, termasuk yang pertama dan terakhir.
pub fn select_evenly(n: usize, k: usize) -> Vec<usize> {
    match (n, k) {
        (0, _) | (_, 0) => Vec::new(),
        _ if k >= n => (0..n).collect(),
        (_, 1) => vec![0],
        _ => (0..k)
            .map(|i| ((i * (n - 1)) as f64 / (k - 1) as f64).round() as usize)
            .collect(),
    }
}

/// Jenis gambar dari byte awalnya (bukan dari ekstensi nama file).
fn sniff_media_type(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("image/jpeg")
    } else if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        Some("image/png")
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

/// Baca frame `rel` dari dalam `dir`. Path harus relatif, tidak boleh keluar dari
/// folder (juga lewat symlink), dan isinya harus gambar JPEG, PNG atau WebP.
fn read_frame(dir: &Path, rel: &str) -> Result<(&'static str, Vec<u8>)> {
    let p = Path::new(rel);
    if rel.is_empty() || !p.components().all(|c| matches!(c, Component::Normal(_))) {
        return Err(Error::InvalidOption(format!(
            "path frame harus relatif di dalam folder timeline: {rel}"
        )));
    }
    let full = dir.join(p);
    if !full.is_file() {
        return Err(Error::NotFound(full));
    }
    let root = dir.canonicalize()?;
    let real = full.canonicalize()?;
    if !real.starts_with(&root) {
        return Err(Error::InvalidOption(format!(
            "frame {rel} menunjuk ke luar folder timeline"
        )));
    }
    let bytes = std::fs::read(&real)?;
    let media_type = sniff_media_type(&bytes).ok_or_else(|| {
        Error::InvalidOption(format!("frame {rel} bukan gambar JPEG, PNG atau WebP"))
    })?;
    Ok((media_type, bytes))
}

/// Susun badan JSON `POST /v1/messages`: teks dan gambar diselang-seling sesuai urutan waktu.
pub fn build_claude_request(
    timeline: &Timeline,
    dir: &Path,
    opts: &PackOptions,
) -> Result<(Value, PackStats)> {
    validate(opts)?;
    let total_frames: usize = timeline.segments.iter().map(|s| s.frames.len()).sum();
    let keep = select_evenly(total_frames, opts.max_images);
    let mut choice = vec![Choice::Drop; total_frames];
    for i in &keep {
        choice[*i] = Choice::Native;
    }
    let (body, mut stats) = assemble(
        timeline,
        dir,
        opts,
        &choice,
        false,
        &TextChoice::all(timeline),
    )?;
    stats.images_dropped = total_frames - keep.len();
    Ok((body, stats))
}

fn validate(opts: &PackOptions) -> Result<()> {
    if opts.model.trim().is_empty() {
        return Err(Error::InvalidOption("--model wajib diisi".into()));
    }
    if opts.prompt.trim().is_empty() {
        return Err(Error::InvalidOption("prompt tidak boleh kosong".into()));
    }
    if opts.max_tokens == 0 {
        return Err(Error::InvalidOption("max_tokens harus lebih dari 0".into()));
    }
    Ok(())
}

/// Nasib satu frame di payload (indeks frame berurutan di seluruh timeline).
#[derive(Debug, Clone, Copy, PartialEq)]
enum Choice {
    Drop,
    Native,
    /// Dikecilkan ke ukuran ini.
    Resize(u32, u32),
}

/// Kecilkan gambar ke `w`x`h` dan simpan ulang sebagai JPEG.
fn resize_jpeg(bytes: &[u8], w: u32, h: u32) -> Result<Vec<u8>> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| Error::Parse(format!("gagal membaca frame untuk dikecilkan: {e}")))?;
    let small = img
        .resize_exact(w, h, image::imageops::FilterType::Triangle)
        .to_rgb8();
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 85)
        .encode_image(&small)
        .map_err(|e| Error::Parse(format!("gagal menyimpan frame yang dikecilkan: {e}")))?;
    Ok(out)
}

/// Teks Fase 3 yang ikut payload: tambahan pembuka (pembicara, teks yang
/// selalu tampil), baris Kamera/Gerak objek/Pembicara per segmen, dan baris
/// teks layar per segmen. Teks Fase 1 (rentang, transkrip) selalu ikut.
#[derive(Debug, Clone)]
struct TextChoice {
    intro: bool,
    notes: Vec<bool>,
    screen: Vec<Vec<bool>>,
}

/// Satu bagian teks Fase 3 yang bisa dibuang pemangkas.
#[derive(Debug, Clone, Copy)]
enum Extra {
    Intro,
    Notes(usize),
    Screen(usize, usize),
}

impl TextChoice {
    fn none(tl: &Timeline) -> Self {
        Self {
            intro: false,
            notes: vec![false; tl.segments.len()],
            screen: tl
                .segments
                .iter()
                .map(|s| vec![false; s.on_screen_text.len()])
                .collect(),
        }
    }

    fn all(tl: &Timeline) -> Self {
        let mut c = Self::none(tl);
        for e in extras(tl) {
            c.add(e);
        }
        c
    }

    fn add(&mut self, e: Extra) {
        match e {
            Extra::Intro => self.intro = true,
            Extra::Notes(i) => self.notes[i] = true,
            Extra::Screen(i, k) => self.screen[i][k] = true,
        }
    }

    fn any(&self) -> bool {
        self.intro || self.notes.iter().any(|b| *b) || self.screen.iter().flatten().any(|b| *b)
    }
}

/// Bagian teks Fase 3 yang ada, berurutan prioritas: pembuka, catatan
/// gerak/pembicara per segmen, lalu teks layar tersebar merata dalam waktu.
fn extras(tl: &Timeline) -> Vec<Extra> {
    let mut out = Vec::new();
    if !tl.speakers.is_empty() || !tl.media.persistent_text.is_empty() {
        out.push(Extra::Intro);
    }
    for (i, s) in tl.segments.iter().enumerate() {
        if s.camera.is_some() || s.objects_motion.is_some() || !s.speakers.is_empty() {
            out.push(Extra::Notes(i));
        }
    }
    // Baris teks layar per frame (segmen, waktu), dalam urutan bacanya.
    let mut frames: Vec<(usize, f64, Vec<usize>)> = Vec::new();
    for (i, s) in tl.segments.iter().enumerate() {
        for (k, t) in s.on_screen_text.iter().enumerate() {
            match frames.last_mut() {
                Some(f) if f.0 == i && f.1 == t.t_s => f.2.push(k),
                _ => frames.push((i, t.t_s, vec![k])),
            }
        }
    }
    // Frame tersebar dalam waktu (yang terpencil dulu); dari tiap frame potongan
    // SCREEN_LINE_CHUNK baris teratas dulu (perintah dan keluarannya
    // bersebelahan), lalu potongan berikutnya, dan seterusnya.
    let spread = crate::budget::time_spread_order(&frames.iter().map(|f| f.1).collect::<Vec<_>>());
    let depth = frames.iter().map(|f| f.2.len()).max().unwrap_or(0);
    for chunk in (0..depth).step_by(SCREEN_LINE_CHUNK) {
        for &j in &spread {
            for &k in frames[j].2.iter().skip(chunk).take(SCREEN_LINE_CHUNK) {
                out.push(Extra::Screen(frames[j].0, k));
            }
        }
    }
    out
}

/// Rakit payload: `choice[i]` menentukan frame ke-i; `clean` membersihkan transkrip.
fn assemble(
    timeline: &Timeline,
    dir: &Path,
    opts: &PackOptions,
    choice: &[Choice],
    clean: bool,
    text: &TextChoice,
) -> Result<(Value, PackStats)> {
    let mut stats = PackStats::default();
    let mut text_chars = 0usize;
    let mut content: Vec<Value> = Vec::new();
    let mut push_text = |content: &mut Vec<Value>, t: String| {
        text_chars += t.chars().count();
        content.push(json!({"type": "text", "text": t}));
    };

    let m = &timeline.media;
    let order = if text.any() {
        "lalu catatan gerak kamera, gerak objek dan pembicara bila ada, lalu frame \
         kuncinya, lalu teks layar dan transkripnya bila ada"
    } else {
        "lalu frame kuncinya, lalu transkripnya bila ada"
    };
    let mut intro = format!(
        "Video: {}, durasi {:.3} s, {}x{} piksel, {} segmen. Setiap segmen diawali \
         rentang waktunya (detik dari awal video), {order}. Sebut waktu dalam detik \
         saat menjawab.",
        m.file,
        m.duration_s,
        m.width,
        m.height,
        timeline.segments.len()
    );
    if text.intro && !timeline.speakers.is_empty() {
        let list: Vec<String> = timeline
            .speakers
            .iter()
            .map(|sp| format!("{} ({:.1} s bicara)", sp.id, sp.speech_s))
            .collect();
        intro.push_str(&format!(" Pembicara terdeteksi: {}.", list.join(", ")));
    }
    if text.intro && !m.persistent_text.is_empty() {
        intro.push_str(&format!(
            " Teks yang tampil hampir sepanjang video: {}.",
            m.persistent_text.join("; ")
        ));
    }
    push_text(&mut content, intro);

    let mut frame_index = 0usize;
    let mut chunk: Option<u64> = None;
    for (si, seg) in timeline.segments.iter().enumerate() {
        if let Some(len) = opts.chunk_s.filter(|l| *l > 0.0) {
            let k = (seg.start_s / len).floor().max(0.0) as u64;
            if chunk != Some(k) {
                chunk = Some(k);
                let end = (len * (k + 1) as f64).min(m.duration_s);
                push_text(
                    &mut content,
                    format!(
                        "=== Potongan {}: {:.0} s sampai {:.0} s ===",
                        k + 1,
                        len * k as f64,
                        end
                    ),
                );
            }
        }
        let mut header = format!(
            "[{:.3} s sampai {:.3} s] segmen {}, shot {}",
            seg.start_s, seg.end_s, seg.id, seg.shot_id
        );
        let notes = text.notes.get(si).copied().unwrap_or(false);
        if let Some(c) = seg.camera.as_ref().filter(|_| notes) {
            header.push_str(&format!("\nKamera: {c}"));
        }
        if let Some(o) = seg.objects_motion.as_ref().filter(|_| notes) {
            header.push_str(&format!("\nGerak objek: {o}"));
        }
        if notes && !seg.speakers.is_empty() {
            header.push_str(&format!("\nPembicara: {}", seg.speakers.join(", ")));
        }
        push_text(&mut content, header);
        for frame in &seg.frames {
            let c = choice.get(frame_index).copied().unwrap_or(Choice::Drop);
            frame_index += 1;
            let (media_type, bytes, w, h) = match c {
                Choice::Drop => continue,
                Choice::Native => {
                    let (mt, b) = read_frame(dir, &frame.path)?;
                    (mt, b, frame.w, frame.h)
                }
                Choice::Resize(w, h) => {
                    let (_, b) = read_frame(dir, &frame.path)?;
                    stats.images_downscaled += 1;
                    ("image/jpeg", resize_jpeg(&b, w, h)?, w, h)
                }
            };
            let data = base64::engine::general_purpose::STANDARD.encode(bytes);
            content.push(json!({
                "type": "image",
                "source": {"type": "base64", "media_type": media_type, "data": data}
            }));
            stats.images += 1;
            stats.image_tokens_est += opts.target.image_tokens(w, h);
        }
        let keep = text.screen.get(si);
        let lines: Vec<String> = seg
            .on_screen_text
            .iter()
            .enumerate()
            .filter(|(k, _)| keep.and_then(|v| v.get(*k)).copied().unwrap_or(false))
            .map(|(_, t)| format!("[{:.3} s] {}", t.t_s, t.text))
            .collect();
        if !lines.is_empty() {
            push_text(&mut content, format!("Teks layar:\n{}", lines.join("\n")));
        }
        if !seg.transcript.is_empty() {
            let lines: Vec<String> = seg
                .transcript
                .iter()
                .filter_map(|t| {
                    let text = if clean {
                        crate::budget::clean_transcript(&t.text)
                    } else {
                        t.text.clone()
                    };
                    if clean && text.is_empty() {
                        return None;
                    }
                    let who = t
                        .speaker
                        .as_deref()
                        .map(|s| format!("{s}: "))
                        .unwrap_or_default();
                    Some(format!(
                        "[{:.3} s sampai {:.3} s] {who}{text}",
                        t.start_s, t.end_s
                    ))
                })
                .collect();
            if !lines.is_empty() {
                push_text(&mut content, format!("Transkrip:\n{}", lines.join("\n")));
            }
        }
    }
    push_text(&mut content, opts.prompt.clone());
    stats.text_tokens_est = text_chars.div_ceil(4) as u64;
    if m.duration_s > 0.0 {
        stats.tokens_per_min =
            (stats.image_tokens_est + stats.text_tokens_est) as f64 * 60.0 / m.duration_s;
    }

    let body = match opts.target {
        Target::Claude => json!({
            "model": opts.model,
            "max_tokens": opts.max_tokens,
            "messages": [{"role": "user", "content": content}],
        }),
        Target::Gemini => gemini_body(&content, opts, None),
    };
    Ok((body, stats))
}

/// Bagian anggaran yang disisihkan untuk prompt dan jawaban.
pub const BUDGET_RESERVE: f64 = 0.10;

/// Baris teks layar dari satu frame masuk berkelompok sebanyak ini.
pub const SCREEN_LINE_CHUNK: usize = 3;

/// Frame `screen_recording` tidak dikecilkan di bawah sisi panjang ini.
pub const SCREEN_MIN_SIDE: u32 = 768;

/// Frame dalam urutan timeline, dengan prioritas dan ukuran turunannya.
struct FrameItem {
    t_s: f64,
    priority: u8,
    /// Ukuran terbesar yang boleh dikirim (ukuran file, atau dibatasi `max_long_side`).
    native: (u32, u32),
    /// `native` lebih kecil dari file, jadi harus dikecilkan.
    resize_native: bool,
    smaller: Option<(u32, u32)>,
}

impl FrameItem {
    fn native_choice(&self) -> Choice {
        if self.resize_native {
            Choice::Resize(self.native.0, self.native.1)
        } else {
            Choice::Native
        }
    }
}

fn frame_items(timeline: &Timeline, target: Target, cap: Option<u32>) -> Vec<FrameItem> {
    use crate::budget::next_tier;
    use crate::profile::Profile;
    use crate::sampler::reason_priority;
    let mut items = Vec::new();
    let mut seen_shots = std::collections::HashSet::new();
    for seg in &timeline.segments {
        let screen = seg.profile == Some(Profile::ScreenRecording);
        for (k, f) in seg.frames.iter().enumerate() {
            // Frame pertama tiap shot setara awal_shot: setiap shot terlihat
            // dulu sebelum frame tambahan shot lain (shot pendek hanya punya
            // frame tengah_shot).
            let mut priority = reason_priority(&f.reason);
            if k == 0 && seen_shots.insert(seg.shot_id) {
                priority = priority.max(reason_priority("awal_shot"));
            }
            // Rekaman layar langsung ke SCREEN_MIN_SIDE (teksnya ikut sebagai
            // baris OCR); lainnya turun satu tingkat.
            let (nw, nh) = match cap {
                Some(c) if f.w.max(f.h) > c => crate::frames::target_dims(f.w, f.h, c),
                _ => (f.w, f.h),
            };
            let long = nw.max(nh);
            let tier = if screen {
                (long > SCREEN_MIN_SIDE).then_some(SCREEN_MIN_SIDE)
            } else {
                next_tier(long)
            };
            // Mengecilkan hanya bila biayanya turun (gambar Gemini di bawah
            // satu petak tetap 258 token).
            let smaller = tier
                .map(|t| crate::frames::target_dims(f.w, f.h, t))
                .filter(|&(w, h)| target.image_tokens(w, h) < target.image_tokens(nw, nh));
            items.push(FrameItem {
                t_s: f.t_s,
                priority,
                native: (nw, nh),
                resize_native: (nw, nh) != (f.w, f.h),
                smaller,
            });
        }
    }
    items
}

/// Urutan masuk frame menurut prioritas.
fn frame_order(items: &[FrameItem]) -> Vec<usize> {
    crate::budget::priority_order(
        &items
            .iter()
            .map(|i| (i.t_s, i.priority))
            .collect::<Vec<_>>(),
    )
}

/// Biaya frame pertama dalam urutan prioritas pada ukuran terkecilnya: frame
/// ini selalu disisakan tempat sebelum teks Fase 3 yang opsional.
fn floor_frame_cost(
    items: &[FrameItem],
    order: &[usize],
    max_images: usize,
    target: Target,
) -> u64 {
    match order.first() {
        Some(&i) if max_images > 0 => {
            let (w, h) = items[i].smaller.unwrap_or(items[i].native);
            target.image_tokens(w, h)
        }
        _ => 0,
    }
}

/// Perkiraan token teks dengan pilihan teks Fase 3 tertentu (tanpa gambar).
fn text_tokens(
    timeline: &Timeline,
    opts: &PackOptions,
    clean: bool,
    text: &TextChoice,
) -> Result<u64> {
    let none = vec![Choice::Drop; timeline.segments.iter().map(|s| s.frames.len()).sum()];
    // Tanpa gambar, rakitan tidak membaca file frame, jadi folder tidak dipakai.
    assemble(timeline, Path::new("."), opts, &none, clean, text).map(|(_, st)| st.text_tokens_est)
}

/// Anggaran bawaan untuk timeline adaptive: biaya payload Fase 1 untuk video
/// yang sama, yaitu teks Fase 1 (tanpa pembersihan, tanpa bidang Fase 3)
/// ditambah satu frame per segmen pada sisi panjang 768 px (bawaan Fase 1),
/// lalu ditambah cadangan [`BUDGET_RESERVE`]. Teks Fase 3 (gerak, pembicara,
/// teks layar) masuk dari anggaran ini, bukan ditambahkan di atasnya. Paling
/// sedikit cukup untuk teks Fase 1 dan satu frame berprioritas tertinggi.
pub fn phase1_equivalent_budget(timeline: &Timeline, opts: &PackOptions) -> u64 {
    let none = TextChoice::none(timeline);
    let text = text_tokens(timeline, opts, false, &none).unwrap_or(0);
    let m = &timeline.media;
    let (w, h) = crate::frames::target_dims(m.width, m.height, crate::frames::DEFAULT_LONG_SIDE);
    // Segmen yang dibuka dissolve tidak ada di Fase 1 (yang hanya memakai scdet).
    let phase1_segments = timeline
        .segments
        .iter()
        .filter(|s| s.transition.is_none())
        .count()
        .max(1);
    let images = opts.target.image_tokens(w, h) * phase1_segments as u64;
    let phase1 = ((text + images) as f64 / (1.0 - BUDGET_RESERVE)).ceil() as u64;
    let items = frame_items(timeline, opts.target, None);
    let floor = floor_frame_cost(&items, &frame_order(&items), opts.max_images, opts.target);
    let clean = text_tokens(timeline, opts, true, &none).unwrap_or(text);
    let minimum = ((clean + floor) as f64 / (1.0 - BUDGET_RESERVE)).ceil() as u64;
    phase1.max(minimum)
}

/// Seperti [`build_claude_request`], tetapi dipangkas agar perkiraan token
/// masuk `budget_tokens` (dikurangi [`BUDGET_RESERVE`]). Urutan masuk:
/// teks Fase 1 (transkrip dibersihkan dari kata pengisi), tempat untuk satu
/// frame berprioritas tertinggi, teks Fase 3 (pembuka, catatan gerak dan
/// pembicara per segmen, lalu teks layar tersebar merata), lalu frame
/// menurut prioritas alasannya. Bila tidak semua frame muat, resolusi
/// diturunkan satu tingkat sebelum frame dibuang; `screen_recording` paling kecil
/// [`SCREEN_MIN_SIDE`].
pub fn build_claude_request_budget(
    timeline: &Timeline,
    dir: &Path,
    opts: &PackOptions,
    budget_tokens: u64,
) -> Result<(Value, PackStats)> {
    validate(opts)?;
    let available = (budget_tokens as f64 * (1.0 - BUDGET_RESERVE)).floor() as u64;
    let items = frame_items(timeline, opts.target, opts.max_long_side);
    let order = frame_order(&items);

    // Teks Fase 1 dulu: wajib.
    let base = text_tokens(timeline, opts, true, &TextChoice::none(timeline))?;
    if base > available {
        return Err(Error::InvalidOption(format!(
            "anggaran {budget_tokens} token terlalu kecil: teks saja sekitar {base} token, \
             ditambah cadangan {:.0}% untuk prompt dan jawaban; naikkan sampai minimal {} token",
            BUDGET_RESERVE * 100.0,
            (base as f64 / (1.0 - BUDGET_RESERVE)).ceil() as u64
        )));
    }

    // Teks Fase 3: awalan terpanjang dari urutan prioritas yang masih
    // menyisakan tempat untuk satu frame (biaya teks naik monoton).
    let extras = extras(timeline);
    let floor = floor_frame_cost(&items, &order, opts.max_images, opts.target);
    let prefix = |k: usize| {
        let mut c = TextChoice::none(timeline);
        for e in &extras[..k] {
            c.add(*e);
        }
        c
    };
    let fits = |k: usize| -> Result<bool> {
        Ok(text_tokens(timeline, opts, true, &prefix(k))? + floor <= available)
    };
    let (mut lo, mut hi) = (0usize, extras.len());
    if !fits(0)? {
        hi = 0;
    }
    while lo < hi {
        let midk = (lo + hi).div_ceil(2);
        if fits(midk)? {
            lo = midk;
        } else {
            hi = midk - 1;
        }
    }
    let text_choice = prefix(lo);
    let text = text_tokens(timeline, opts, true, &text_choice)?;
    let room = available.saturating_sub(text);

    let fill = |downscale: bool| -> (Vec<Choice>, usize) {
        let mut choice = vec![Choice::Drop; items.len()];
        let mut used = 0u64;
        let mut count = 0usize;
        for &i in &order {
            if count >= opts.max_images {
                break;
            }
            let (c, (w, h)) = match (downscale, items[i].smaller) {
                (true, Some(d)) => (Choice::Resize(d.0, d.1), d),
                _ => (items[i].native_choice(), items[i].native),
            };
            let cost = opts.target.image_tokens(w, h);
            if used + cost <= room {
                used += cost;
                count += 1;
                choice[i] = c;
            }
        }
        (choice, count)
    };
    let small_or_native = |i: usize| match items[i].smaller {
        Some(d) => (Choice::Resize(d.0, d.1), d),
        None => (items[i].native_choice(), items[i].native),
    };
    // Semua kandidat (paling banyak max_images) muat bila frame berprioritas
    // terendah dikecilkan dulu satu per satu?
    let candidates: Vec<usize> = order.iter().copied().take(opts.max_images).collect();
    let mut choice = vec![Choice::Drop; items.len()];
    let mut total: u64 = 0;
    for &i in &candidates {
        choice[i] = items[i].native_choice();
        total += opts
            .target
            .image_tokens(items[i].native.0, items[i].native.1);
    }
    for &i in candidates.iter().rev() {
        if total <= room {
            break;
        }
        if items[i].smaller.is_some() {
            let (c, (w, h)) = small_or_native(i);
            total -= opts
                .target
                .image_tokens(items[i].native.0, items[i].native.1);
            total += opts.target.image_tokens(w, h);
            choice[i] = c;
        }
    }
    let choice = if total <= room {
        choice
    } else {
        // Tetap tidak muat: buang frame berprioritas terendah, dengan ukuran
        // yang memuat lebih banyak frame.
        let (native, n_native) = fill(false);
        let (smaller, n_smaller) = fill(true);
        if n_smaller > n_native {
            smaller
        } else {
            native
        }
    };
    let kept = choice.iter().filter(|c| **c != Choice::Drop).count();
    let (body, mut stats) = assemble(timeline, dir, opts, &choice, true, &text_choice)?;
    stats.images_dropped = items.len() - kept;
    stats.budget_tokens = Some(budget_tokens);
    stats.text_lines_dropped = extras.len() - lo;
    Ok((body, stats))
}

/// Badan Gemini `generateContent` dari blok konten bergaya Claude: teks
/// menjadi `text`, gambar base64 menjadi `inline_data`. `video` (bila ada)
/// menjadi bagian `file_data` pertama.
fn gemini_body(content: &[Value], opts: &PackOptions, video: Option<(&VideoRef, bool)>) -> Value {
    let mut parts: Vec<Value> = Vec::with_capacity(content.len() + 1);
    if let Some((v, _)) = video {
        parts.push(json!({"file_data": {"mime_type": v.mime_type, "file_uri": v.uri}}));
    }
    for block in content {
        if block["type"] == "image" {
            parts.push(json!({"inline_data": {
                "mime_type": block["source"]["media_type"],
                "data": block["source"]["data"],
            }}));
        } else {
            parts.push(json!({"text": block["text"]}));
        }
    }
    let mut config = json!({"maxOutputTokens": opts.max_tokens});
    if let Some((_, true)) = video {
        config["mediaResolution"] = json!("MEDIA_RESOLUTION_LOW");
    }
    json!({
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": config,
    })
}

/// File video yang sudah diunggah ke Gemini Files API (atau URI lain yang
/// diterima Gemini), untuk [`build_gemini_video_request`].
#[derive(Debug, Clone, PartialEq)]
pub struct VideoRef {
    pub uri: String,
    pub mime_type: String,
}

/// Gemini dengan video langsung: bagian `file_data` berisi video, lalu teks
/// timeline (transkrip, gerak, pembicara, teks layar) tanpa frame, karena
/// Gemini melihat videonya sendiri (sekitar 1 frame per detik). Token video
/// diperkirakan 263 per detik (66 dengan `low_res`) ditambah 32 per detik
/// audio, dan dilaporkan sebagai token gambar.
pub fn build_gemini_video_request(
    timeline: &Timeline,
    opts: &PackOptions,
    video: &VideoRef,
    low_res: bool,
) -> Result<(Value, PackStats)> {
    validate(opts)?;
    if opts.target != Target::Gemini {
        return Err(Error::InvalidOption(
            "video langsung hanya untuk target gemini".into(),
        ));
    }
    if video.uri.trim().is_empty() {
        return Err(Error::InvalidOption("URI video kosong".into()));
    }
    let frames: usize = timeline.segments.iter().map(|s| s.frames.len()).sum();
    let none = vec![Choice::Drop; frames];
    let (claude, mut stats) = assemble(
        timeline,
        Path::new("."),
        &PackOptions {
            target: Target::Claude,
            ..opts.clone()
        },
        &none,
        true,
        &TextChoice::all(timeline),
    )?;
    let mut content = claude["messages"][0]["content"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    content.insert(
        0,
        json!({"type": "text", "text": "File video terlampir. Teks berikut adalah timeline \
            hasil analisis bridge (transkrip bercap waktu, gerak kamera dan objek, \
            pembicara, teks layar) untuk melengkapi videonya; frame kunci tidak \
            dikirim terpisah."}),
    );
    let m = &timeline.media;
    let secs = m.duration_s.max(0.0).ceil() as u64;
    let per_s = if low_res {
        GEMINI_VIDEO_LOW_TOKENS_PER_S
    } else {
        GEMINI_VIDEO_TOKENS_PER_S
    } + if m.audio_tracks > 0 {
        GEMINI_AUDIO_TOKENS_PER_S
    } else {
        0
    };
    stats.images_dropped = frames;
    stats.image_tokens_est = secs * per_s;
    stats.text_tokens_est += content[0]["text"]
        .as_str()
        .unwrap_or("")
        .chars()
        .count()
        .div_ceil(4) as u64;
    if m.duration_s > 0.0 {
        stats.tokens_per_min =
            (stats.image_tokens_est + stats.text_tokens_est) as f64 * 60.0 / m.duration_s;
    }
    Ok((gemini_body(&content, opts, Some((video, low_res))), stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::Profile;
    use crate::timeline::{FrameRef, MediaSection, SCHEMA_VERSION, Segment};
    use crate::transcribe::TranscriptSegment;

    /// Timeline 4 segmen dari satu shot, dengan frame JPEG asli `w`x`h` berwarna beda.
    fn budget_timeline(dir: &Path, w: u32, h: u32, profile: Profile) -> Timeline {
        std::fs::create_dir_all(dir.join("frames")).unwrap();
        let reasons = [
            "awal_shot",
            "interval_1s",
            "perubahan_visual",
            "interval_1s",
        ];
        let mut segments = Vec::new();
        for (i, reason) in reasons.iter().enumerate() {
            let rel = format!("frames/{i:06}_00.jpg");
            let img = image::RgbImage::from_pixel(w, h, image::Rgb([40 * i as u8, 90, 200]));
            img.save(dir.join(&rel)).unwrap();
            segments.push(Segment {
                id: i as u32,
                start_s: 2.0 * i as f64,
                end_s: 2.0 * (i + 1) as f64,
                shot_id: 0,
                profile: Some(profile),
                frames: vec![FrameRef {
                    t_s: 2.0 * i as f64 + 0.5,
                    path: rel,
                    w,
                    h,
                    reason: reason.to_string(),
                }],
                transcript: if i == 1 {
                    vec![TranscriptSegment {
                        start_s: 2.2,
                        end_s: 3.0,
                        speaker: None,
                        text: "eh saya saya suka sungai".into(),
                    }]
                } else {
                    vec![]
                },
                ..Default::default()
            });
        }
        Timeline {
            version: "0.2".into(),
            media: MediaSection {
                file: "uji.mp4".into(),
                sha256: "00".into(),
                duration_s: 8.0,
                width: w,
                height: h,
                audio_tracks: 1,
                ..Default::default()
            },
            speakers: Vec::new(),
            segments,
        }
    }

    fn image_dims(body: &Value) -> Vec<(u32, u32)> {
        body["messages"][0]["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|b| b["type"] == "image")
            .map(|b| {
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(b["source"]["data"].as_str().unwrap())
                    .unwrap();
                let img = image::load_from_memory(&bytes).unwrap();
                (img.width(), img.height())
            })
            .collect()
    }

    /// Token teks payload ini (anggaran besar, jadi tidak ada yang dipangkas).
    fn text_tokens(tl: &Timeline, dir: &Path) -> u64 {
        build_claude_request_budget(tl, dir, &opts(100), 10_000_000)
            .unwrap()
            .1
            .text_tokens_est
    }

    fn budget_for(content_tokens: u64) -> u64 {
        (content_tokens as f64 / (1.0 - BUDGET_RESERVE)).ceil() as u64
    }

    #[test]
    fn budget_keeps_highest_priority_frames() {
        let dir = tempfile::tempdir().unwrap();
        // 512 px tidak bisa diturunkan lagi, jadi frame harus dibuang.
        let tl = budget_timeline(dir.path(), 512, 288, Profile::Cinematic);
        let text = text_tokens(&tl, dir.path());
        let budget = budget_for(text + 2 * 209 + 50);
        let (body, stats) =
            build_claude_request_budget(&tl, dir.path(), &opts(100), budget).unwrap();
        assert_eq!(stats.images, 2);
        assert_eq!(stats.images_dropped, 2);
        assert_eq!(stats.images_downscaled, 0);
        assert_eq!(stats.budget_tokens, Some(budget));
        assert!(stats.image_tokens_est + stats.text_tokens_est <= (budget as f64 * 0.9) as u64);
        // Yang tersisa: awal_shot (segmen 0) dan perubahan_visual (segmen 2).
        assert_eq!(
            kinds(&body),
            [
                "text", "text", "image", "text", "text", "text", "image", "text", "text"
            ]
        );
    }

    #[test]
    fn first_frame_of_every_shot_comes_before_extra_frames_of_others() {
        // Iklan Chrome asli: shot terakhir (pendek, sesudah dissolve) hanya
        // punya frame tengah_shot dan dulu kalah dari frame tambahan shot lain,
        // sehingga isi shot itu (orang di hammock) tidak terlihat sama sekali.
        let dir = tempfile::tempdir().unwrap();
        let mut tl = budget_timeline(dir.path(), 512, 288, Profile::Cinematic);
        tl.segments[3].shot_id = 1;
        tl.segments[3].frames[0].reason = "tengah_shot".into();
        let text = text_tokens(&tl, dir.path());
        let budget = budget_for(text + 2 * 209 + 50);
        let (body, stats) =
            build_claude_request_budget(&tl, dir.path(), &opts(100), budget).unwrap();
        assert_eq!(stats.images, 2);
        // Tersisa: awal_shot (segmen 0) dan satu-satunya frame shot 1 (segmen 3).
        assert_eq!(
            kinds(&body),
            [
                "text", "text", "image", "text", "text", "text", "text", "image", "text"
            ]
        );
    }

    #[test]
    fn downscale_before_drop() {
        let dir = tempfile::tempdir().unwrap();
        let tl = budget_timeline(dir.path(), 768, 432, Profile::Cinematic);
        let text = text_tokens(&tl, dir.path());
        // Muat 4 frame 512 px (209 token), tetapi tidak 4 frame 768 px (448 token).
        let budget = budget_for(text + 4 * 209 + 50);
        let (body, stats) =
            build_claude_request_budget(&tl, dir.path(), &opts(100), budget).unwrap();
        assert_eq!(stats.images, 4);
        assert_eq!(stats.images_downscaled, 4);
        assert_eq!(stats.image_tokens_est, 4 * 209);
        assert_eq!(image_dims(&body), vec![(512, 288); 4]);
    }

    #[test]
    fn segments_after_a_dissolve_do_not_raise_the_default_budget() {
        // Fase 1 tidak mendeteksi dissolve, jadi segmen yang dibuka dissolve
        // tidak ada di payload Fase 1 dan tidak menambah anggaran setaranya.
        let dir = tempfile::tempdir().unwrap();
        let mut tl = budget_timeline(dir.path(), 768, 432, Profile::Cinematic);
        let (_, old) = build_claude_request(&tl, dir.path(), &opts(0)).unwrap();
        tl.segments[1].transition = Some("dissolve".into());
        tl.segments[3].transition = Some("dissolve".into());
        let want = budget_for(old.text_tokens_est + 2 * 448);
        assert_eq!(phase1_equivalent_budget(&tl, &opts(100)), want);
    }

    #[test]
    fn phase1_equivalent_budget_is_text_plus_one_768_frame_per_segment() {
        let dir = tempfile::tempdir().unwrap();
        let tl = budget_timeline(dir.path(), 768, 432, Profile::Cinematic);
        // Teks Fase 1 (transkrip apa adanya) dari pembangun lama tanpa gambar.
        let (_, old) = build_claude_request(&tl, dir.path(), &opts(0)).unwrap();
        let want = budget_for(old.text_tokens_est + 4 * 448);
        assert_eq!(phase1_equivalent_budget(&tl, &opts(100)), want);
    }

    #[test]
    fn default_budget_never_costs_more_than_phase1() {
        let dir = tempfile::tempdir().unwrap();
        let mut tl = budget_timeline(dir.path(), 768, 432, Profile::Action);
        // Mode adaptive: tiga frame tambahan per segmen.
        for seg in &mut tl.segments {
            let base = seg.frames[0].clone();
            for k in 1..4 {
                let mut f = base.clone();
                f.t_s += 0.4 * k as f64;
                f.reason = "interval_1s".into();
                seg.frames.push(f);
            }
        }
        let phase1_cost = {
            let (_, old) = build_claude_request(&tl, dir.path(), &opts(0)).unwrap();
            old.text_tokens_est + 4 * 448
        };
        let budget = phase1_equivalent_budget(&tl, &opts(100));
        let (_, stats) = build_claude_request_budget(&tl, dir.path(), &opts(100), budget).unwrap();
        assert!(
            stats.image_tokens_est + stats.text_tokens_est <= phase1_cost,
            "{stats:?}"
        );
        // Lebih banyak frame dari Fase 1 karena sebagian dikecilkan.
        assert!(stats.images > 4, "{stats:?}");
    }

    #[test]
    fn lowest_priority_frames_are_downscaled_first() {
        let dir = tempfile::tempdir().unwrap();
        let tl = budget_timeline(dir.path(), 768, 432, Profile::Cinematic);
        let text = text_tokens(&tl, dir.path());
        // Muat 2 frame 768 px + 2 frame 512 px: awal_shot (segmen 0) dan
        // perubahan_visual (segmen 2) tetap tajam, dua interval dikecilkan.
        let budget = budget_for(text + 2 * 448 + 2 * 209 + 20);
        let (body, stats) =
            build_claude_request_budget(&tl, dir.path(), &opts(100), budget).unwrap();
        assert_eq!((stats.images, stats.images_downscaled), (4, 2));
        assert_eq!(
            image_dims(&body),
            vec![(768, 432), (512, 288), (768, 432), (512, 288)]
        );
    }

    #[test]
    fn everything_fits_at_native_size_when_budget_allows() {
        let dir = tempfile::tempdir().unwrap();
        let tl = budget_timeline(dir.path(), 768, 432, Profile::Cinematic);
        let text = text_tokens(&tl, dir.path());
        let (body, stats) = build_claude_request_budget(
            &tl,
            dir.path(),
            &opts(100),
            budget_for(text + 4 * 448 + 10),
        )
        .unwrap();
        assert_eq!((stats.images, stats.images_downscaled), (4, 0));
        assert_eq!(image_dims(&body), vec![(768, 432); 4]);
        let expect = (stats.image_tokens_est + stats.text_tokens_est) as f64 * 60.0 / 8.0;
        assert!((stats.tokens_per_min - expect).abs() < 1e-6);
    }

    #[test]
    fn screen_recording_is_not_downscaled() {
        let dir = tempfile::tempdir().unwrap();
        let tl = budget_timeline(dir.path(), 768, 432, Profile::ScreenRecording);
        let text = text_tokens(&tl, dir.path());
        let budget = budget_for(text + 4 * 209 + 50);
        let (body, stats) =
            build_claude_request_budget(&tl, dir.path(), &opts(100), budget).unwrap();
        assert_eq!(stats.images_downscaled, 0);
        assert_eq!(stats.images, 1);
        assert_eq!(image_dims(&body), vec![(768, 432)]);
    }

    #[test]
    fn screen_recording_goes_down_to_768_but_not_below() {
        // Rekaman layar 1024 px yang satu frame aslinya saja melewati anggaran.
        // Pembaca buta masih membaca teks terminal asli pada frame 768 px
        // (versi cargo, daftar file), jadi 768 batas bawahnya.
        let dir = tempfile::tempdir().unwrap();
        let tl = budget_timeline(dir.path(), 1024, 576, Profile::ScreenRecording);
        let text = text_tokens(&tl, dir.path());
        let budget = budget_for(text + estimate_image_tokens(768, 432) + 50);
        let (body, stats) =
            build_claude_request_budget(&tl, dir.path(), &opts(100), budget).unwrap();
        assert_eq!(stats.images, 1);
        assert_eq!(image_dims(&body), vec![(768, 432)]);
    }

    #[test]
    fn screen_recording_1280_goes_straight_to_768() {
        // Frame layar 1280 px (bawaan profil): ukuran kecilnya 768, bukan 1024.
        let dir = tempfile::tempdir().unwrap();
        let tl = budget_timeline(dir.path(), 1280, 720, Profile::ScreenRecording);
        let text = text_tokens(&tl, dir.path());
        let budget = budget_for(text + estimate_image_tokens(768, 432) + 50);
        let (body, stats) =
            build_claude_request_budget(&tl, dir.path(), &opts(100), budget).unwrap();
        assert_eq!(stats.images, 1);
        assert_eq!(image_dims(&body), vec![(768, 432)]);
    }

    #[test]
    fn budget_mode_cleans_transcript() {
        let dir = tempfile::tempdir().unwrap();
        let tl = budget_timeline(dir.path(), 512, 288, Profile::Cinematic);
        let (body, _) =
            build_claude_request_budget(&tl, dir.path(), &opts(100), 10_000_000).unwrap();
        let all = serde_json::to_string(&body).unwrap();
        assert!(all.contains("saya suka sungai"), "{all}");
        assert!(!all.contains("eh saya"), "{all}");
    }

    #[test]
    fn budget_smaller_than_text_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let tl = budget_timeline(dir.path(), 512, 288, Profile::Cinematic);
        let err = build_claude_request_budget(&tl, dir.path(), &opts(100), 10).unwrap_err();
        match err {
            crate::Error::InvalidOption(m) => assert!(m.contains("token"), "{m}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn max_images_still_applies_under_budget() {
        let dir = tempfile::tempdir().unwrap();
        let tl = budget_timeline(dir.path(), 512, 288, Profile::Cinematic);
        let (_, stats) =
            build_claude_request_budget(&tl, dir.path(), &opts(3), 10_000_000).unwrap();
        assert_eq!((stats.images, stats.images_dropped), (3, 1));
    }

    #[test]
    fn image_tokens_use_28px_tiles() {
        assert_eq!(estimate_image_tokens(512, 288), 19 * 11);
        assert_eq!(estimate_image_tokens(768, 432), 28 * 16);
        assert_eq!(estimate_image_tokens(28, 28), 1);
        assert_eq!(estimate_image_tokens(29, 1), 2);
    }

    #[test]
    fn even_selection() {
        assert_eq!(select_evenly(3, 2), vec![0, 2]);
        assert_eq!(select_evenly(5, 3), vec![0, 2, 4]);
        assert_eq!(select_evenly(4, 10), vec![0, 1, 2, 3]);
        assert_eq!(select_evenly(4, 1), vec![0]);
        assert!(select_evenly(4, 0).is_empty());
        assert!(select_evenly(0, 3).is_empty());
    }

    fn timeline_with_frames(dir: &Path) -> Timeline {
        std::fs::create_dir_all(dir.join("frames")).unwrap();
        let mut segments = Vec::new();
        for i in 0..3u32 {
            let rel = format!("frames/{i:06}.jpg");
            std::fs::write(dir.join(&rel), [0xFF, 0xD8, 0xFF, i as u8]).unwrap();
            segments.push(Segment {
                id: i,
                start_s: 2.0 * i as f64,
                end_s: 2.0 * (i + 1) as f64,
                shot_id: i,
                frames: vec![FrameRef {
                    t_s: 2.0 * i as f64 + 1.0,
                    path: rel,
                    w: 56,
                    h: 28,
                    reason: "tengah_segmen".into(),
                }],
                transcript: if i == 1 {
                    vec![TranscriptSegment {
                        start_s: 2.5,
                        end_s: 3.5,
                        speaker: None,
                        text: "halo Bojonegoro".into(),
                    }]
                } else {
                    vec![]
                },
                ..Default::default()
            });
        }
        Timeline {
            version: SCHEMA_VERSION.into(),
            media: MediaSection {
                file: "uji.mp4".into(),
                sha256: "00".into(),
                duration_s: 6.0,
                fps: Some(25.0),
                vfr: false,
                width: 56,
                height: 28,
                rotation: 0,
                audio_tracks: 1,
                ..Default::default()
            },
            speakers: Vec::new(),
            segments,
        }
    }

    fn opts(max_images: usize) -> PackOptions {
        PackOptions {
            model: "model-uji".into(),
            prompt: "Apa yang terjadi?".into(),
            max_tokens: 4096,
            max_images,
            ..PackOptions::default()
        }
    }

    fn gemini(max_images: usize) -> PackOptions {
        PackOptions {
            target: Target::Gemini,
            ..opts(max_images)
        }
    }

    #[test]
    fn gemini_image_tokens_follow_the_tile_rule() {
        let g = Target::Gemini;
        assert_eq!(g.image_tokens(384, 384), 258);
        assert_eq!(g.image_tokens(100, 50), 258);
        assert_eq!(g.image_tokens(768, 432), 258);
        assert_eq!(g.image_tokens(1280, 720), 2 * 258);
        assert_eq!(g.image_tokens(1920, 1080), 6 * 258);
        assert_eq!(
            Target::Claude.image_tokens(768, 432),
            estimate_image_tokens(768, 432)
        );
        assert_eq!("gemini".parse::<Target>().unwrap(), Target::Gemini);
        assert!("gpt".parse::<Target>().is_err());
    }

    #[test]
    fn gemini_request_uses_contents_parts_and_inline_data() {
        let dir = tempfile::tempdir().unwrap();
        let tl = timeline_with_frames(dir.path());
        let (claude, cs) = build_claude_request(&tl, dir.path(), &opts(100)).unwrap();
        let (body, stats) = build_claude_request(&tl, dir.path(), &gemini(100)).unwrap();
        assert!(body.get("model").is_none() && body.get("messages").is_none());
        assert_eq!(body["generationConfig"]["maxOutputTokens"], 4096);
        assert_eq!(body["contents"][0]["role"], "user");
        let parts = body["contents"][0]["parts"].as_array().unwrap();
        let content = claude["messages"][0]["content"].as_array().unwrap();
        assert_eq!(parts.len(), content.len());
        for (p, c) in parts.iter().zip(content) {
            if c["type"] == "text" {
                assert_eq!(p["text"], c["text"]);
            } else {
                assert_eq!(p["inline_data"]["mime_type"], c["source"]["media_type"]);
                assert_eq!(p["inline_data"]["data"], c["source"]["data"]);
            }
        }
        assert_eq!(stats.images, cs.images);
        assert_eq!(stats.image_tokens_est, 258 * stats.images as u64);
    }

    #[test]
    fn gemini_budget_does_not_shrink_frames_when_it_saves_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let mut tl = timeline_with_frames(dir.path());
        // Frame 768x432: Claude akan mengecilkannya ke 512 px, Gemini tidak
        // (512 px tetap satu petak, 258 token).
        let img = image::RgbImage::from_pixel(768, 432, image::Rgb([90, 120, 30]));
        for seg in &mut tl.segments {
            for f in &mut seg.frames {
                img.save(dir.path().join(&f.path).with_extension("jpg"))
                    .unwrap();
                (f.w, f.h) = (768, 432);
            }
        }
        let items = frame_items(&tl, Target::Claude, None);
        assert!(items.iter().all(|i| i.smaller.is_some()));
        assert!(
            frame_items(&tl, Target::Gemini, None)
                .iter()
                .all(|i| i.smaller.is_none())
        );
        // Teks plus satu gambar Gemini: sisanya dibuang, tidak dikecilkan
        // (gambar kecil tetap 258 token).
        let text = super::text_tokens(&tl, &gemini(100), true, &TextChoice::none(&tl)).unwrap();
        let budget = ((text + 258 + 10) as f64 / (1.0 - BUDGET_RESERVE)).ceil() as u64;
        let (_, stats) =
            build_claude_request_budget(&tl, dir.path(), &gemini(100), budget).unwrap();
        assert_eq!(stats.images, 1);
        assert_eq!(stats.images_downscaled, 0);
    }

    #[test]
    fn gemini_video_request_sends_the_file_and_timeline_text_without_frames() {
        let dir = tempfile::tempdir().unwrap();
        let tl = timeline_with_frames(dir.path());
        let video = VideoRef {
            uri: "https://generativelanguage.googleapis.com/v1beta/files/abc".into(),
            mime_type: "video/mp4".into(),
        };
        let (body, stats) = build_gemini_video_request(&tl, &gemini(100), &video, false).unwrap();
        let parts = body["contents"][0]["parts"].as_array().unwrap();
        assert_eq!(parts[0]["file_data"]["file_uri"], video.uri.as_str());
        assert_eq!(parts[0]["file_data"]["mime_type"], "video/mp4");
        assert!(parts.iter().all(|p| p.get("inline_data").is_none()));
        assert_eq!(stats.images, 0);
        // 6 s video dengan audio: (263 + 32) token per detik.
        assert_eq!(stats.image_tokens_est, 6 * 295);
        assert!(body["generationConfig"].get("mediaResolution").is_none());
        let (low, ls) = build_gemini_video_request(&tl, &gemini(100), &video, true).unwrap();
        assert_eq!(
            low["generationConfig"]["mediaResolution"],
            "MEDIA_RESOLUTION_LOW"
        );
        assert_eq!(ls.image_tokens_est, 6 * (66 + 32));
        assert!(build_gemini_video_request(&tl, &opts(100), &video, false).is_err());
    }

    fn kinds(body: &Value) -> Vec<String> {
        body["messages"][0]["content"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b["type"].as_str().unwrap().to_string())
            .collect()
    }

    #[test]
    fn request_interleaves_text_and_images_in_time_order() {
        let dir = tempfile::tempdir().unwrap();
        let tl = timeline_with_frames(dir.path());
        let (body, stats) = build_claude_request(&tl, dir.path(), &opts(100)).unwrap();
        assert_eq!(body["model"], "model-uji");
        assert_eq!(body["max_tokens"], 4096);
        assert_eq!(body["messages"][0]["role"], "user");
        // pembuka, lalu per segmen: teks + gambar (+ transkrip), lalu prompt.
        assert_eq!(
            kinds(&body),
            [
                "text", "text", "image", "text", "image", "text", "text", "image", "text"
            ]
        );
        let content = body["messages"][0]["content"].as_array().unwrap();
        assert!(
            content[3].as_object().unwrap()["text"]
                .as_str()
                .unwrap()
                .contains("2.000 s")
        );
        assert!(
            content[5]["text"]
                .as_str()
                .unwrap()
                .contains("halo Bojonegoro")
        );
        assert_eq!(content[8]["text"], "Apa yang terjadi?");
        let img = &content[2]["source"];
        assert_eq!(img["type"], "base64");
        assert_eq!(img["media_type"], "image/jpeg");
        assert_eq!(img["data"], "/9j/AA=="); // base64 dari FF D8 FF 00
        assert_eq!(stats.images, 3);
        assert_eq!(stats.images_dropped, 0);
        assert_eq!(stats.image_tokens_est, 3 * 2);
        assert!(stats.text_tokens_est > 0);
    }

    fn texts(body: &Value) -> Vec<String> {
        body["messages"][0]["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|b| b["text"].as_str().map(str::to_string))
            .collect()
    }

    #[test]
    fn camera_text_is_in_the_segment_header() {
        let dir = tempfile::tempdir().unwrap();
        let mut tl = timeline_with_frames(dir.path());
        tl.segments[1].camera = Some("statis, lalu zoom in pelan".into());
        tl.segments[1].objects_motion = Some("ada objek bergerak di kanan frame".into());
        let (body, _) = build_claude_request(&tl, dir.path(), &opts(100)).unwrap();
        let t = texts(&body);
        let header = t.iter().find(|x| x.contains("segmen 1")).unwrap();
        assert!(
            header.ends_with("\nKamera: statis, lalu zoom in pelan\nGerak objek: ada objek bergerak di kanan frame"),
            "{header}"
        );
        // Segmen lain tanpa bidang gerak tidak mendapat baris kosong.
        let h0 = t.iter().find(|x| x.contains("segmen 0")).unwrap();
        assert!(!h0.contains("Kamera"), "{h0}");
    }

    #[test]
    fn screen_text_follows_the_frames_and_persistent_text_is_in_the_intro() {
        use crate::timeline::ScreenText;
        let dir = tempfile::tempdir().unwrap();
        let mut tl = timeline_with_frames(dir.path());
        tl.media.persistent_text = vec!["takaloka.in".into()];
        tl.segments[1].on_screen_text = vec![ScreenText {
            t_s: 3.0,
            text: "Narasumber: Ketua Komunitas".into(),
            bbox: [40, 900, 820, 980],
        }];
        let (body, _) = build_claude_request(&tl, dir.path(), &opts(100)).unwrap();
        let t = texts(&body);
        assert!(
            t[0].contains("Teks yang tampil hampir sepanjang video: takaloka.in."),
            "{}",
            t[0]
        );
        let i = t
            .iter()
            .position(|x| x.starts_with("Teks layar:"))
            .expect("blok teks layar");
        assert_eq!(t[i], "Teks layar:\n[3.000 s] Narasumber: Ketua Komunitas");
        // Setelah gambar segmen 1, sebelum transkripnya.
        assert!(t[i - 1].contains("segmen 1"), "{t:?}");
        assert!(t[i + 1].starts_with("Transkrip:"), "{t:?}");
        // Timeline tanpa teks layar tidak berubah.
        let plain = timeline_with_frames(dir.path());
        let (b2, _) = build_claude_request(&plain, dir.path(), &opts(100)).unwrap();
        assert!(!texts(&b2).iter().any(|x| x.contains("Teks")));
    }

    #[test]
    fn speakers_are_in_the_intro_and_segment_header() {
        use crate::timeline::SpeakerInfo;
        let dir = tempfile::tempdir().unwrap();
        let mut tl = timeline_with_frames(dir.path());
        tl.speakers = vec![
            SpeakerInfo {
                id: "S1".into(),
                speech_s: 5.25,
            },
            SpeakerInfo {
                id: "S2".into(),
                speech_s: 3.0,
            },
        ];
        tl.segments[1].speakers = vec!["S2".into(), "S1".into()];
        let (body, _) = build_claude_request(&tl, dir.path(), &opts(100)).unwrap();
        let t = texts(&body);
        assert!(
            t[0].contains("Pembicara terdeteksi: S1 (5.2 s bicara), S2 (3.0 s bicara)."),
            "{}",
            t[0]
        );
        let h1 = t.iter().find(|x| x.contains("segmen 1")).unwrap();
        assert!(h1.ends_with("\nPembicara: S2, S1"), "{h1}");
    }

    #[test]
    fn screen_lines_are_taken_top_down_from_every_frame() {
        // Terminal asli: puluhan baris terbaca di frame yang sama. Tiga baris
        // teratas tiap frame (perintah lalu keluarannya) masuk lebih dulu,
        // bukan baris yang tersebar acak di dalam satu frame.
        use crate::timeline::ScreenText;
        let dir = tempfile::tempdir().unwrap();
        let mut tl = budget_timeline(dir.path(), 512, 288, Profile::ScreenRecording);
        let line = |t: f64, k: usize| ScreenText {
            t_s: t,
            text: format!("baris {t} {k}"),
            bbox: [0, 0, 1, 1],
        };
        tl.segments[0].on_screen_text = (0..10).map(|k| line(0.5, k)).collect();
        tl.segments[2].on_screen_text = (0..10).map(|k| line(4.5, k)).collect();
        tl.segments[3].on_screen_text = (0..10).map(|k| line(6.5, k)).collect();
        // Tiga yang pertama: satu potongan dari satu frame, berurutan.
        let head: Vec<(usize, usize)> = extras(&tl)
            .into_iter()
            .filter_map(|e| match e {
                Extra::Screen(i, k) => Some((i, k)),
                _ => None,
            })
            .take(3)
            .collect();
        assert!(
            head.iter().all(|h| h.0 == head[0].0) && head.iter().map(|h| h.1).eq(0..3),
            "{head:?}"
        );
        tl.segments[3].on_screen_text.clear();
        let first: Vec<_> = extras(&tl)
            .into_iter()
            .filter(|e| matches!(e, Extra::Screen(..)))
            .take(6)
            .collect();
        let mut got: Vec<(usize, usize)> = first
            .iter()
            .map(|e| match e {
                Extra::Screen(i, k) => (*i, *k),
                _ => unreachable!(),
            })
            .collect();
        got.sort();
        assert_eq!(got, vec![(0, 0), (0, 1), (0, 2), (2, 0), (2, 1), (2, 2)]);
    }

    /// Timeline uji dengan bidang Fase 3: kalimat kamera tiap segmen dan
    /// banyak baris teks layar (sekitar 40 token per baris).
    fn phase3_timeline(dir: &Path, lines_per_segment: usize) -> Timeline {
        use crate::timeline::ScreenText;
        let mut tl = budget_timeline(dir, 512, 288, Profile::Cinematic);
        tl.media.persistent_text = vec!["takaloka.in".into()];
        for (i, seg) in tl.segments.iter_mut().enumerate() {
            seg.camera = Some("statis, lalu zoom in pelan".into());
            seg.on_screen_text = (0..lines_per_segment)
                .map(|k| ScreenText {
                    t_s: seg.start_s + k as f64 * 0.1,
                    text: format!("baris kode {i} {k} yang cukup panjang untuk dihitung sebagai teks layar uji"),
                    bbox: [0, 0, 10, 10],
                })
                .collect();
        }
        tl
    }

    #[test]
    fn default_budget_with_phase3_text_never_exceeds_phase1() {
        let dir = tempfile::tempdir().unwrap();
        let tl = phase3_timeline(dir.path(), 30);
        let budget = phase1_equivalent_budget(&tl, &opts(100));
        // Anggaran dihitung dari teks Fase 1 (tanpa bidang Fase 3).
        let mut plain = tl.clone();
        plain.media.persistent_text.clear();
        for s in &mut plain.segments {
            s.camera = None;
            s.on_screen_text.clear();
        }
        assert_eq!(budget, phase1_equivalent_budget(&plain, &opts(100)));
        let (_, stats) = build_claude_request_budget(&tl, dir.path(), &opts(100), budget).unwrap();
        assert!(
            stats.image_tokens_est + stats.text_tokens_est
                <= (budget as f64 * (1.0 - BUDGET_RESERVE)) as u64,
            "{stats:?}"
        );
        assert!(stats.text_lines_dropped > 0, "{stats:?}");
        // Frame berprioritas tertinggi selalu ikut.
        assert!(stats.images >= 1, "{stats:?}");
    }

    #[test]
    fn phase3_text_is_trimmed_instead_of_failing() {
        let dir = tempfile::tempdir().unwrap();
        let tl = phase3_timeline(dir.path(), 30);
        let (body, stats) = build_claude_request_budget(&tl, dir.path(), &opts(100), 1500).unwrap();
        assert!(stats.text_lines_dropped > 0, "{stats:?}");
        assert!(
            stats.image_tokens_est + stats.text_tokens_est <= 1350,
            "{stats:?}"
        );
        // Kalimat kamera (pendek, berprioritas) masuk sebelum teks layar.
        let t = texts(&body);
        assert!(t.iter().any(|x| x.contains("Kamera: statis")), "{t:?}");
    }

    #[test]
    fn small_phase3_text_fits_without_dropping() {
        let dir = tempfile::tempdir().unwrap();
        let tl = phase3_timeline(dir.path(), 1);
        let (_, stats) =
            build_claude_request_budget(&tl, dir.path(), &opts(100), 1_000_000).unwrap();
        assert_eq!(stats.text_lines_dropped, 0);
    }

    #[test]
    fn phase2_timeline_json_still_packs() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("frames")).unwrap();
        image::RgbImage::from_pixel(56, 28, image::Rgb([1, 2, 3]))
            .save(dir.path().join("frames/000000_00.jpg"))
            .unwrap();
        let json = r#"{"version":"0.2","media":{"file":"a.mp4","sha256":"00","duration_s":4.0,
            "vfr":false,"width":56,"height":28,"rotation":0,"audio_tracks":0,
            "dominant_profile":"cinematic"},
            "segments":[{"id":0,"start_s":0.0,"end_s":4.0,"shot_id":0,"profile":"cinematic",
            "features":{"motion":0.01,"text_density":0.1},
            "frames":[{"t_s":0.5,"path":"frames/000000_00.jpg","w":56,"h":28,"reason":"awal_shot"}]}]}"#;
        let tl: Timeline = serde_json::from_str(json).unwrap();
        assert!(tl.speakers.is_empty() && tl.segments[0].camera.is_none());
        let budget = phase1_equivalent_budget(&tl, &opts(100));
        let (body, stats) =
            build_claude_request_budget(&tl, dir.path(), &opts(100), budget).unwrap();
        assert_eq!(stats.images, 1);
        assert_eq!(stats.text_lines_dropped, 0);
        assert!(!texts(&body).iter().any(|t| t.contains("Kamera")));
    }

    #[test]
    fn images_beyond_limit_are_dropped_evenly() {
        let dir = tempfile::tempdir().unwrap();
        let tl = timeline_with_frames(dir.path());
        let (body, stats) = build_claude_request(&tl, dir.path(), &opts(2)).unwrap();
        assert_eq!(stats.images, 2);
        assert_eq!(stats.images_dropped, 1);
        // Segmen tengah tetap punya teks, tapi tanpa gambar.
        assert_eq!(
            kinds(&body),
            [
                "text", "text", "image", "text", "text", "text", "image", "text"
            ]
        );
    }

    #[test]
    fn empty_model_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let tl = timeline_with_frames(dir.path());
        let mut o = opts(100);
        o.model = "  ".into();
        let err = build_claude_request(&tl, dir.path(), &o).unwrap_err();
        assert!(matches!(err, crate::Error::InvalidOption(_)), "{err:?}");
    }

    #[test]
    fn missing_frame_file_is_not_found() {
        let dir = tempfile::tempdir().unwrap();
        let tl = timeline_with_frames(dir.path());
        std::fs::remove_file(dir.path().join("frames/000001.jpg")).unwrap();
        let err = build_claude_request(&tl, dir.path(), &opts(100)).unwrap_err();
        assert!(matches!(err, crate::Error::NotFound(_)), "{err:?}");
    }

    #[cfg(unix)]
    #[test]
    fn symlink_out_of_the_folder_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let secret = outside.path().join("rahasia.jpg");
        std::fs::write(&secret, [0xFF, 0xD8, 0xFF, 0x00]).unwrap();
        let tl = timeline_with_frames(dir.path());
        let link = dir.path().join("frames/000000.jpg");
        std::fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink(&secret, &link).unwrap();
        let err = build_claude_request(&tl, dir.path(), &opts(100)).unwrap_err();
        assert!(matches!(err, crate::Error::InvalidOption(_)), "{err:?}");
    }

    #[test]
    fn file_that_is_not_an_image_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let tl = timeline_with_frames(dir.path());
        std::fs::write(dir.path().join("frames/000001.jpg"), b"ssh-rsa AAAA").unwrap();
        let err = build_claude_request(&tl, dir.path(), &opts(100)).unwrap_err();
        assert!(matches!(err, crate::Error::InvalidOption(_)), "{err:?}");
    }

    #[test]
    fn empty_prompt_or_zero_max_tokens_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let tl = timeline_with_frames(dir.path());
        let mut o = opts(100);
        o.prompt = " ".into();
        assert!(matches!(
            build_claude_request(&tl, dir.path(), &o),
            Err(crate::Error::InvalidOption(_))
        ));
        let mut o = opts(100);
        o.max_tokens = 0;
        assert!(matches!(
            build_claude_request(&tl, dir.path(), &o),
            Err(crate::Error::InvalidOption(_))
        ));
    }

    #[test]
    fn frame_path_cannot_escape_the_timeline_folder() {
        let dir = tempfile::tempdir().unwrap();
        let mut tl = timeline_with_frames(dir.path());
        tl.segments[0].frames[0].path = "../../etc/passwd".into();
        let err = build_claude_request(&tl, dir.path(), &opts(100)).unwrap_err();
        assert!(matches!(err, crate::Error::InvalidOption(_)), "{err:?}");
    }
}
