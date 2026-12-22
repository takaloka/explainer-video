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

/// Opsi penyusunan payload.
#[derive(Debug, Clone)]
pub struct PackOptions {
    /// ID model tujuan, wajib diisi pengguna.
    pub model: String,
    /// Pertanyaan atau instruksi di akhir pesan.
    pub prompt: String,
    pub max_tokens: u32,
    pub max_images: usize,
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
    if opts.model.trim().is_empty() {
        return Err(Error::InvalidOption("--model wajib diisi".into()));
    }
    if opts.prompt.trim().is_empty() {
        return Err(Error::InvalidOption("prompt tidak boleh kosong".into()));
    }
    if opts.max_tokens == 0 {
        return Err(Error::InvalidOption("max_tokens harus lebih dari 0".into()));
    }
    let total_frames: usize = timeline.segments.iter().map(|s| s.frames.len()).sum();
    let keep = select_evenly(total_frames, opts.max_images);
    let mut stats = PackStats {
        images_dropped: total_frames - keep.len(),
        ..PackStats::default()
    };
    let mut text_chars = 0usize;
    let mut content: Vec<Value> = Vec::new();
    let mut push_text = |content: &mut Vec<Value>, t: String| {
        text_chars += t.chars().count();
        content.push(json!({"type": "text", "text": t}));
    };

    let m = &timeline.media;
    push_text(
        &mut content,
        format!(
            "Video: {}, durasi {:.3} s, {}x{} piksel, {} segmen. Setiap segmen diawali \
             rentang waktunya (detik dari awal video), lalu frame kuncinya, lalu \
             transkripnya bila ada. Sebut waktu dalam detik saat menjawab.",
            m.file,
            m.duration_s,
            m.width,
            m.height,
            timeline.segments.len()
        ),
    );

    let mut frame_index = 0usize;
    let mut keep_iter = keep.iter().peekable();
    for seg in &timeline.segments {
        push_text(
            &mut content,
            format!(
                "[{:.3} s sampai {:.3} s] segmen {}, shot {}",
                seg.start_s, seg.end_s, seg.id, seg.shot_id
            ),
        );
        for frame in &seg.frames {
            let selected = keep_iter.peek() == Some(&&frame_index);
            frame_index += 1;
            if !selected {
                continue;
            }
            keep_iter.next();
            let (media_type, bytes) = read_frame(dir, &frame.path)?;
            let data = base64::engine::general_purpose::STANDARD.encode(bytes);
            content.push(json!({
                "type": "image",
                "source": {"type": "base64", "media_type": media_type, "data": data}
            }));
            stats.images += 1;
            stats.image_tokens_est += estimate_image_tokens(frame.w, frame.h);
        }
        if !seg.transcript.is_empty() {
            let lines: Vec<String> = seg
                .transcript
                .iter()
                .map(|t| {
                    let who = t
                        .speaker
                        .as_deref()
                        .map(|s| format!("{s}: "))
                        .unwrap_or_default();
                    format!(
                        "[{:.3} s sampai {:.3} s] {who}{}",
                        t.start_s, t.end_s, t.text
                    )
                })
                .collect();
            push_text(&mut content, format!("Transkrip:\n{}", lines.join("\n")));
        }
    }
    push_text(&mut content, opts.prompt.clone());
    stats.text_tokens_est = text_chars.div_ceil(4) as u64;

    let body = json!({
        "model": opts.model,
        "max_tokens": opts.max_tokens,
        "messages": [{"role": "user", "content": content}],
    });
    Ok((body, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timeline::{FrameRef, MediaSection, SCHEMA_VERSION, Segment};
    use crate::transcribe::TranscriptSegment;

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
            segments,
        }
    }

    fn opts(max_images: usize) -> PackOptions {
        PackOptions {
            model: "model-uji".into(),
            prompt: "Apa yang terjadi?".into(),
            max_tokens: 4096,
            max_images,
        }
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
