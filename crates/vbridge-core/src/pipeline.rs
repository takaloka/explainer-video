//! Alur dari ujung ke ujung: video → timeline.json + frames/.
//!
//! Mode fixed (Fase 1, bawaan pustaka) dan mode adaptive (Fase 2, lihat
//! [`crate::adaptive`]) memakai validasi, pembersihan dan penulisan yang sama.

use std::path::Path;

use crate::audio::{SILENCE_DBFS, extract_pcm16k, peak_dbfs};
use crate::cache::{Cache, cached, transcript_from_rows, transcript_rows, versions};
use crate::frames::{extract_frame, target_dims};
use crate::probe::{MediaInfo, probe};
use crate::shots::shots_from_cuts;
use crate::timeline::{
    FrameRef, MediaSection, SCHEMA_VERSION, Segment, Timeline, assign_transcript, round3,
    sha256_file, split_shots,
};
use crate::transcribe::{Transcriber, TranscriptSegment};
use crate::{Error, Result};

/// Jarak aman sebelum akhir jalur video untuk frame terakhir.
pub(crate) const LAST_FRAME_MARGIN_S: f64 = 0.05;

/// Segmen lebih pendek dari ini tidak diizinkan (satu proses ffmpeg per segmen).
pub const MIN_SEGMENT_S: f64 = 1.0;

/// Nama file frame buatan bridge: enam digit (mode fixed) atau enam digit,
/// garis bawah dan dua sampai enam digit (mode adaptive), lalu `.jpg`.
fn is_our_frame(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".jpg") else {
        return false;
    };
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    match stem.split_once('_') {
        None => stem.len() == 6 && digits(stem),
        Some((seg, k)) => seg.len() == 6 && digits(seg) && (2..=6).contains(&k.len()) && digits(k),
    }
}

/// Opsi analisis.
#[derive(Debug, Clone)]
pub struct AnalyzeOptions {
    pub long_side: u32,
    pub scene_threshold: f64,
    pub max_segment_s: f64,
    /// Mode adaptive (Fase 2): profil per shot dan sampler adaptif.
    /// `false` = perilaku Fase 1 (satu frame di tengah tiap segmen).
    pub adaptive: bool,
    /// Mode adaptive: pakai `long_side` untuk semua profil, bukan ukuran per profil.
    pub fixed_long_side: bool,
    /// Mode adaptive: bedakan pembicara (MFCC, atau `Engines::speaker`).
    pub diarize: bool,
    /// Paksa jumlah pembicara (bersama `diarize`).
    pub num_speakers: Option<usize>,
    /// Decode video (proxy dan scdet) dengan GPU; bawaan CPU.
    pub hwaccel: crate::gpu::Hwaccel,
}

impl Default for AnalyzeOptions {
    fn default() -> Self {
        Self {
            long_side: crate::frames::DEFAULT_LONG_SIDE,
            scene_threshold: crate::shots::DEFAULT_THRESHOLD,
            max_segment_s: crate::timeline::DEFAULT_MAX_SEGMENT_S,
            adaptive: false,
            fixed_long_side: false,
            diarize: false,
            num_speakers: None,
            hwaccel: crate::gpu::Hwaccel::None,
        }
    }
}

/// Apa yang terjadi pada transkripsi.
#[derive(Debug, Clone, PartialEq)]
pub enum TranscriptStatus {
    /// Tidak ada transcriber (misalnya model Whisper tidak diberikan).
    NotRequested,
    /// Video tidak punya jalur audio.
    NoAudio,
    /// Audio hening; Whisper sengaja dilewati.
    Silent,
    /// VAD tidak menemukan ucapan; Whisper sengaja dilewati (mode adaptive).
    NoSpeech,
    /// Transkripsi berjalan dan menghasilkan sejumlah potongan ucapan.
    Done(usize),
}

/// Hasil analisis.
#[derive(Debug, Clone)]
pub struct Analysis {
    pub timeline: Timeline,
    pub transcript: TranscriptStatus,
    /// Catatan untuk pengguna, misalnya GPU yang diminta tetapi tidak bisa dipakai.
    pub notes: Vec<String>,
    /// Decode yang dipakai setelah cek perangkat (CPU bila hwaccel yang
    /// diminta tidak bisa dipakai).
    pub decode: crate::gpu::Hwaccel,
}

/// Mesin opsional yang dipakai analisis.
#[derive(Clone, Copy, Default)]
pub struct Engines<'a> {
    pub transcriber: Option<&'a dyn Transcriber>,
    /// VAD untuk mode adaptive; tanpa ini dipakai [`crate::vad::EnergyVad`].
    pub vad: Option<&'a dyn crate::vad::VoiceDetector>,
    /// Detektor wajah untuk mode adaptive; tanpa ini jumlah wajah tidak diketahui.
    pub faces: Option<&'a dyn crate::faces::FaceDetector>,
    /// Embedding pembicara untuk diarisasi; tanpa ini dipakai MFCC.
    pub speaker: Option<&'a dyn crate::diarize::SpeakerEmbedder>,
    /// Pembaca teks layar untuk mode adaptive; tanpa ini OCR dilewati.
    pub ocr: Option<&'a dyn crate::ocr::TextReader>,
    /// Cache per modul (Fase 4); tanpa ini semua dihitung ulang.
    pub cache: Option<&'a crate::cache::Cache>,
}

/// Analisis dengan mesin pilihan. Mode ditentukan `opts.adaptive`.
pub fn analyze_with(
    input: &Path,
    out_dir: &Path,
    opts: &AnalyzeOptions,
    engines: &Engines,
) -> Result<Analysis> {
    validate(opts)?;
    if opts.adaptive {
        crate::adaptive::run(input, out_dir, opts, engines)
    } else {
        analyze_fixed(input, out_dir, opts, engines)
    }
}

fn validate(opts: &AnalyzeOptions) -> Result<()> {
    if opts.long_side < 2 {
        return Err(Error::InvalidOption(
            "sisi panjang frame minimal 2 px".into(),
        ));
    }
    if opts.num_speakers == Some(0) {
        return Err(Error::InvalidOption("jumlah pembicara minimal 1".into()));
    }
    if !(opts.max_segment_s.is_finite() && opts.max_segment_s >= MIN_SEGMENT_S) {
        return Err(Error::InvalidOption(format!(
            "panjang segmen maksimal harus angka minimal {MIN_SEGMENT_S} detik, bukan {}",
            opts.max_segment_s
        )));
    }
    Ok(())
}

/// Buang timeline.json lama, supaya run yang gagal tidak meninggalkan
/// timeline lama yang berpasangan dengan frame baru.
pub(crate) fn remove_old_timeline(out_dir: &Path) -> Result<()> {
    match std::fs::remove_file(out_dir.join("timeline.json")) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
        _ => Ok(()),
    }
}

/// Siapkan `out_dir/frames` dan hapus frame buatan bridge dari run sebelumnya.
pub(crate) fn clean_frames_dir(out_dir: &Path) -> Result<std::path::PathBuf> {
    let frames_dir = out_dir.join("frames");
    std::fs::create_dir_all(&frames_dir)?;
    for entry in std::fs::read_dir(&frames_dir)? {
        let entry = entry?;
        if is_our_frame(&entry.file_name().to_string_lossy()) {
            std::fs::remove_file(entry.path())?;
        }
    }
    Ok(frames_dir)
}

/// Bagian `media` timeline.
pub(crate) fn media_section(
    input: &Path,
    info: &MediaInfo,
    sha256: String,
) -> Result<MediaSection> {
    let (width, height) = info.display_dims();
    Ok(MediaSection {
        file: input
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        sha256,
        duration_s: info.duration_s,
        fps: info.fps,
        vfr: info.vfr,
        width,
        height,
        rotation: info.rotation,
        audio_tracks: info.audio_tracks,
        dominant_profile: None,
        persistent_text: Vec::new(),
    })
}

/// Tulis timeline.json secara atomik (file sementara lalu rename).
pub(crate) fn write_timeline(out_dir: &Path, timeline: &Timeline) -> Result<()> {
    let json = serde_json::to_vec_pretty(timeline)?;
    let tmp = out_dir.join("timeline.json.tmp");
    std::fs::write(&tmp, json)?;
    std::fs::rename(&tmp, out_dir.join("timeline.json"))?;
    Ok(())
}

/// Analisis `input`, tulis `out_dir/timeline.json` dan `out_dir/frames/*.jpg`.
///
/// Sama dengan [`analyze_with`] dengan transcriber saja.
pub fn analyze(
    input: &Path,
    out_dir: &Path,
    opts: &AnalyzeOptions,
    transcriber: Option<&dyn Transcriber>,
) -> Result<Analysis> {
    analyze_with(
        input,
        out_dir,
        opts,
        &Engines {
            transcriber,
            ..Engines::default()
        },
    )
}

/// Mode fixed (Fase 1): satu frame di tengah tiap segmen.
fn analyze_fixed(
    input: &Path,
    out_dir: &Path,
    opts: &AnalyzeOptions,
    engines: &Engines,
) -> Result<Analysis> {
    let info = probe(input)?;
    remove_old_timeline(out_dir)?;
    let sha = sha256_file(input)?;
    let cache = engines.cache;
    let mut notes = Vec::new();
    let opts = &AnalyzeOptions {
        hwaccel: crate::gpu::usable(input, info.video_stream, opts.hwaccel, &mut notes),
        ..opts.clone()
    };

    // Jalur audio dan jalur visual berjalan bersamaan.
    let (audio, visual) = std::thread::scope(|scope| {
        let audio = scope.spawn(|| audio_path(input, &info, engines.transcriber, cache, &sha));
        let visual = visual_path(input, out_dir, &info, opts, cache, &sha);
        let audio = audio
            .join()
            .unwrap_or_else(|_| Err(Error::Transcription("thread audio panik".into())));
        (audio, visual)
    });
    let (transcript, status) = audio?;
    let (windows, frames) = visual?;

    let per_window = assign_transcript(&windows, &transcript);
    let segments = windows
        .iter()
        .zip(frames)
        .zip(per_window)
        .enumerate()
        .map(|(i, ((w, frame), transcript))| Segment {
            id: i as u32,
            start_s: w.start_s,
            end_s: w.end_s,
            shot_id: w.shot_id,
            transition: None,
            profile: None,
            features: None,
            camera: None,
            objects_motion: None,
            frames: vec![frame],
            transcript,
            speakers: Vec::new(),
            on_screen_text: Vec::new(),
        })
        .collect();

    let timeline = Timeline {
        version: SCHEMA_VERSION.to_string(),
        media: media_section(input, &info, sha)?,
        speakers: Vec::new(),
        segments,
    };
    write_timeline(out_dir, &timeline)?;
    Ok(Analysis {
        timeline,
        transcript: status,
        notes,
        decode: opts.hwaccel,
    })
}

fn audio_path(
    input: &Path,
    info: &MediaInfo,
    transcriber: Option<&dyn Transcriber>,
    cache: Option<&Cache>,
    sha: &str,
) -> Result<(Vec<TranscriptSegment>, TranscriptStatus)> {
    if info.audio_tracks == 0 {
        return Ok((Vec::new(), TranscriptStatus::NoAudio));
    }
    let Some(transcriber) = transcriber else {
        return Ok((Vec::new(), TranscriptStatus::NotRequested));
    };
    let Some(pcm) = extract_pcm16k(input)? else {
        return Ok((Vec::new(), TranscriptStatus::NoAudio));
    };
    if peak_dbfs(&pcm) < SILENCE_DBFS {
        return Ok((Vec::new(), TranscriptStatus::Silent));
    }
    let segs = cached_transcript(cache, sha, transcriber, &pcm)?;
    let n = segs.len();
    Ok((segs, TranscriptStatus::Done(n)))
}

fn visual_path(
    input: &Path,
    out_dir: &Path,
    info: &MediaInfo,
    opts: &AnalyzeOptions,
    cache: Option<&Cache>,
    sha: &str,
) -> Result<(Vec<crate::timeline::Window>, Vec<FrameRef>)> {
    let cuts = cached_cuts(cache, sha, input, info, opts)?;
    let shots = shots_from_cuts(&cuts, info.duration_s);
    let windows = split_shots(&shots, opts.max_segment_s);

    clean_frames_dir(out_dir)?;

    let (w, h) = info.display_dims();
    let dims = target_dims(w, h, opts.long_side);
    let mut frames = Vec::with_capacity(windows.len());
    // Frame hanya ada selama jalur video; bila audio lebih panjang, segmen
    // sesudahnya memakai frame terakhir video.
    let last_frame_s = (info.video_end_s - LAST_FRAME_MARGIN_S).max(0.0);
    for (i, win) in windows.iter().enumerate() {
        let mid = round3((win.start_s + win.end_s) / 2.0);
        let (t_s, reason) = if mid <= last_frame_s {
            (mid, "tengah_segmen")
        } else {
            (round3(last_frame_s), "akhir_video")
        };
        let rel = format!("frames/{i:06}.jpg");
        extract_frame(input, info.video_stream, t_s, dims, &out_dir.join(&rel))?;
        frames.push(FrameRef {
            t_s,
            path: rel,
            w: dims.0,
            h: dims.1,
            reason: reason.to_string(),
        });
    }
    Ok((windows, frames))
}

/// Transkripsi lewat cache (kunci: id transcriber).
pub(crate) fn cached_transcript(
    cache: Option<&Cache>,
    sha: &str,
    transcriber: &dyn Transcriber,
    pcm: &[f32],
) -> Result<Vec<TranscriptSegment>> {
    let params = transcriber
        .cache_id()
        .map(|id| serde_json::json!({ "transcriber": id }));
    cached(
        cache,
        sha,
        "transcript",
        versions::TRANSCRIPT,
        params,
        || transcriber.transcribe(pcm).map(|s| transcript_rows(&s)),
    )
    .map(transcript_from_rows)
}

/// Potongan scdet lewat cache (kunci: stream dan ambang).
pub(crate) fn cached_cuts(
    cache: Option<&Cache>,
    sha: &str,
    input: &Path,
    info: &MediaInfo,
    opts: &AnalyzeOptions,
) -> Result<Vec<f64>> {
    let params = serde_json::json!({
        "stream": info.video_stream,
        "threshold": opts.scene_threshold,
        "hwaccel": opts.hwaccel.to_string(),
    });
    cached(cache, sha, "scdet", versions::SCDET, Some(params), || {
        crate::gpu::with_cpu_fallback(opts.hwaccel, |hw| {
            crate::shots::detect_cuts_with(input, info.video_stream, opts.scene_threshold, hw)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::is_our_frame;

    #[test]
    fn frame_names_of_both_modes_are_ours() {
        for ok in [
            "000000.jpg",
            "123456.jpg",
            "000001_00.jpg",
            "000001_100.jpg",
            "000001_1000.jpg",
        ] {
            assert!(is_our_frame(ok), "{ok}");
        }
        for no in [
            "catatan.txt",
            "00001.jpg",
            "000001_0.jpg",
            "000001_ab.jpg",
            "a00001.jpg",
            "000001_0000000.jpg",
            "foto.jpg",
        ] {
            assert!(!is_our_frame(no), "{no}");
        }
    }
}
