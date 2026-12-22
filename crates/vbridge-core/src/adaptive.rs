//! Mode adaptive (Fase 2): profil per shot, sampler adaptif.
//!
//! Jalur audio (PCM, VAD, Whisper) dan jalur visual (shot, proxy, wajah)
//! berjalan bersamaan. Setelah keduanya selesai, tiap shot diberi profil,
//! frame dipilih sesuai profilnya, lalu diambil paralel.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::audio::{SILENCE_DBFS, extract_pcm16k, peak_dbfs};
use crate::cache::{cached, versions};
use crate::camera::{MotionSample, MotionText, describe as describe_motion};
use crate::diarize::{
    MfccEmbedder, SpeakerEmbedder, Turn, count_speakers, diarize, label_transcript, speaker_id,
    speakers_in, speech_seconds,
};
use crate::faces::{FaceStats, face_stats};
use crate::frames::{extract_frame, target_dims};
use crate::ocr::{
    Deduped, FrameText, OcrLine, TextReader, clean_line, dedupe, join_title_lines, ocr_candidate,
};
use crate::pipeline::{
    Analysis, AnalyzeOptions, Engines, LAST_FRAME_MARGIN_S, TranscriptStatus, clean_frames_dir,
    media_section, remove_old_timeline, write_timeline,
};
use crate::probe::{MediaInfo, probe};
use crate::profile::{Profile, ShotFeatures, classify, dominant};
use crate::sampler::{Pick, plan_picks};
use crate::shots::{Shot, shots_from_cuts};
use crate::timeline::{
    FrameRef, SCHEMA_VERSION_ADAPTIVE, Segment, SegmentFeatures, SpeakerInfo, Timeline, Window,
    assign_transcript, round3, split_shots,
};
use crate::transcribe::TranscriptSegment;
use crate::vad::{EnergyVad, SpeechSpan, VoiceDetector, rms_dbfs, speech_ratio};
use crate::visual::{FrameStat, proxy_dims, proxy_stats_with, shot_visual};
use crate::{Error, Result};

/// Hasil jalur audio.
struct AudioOut {
    transcript: Vec<TranscriptSegment>,
    status: TranscriptStatus,
    /// `None` bila video tanpa audio atau audionya hening total.
    pcm: Option<Vec<f32>>,
    spans: Vec<SpeechSpan>,
    /// Giliran bicara (kosong bila diarisasi tidak diminta atau tidak ada ucapan).
    turns: Vec<Turn>,
}

/// Hasil jalur visual.
struct VisualOut {
    shots: Vec<Shot>,
    /// Batas shot yang berasal dari dissolve, bukan scdet.
    gradual: Vec<f64>,
    stats: Vec<FrameStat>,
    faces: Vec<Option<FaceStats>>,
}

pub(crate) fn run(
    input: &Path,
    out_dir: &Path,
    opts: &AnalyzeOptions,
    engines: &Engines,
) -> Result<Analysis> {
    let info = probe(input)?;
    remove_old_timeline(out_dir)?;
    let sha = crate::timeline::sha256_file(input)?;
    let mut notes = Vec::new();
    let opts = &AnalyzeOptions {
        hwaccel: crate::gpu::usable(input, info.video_stream, opts.hwaccel, &mut notes),
        ..opts.clone()
    };

    let (audio, visual) = std::thread::scope(|scope| {
        let audio = scope.spawn(|| audio_path(input, &info, opts, engines, &sha));
        let visual = visual_path(input, &info, opts, engines, &sha);
        let audio = audio
            .join()
            .unwrap_or_else(|_| Err(Error::Transcription("thread audio panik".into())));
        (audio, visual)
    });
    let audio = audio?;
    let visual = visual?;

    // Fitur dan profil per shot.
    let features: Vec<ShotFeatures> = visual
        .shots
        .iter()
        .zip(&visual.faces)
        .map(|(shot, faces)| ShotFeatures {
            duration_s: shot.end_s - shot.start_s,
            visual: shot_visual(&visual.stats, shot.start_s, shot.end_s),
            faces: *faces,
            speech_ratio: audio
                .pcm
                .as_ref()
                .map(|_| speech_ratio(&audio.spans, shot.start_s, shot.end_s)),
            audio_dbfs: audio
                .pcm
                .as_deref()
                .and_then(|p| rms_dbfs(p, shot.start_s, shot.end_s)),
        })
        .collect();
    let profiles: Vec<Profile> = features.iter().map(classify).collect();
    let weighted: Vec<(Profile, f64)> = profiles
        .iter()
        .zip(&features)
        .map(|(p, f)| (*p, f.duration_s))
        .collect();

    let windows = split_shots(&visual.shots, opts.max_segment_s);
    let picks = picks_per_window(&visual, &profiles, &windows, info.video_end_s);

    // Ambil frame.
    clean_frames_dir(out_dir)?;
    let (w, h) = info.display_dims();
    let mut jobs: Vec<(PathBuf, f64, (u32, u32))> = Vec::new();
    let mut frames_per_window: Vec<Vec<FrameRef>> = Vec::with_capacity(windows.len());
    for (i, (win, win_picks)) in windows.iter().zip(&picks).enumerate() {
        let profile = profiles[shot_index(&visual.shots, win.shot_id)];
        let long_side = if opts.fixed_long_side {
            opts.long_side
        } else {
            profile.long_side()
        };
        let dims = target_dims(w, h, long_side);
        let mut refs = Vec::with_capacity(win_picks.len());
        for (k, pick) in win_picks.iter().enumerate() {
            let rel = format!("frames/{i:06}_{k:02}.jpg");
            let t_s = round3(pick.t_s);
            jobs.push((out_dir.join(&rel), t_s, dims));
            refs.push(FrameRef {
                t_s,
                path: rel,
                w: dims.0,
                h: dims.1,
                reason: pick.reason.to_string(),
            });
        }
        frames_per_window.push(refs);
    }
    extract_all(input, info.video_stream, &jobs)?;

    // Kalimat gerak per segmen dari gerak global proxy.
    let (pw, ph) = proxy_dims(&info);
    let samples: Vec<MotionSample> = visual
        .stats
        .iter()
        .filter_map(|f| {
            f.motion.map(|m| MotionSample {
                t_s: f.t_s,
                m,
                diff: f.diff,
            })
        })
        .collect();
    let dissolves: Vec<f64> = visual
        .stats
        .iter()
        .filter(|f| f.dissolve > 0.0)
        .map(|f| f.t_s)
        .collect();
    let samples = crate::camera::without_transitions(samples, &dissolves);
    let motion: Vec<MotionText> = windows
        .iter()
        .map(|win| {
            let profile = profiles[shot_index(&visual.shots, win.shot_id)];
            let screen = profile == Profile::ScreenRecording;
            let mut text = describe_motion(
                &samples,
                win.start_s,
                win.end_s,
                pw as usize,
                ph as usize,
                screen,
            );
            // Motion graphics tidak punya kamera: geraknya adalah animasi.
            if profile == Profile::MotionGraphics {
                text.camera = None;
            }
            text
        })
        .collect();

    // Teks layar dari frame terpilih.
    let screen = match engines.ocr {
        Some(reader) => {
            let screen: Vec<bool> = windows
                .iter()
                .map(|w| profiles[shot_index(&visual.shots, w.shot_id)] == Profile::ScreenRecording)
                .collect();
            read_screen_text(
                input,
                &info,
                out_dir,
                &frames_per_window,
                &screen,
                reader,
                (engines.cache, &sha),
            )?
        }
        None => Deduped {
            per_segment: vec![Vec::new(); windows.len()],
            persistent: Vec::new(),
        },
    };

    let per_window = assign_transcript(&windows, &audio.transcript);
    let segments = windows
        .iter()
        .zip(frames_per_window)
        .zip(per_window)
        .zip(motion)
        .zip(screen.per_segment)
        .enumerate()
        .map(
            |(i, ((((win, frames), transcript), motion), on_screen_text))| {
                let si = shot_index(&visual.shots, win.shot_id);
                let f = &features[si];
                Segment {
                    id: i as u32,
                    start_s: win.start_s,
                    end_s: win.end_s,
                    shot_id: win.shot_id,
                    transition: visual
                        .gradual
                        .iter()
                        .any(|g| (g - win.start_s).abs() < 1e-9)
                        .then(|| "dissolve".to_string()),
                    profile: Some(profiles[si]),
                    features: Some(SegmentFeatures {
                        motion: f.visual.motion,
                        faces: f.faces.map(|fs| fs.faces),
                        text_density: f.visual.text_density,
                        speech_ratio: f.speech_ratio,
                    }),
                    camera: motion.camera,
                    objects_motion: motion.objects,
                    frames,
                    transcript,
                    speakers: if count_speakers(&audio.turns) >= 2 {
                        speakers_in(&audio.turns, win.start_s, win.end_s)
                            .into_iter()
                            .map(speaker_id)
                            .collect()
                    } else {
                        Vec::new()
                    },
                    on_screen_text,
                }
            },
        )
        .collect();

    let mut media = media_section(input, &info, sha)?;
    media.dominant_profile = dominant(&weighted);
    media.persistent_text = screen.persistent;
    let speakers: Vec<SpeakerInfo> = speech_seconds(&audio.turns)
        .into_iter()
        .enumerate()
        .map(|(i, speech_s)| SpeakerInfo {
            id: speaker_id(i),
            speech_s,
        })
        .collect();
    let timeline = Timeline {
        version: SCHEMA_VERSION_ADAPTIVE.to_string(),
        media,
        speakers,
        segments,
    };
    write_timeline(out_dir, &timeline)?;
    Ok(Analysis {
        timeline,
        transcript: audio.status,
        notes,
        decode: opts.hwaccel,
    })
}

fn shot_index(shots: &[Shot], id: u32) -> usize {
    shots.iter().position(|s| s.id == id).unwrap_or(0)
}

fn audio_path(
    input: &Path,
    info: &MediaInfo,
    opts: &AnalyzeOptions,
    engines: &Engines,
    sha: &str,
) -> Result<AudioOut> {
    let cache = engines.cache;
    let none = |status| AudioOut {
        transcript: Vec::new(),
        status,
        pcm: None,
        spans: Vec::new(),
        turns: Vec::new(),
    };
    if info.audio_tracks == 0 {
        return Ok(none(TranscriptStatus::NoAudio));
    }
    let Some(pcm) = extract_pcm16k(input)? else {
        return Ok(none(TranscriptStatus::NoAudio));
    };
    if peak_dbfs(&pcm) < SILENCE_DBFS {
        // Audio hening dianggap tidak ada untuk fitur (rasio bicara tidak diketahui).
        let status = match engines.transcriber {
            None => TranscriptStatus::NotRequested,
            Some(_) => TranscriptStatus::Silent,
        };
        return Ok(none(status));
    }
    let vad: &dyn VoiceDetector = engines.vad.unwrap_or(&EnergyVad);
    let vad_id = vad.cache_id();
    let spans: Vec<SpeechSpan> = cached(
        cache,
        sha,
        "vad",
        versions::VAD,
        vad_id.as_ref().map(|id| serde_json::json!({ "vad": id })),
        || {
            vad.detect(&pcm)
                .map(|s| s.iter().map(|s| (s.start_s, s.end_s)).collect::<Vec<_>>())
        },
    )?
    .into_iter()
    .map(|(start_s, end_s)| SpeechSpan { start_s, end_s })
    .collect();
    let (transcript, status) = match engines.transcriber {
        None => (Vec::new(), TranscriptStatus::NotRequested),
        // Hanya VAD model yang boleh membatalkan Whisper; VAD energi bisa
        // keliru pada ucapan di atas musik yang keras.
        Some(_) if engines.vad.is_some() && spans.is_empty() => {
            (Vec::new(), TranscriptStatus::NoSpeech)
        }
        Some(t) => {
            let segs = crate::pipeline::cached_transcript(cache, sha, t, &pcm)?;
            let n = segs.len();
            (segs, TranscriptStatus::Done(n))
        }
    };
    let turns = if opts.diarize {
        let embedder: &dyn SpeakerEmbedder = engines.speaker.unwrap_or(&MfccEmbedder);
        // Giliran bergantung pada rentang VAD, jadi id VAD ikut kunci.
        let params = match (embedder.cache_id(), &vad_id) {
            (Some(e), Some(v)) => Some(serde_json::json!({
                "embedder": e,
                "vad": v,
                "num_speakers": opts.num_speakers,
            })),
            _ => None,
        };
        cached(cache, sha, "speakers", versions::SPEAKERS, params, || {
            diarize(&pcm, &spans, embedder, opts.num_speakers)
        })?
    } else {
        Vec::new()
    };
    let mut transcript = transcript;
    if count_speakers(&turns) >= 2 {
        label_transcript(&mut transcript, &turns);
    }
    Ok(AudioOut {
        transcript,
        status,
        pcm: Some(pcm),
        spans,
        turns,
    })
}

fn visual_path(
    input: &Path,
    info: &MediaInfo,
    opts: &AnalyzeOptions,
    engines: &Engines,
    sha: &str,
) -> Result<VisualOut> {
    let (cache, faces) = (engines.cache, engines.faces);
    // scdet dan proxy masing-masing men-decode seluruh video; keduanya
    // berjalan bersamaan (dua proses ffmpeg), hasilnya sama dengan berurutan.
    let (cuts, stats) = std::thread::scope(|scope| {
        let cuts = scope.spawn(|| crate::pipeline::cached_cuts(cache, sha, input, info, opts));
        let (pw, ph) = proxy_dims(info);
        let proxy_params = serde_json::json!({
            "stream": info.video_stream,
            "w": pw,
            "h": ph,
            "fps": crate::visual::PROXY_FPS,
            "hwaccel": opts.hwaccel.to_string(),
        });
        let stats: Result<Vec<FrameStat>> = cached(
            cache,
            sha,
            "proxy",
            versions::PROXY,
            Some(proxy_params),
            || crate::gpu::with_cpu_fallback(opts.hwaccel, |hw| proxy_stats_with(input, info, hw)),
        );
        let cuts = cuts
            .join()
            .unwrap_or_else(|_| Err(Error::Parse("thread scdet panik".into())));
        (cuts, stats)
    });
    let (cuts, stats) = (cuts?, stats?);
    // Dissolve yang tidak tertangkap scdet (skornya rendah).
    let gradual: Vec<(f64, f32)> = stats
        .iter()
        .filter(|f| f.dissolve > 0.0)
        .map(|f| (f.t_s, f.dissolve))
        .collect();
    let all = crate::shots::add_gradual(&cuts, &gradual);
    let gradual: Vec<f64> = all.iter().copied().filter(|c| !cuts.contains(c)).collect();
    let shots = shots_from_cuts(&all, info.duration_s);
    let last_ok = (info.video_end_s - LAST_FRAME_MARGIN_S).max(0.0);
    let faces = shots
        .iter()
        .map(|shot| match faces {
            None => Ok(None),
            Some(det) => {
                let d = shot.end_s - shot.start_s;
                let mut times: Vec<f64> = if d > 2.0 {
                    vec![
                        shot.start_s + 0.2 * d,
                        shot.start_s + 0.5 * d,
                        shot.start_s + 0.8 * d,
                    ]
                } else {
                    vec![shot.start_s + 0.5 * d]
                };
                for t in &mut times {
                    *t = round3(t.min(last_ok));
                }
                times.dedup();
                let params = det.cache_id().map(|id| {
                    serde_json::json!({
                        "detector": id,
                        "stream": info.video_stream,
                        "times": times,
                    })
                });
                cached(cache, sha, "faces", versions::FACES, params, || {
                    face_stats(det, input, info.video_stream, &times)
                })
                .map(Some)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(VisualOut {
        shots,
        gradual,
        stats,
        faces,
    })
}

/// Bagi pilihan sampler tiap shot ke jendela shot itu; jendela yang kosong
/// mendapat frame di tengahnya (`tengah_segmen`, atau `akhir_video` setelah video berakhir).
fn picks_per_window(
    visual: &VisualOut,
    profiles: &[Profile],
    windows: &[Window],
    video_end_s: f64,
) -> Vec<Vec<Pick>> {
    let mut out: Vec<Vec<Pick>> = vec![Vec::new(); windows.len()];
    for (shot, profile) in visual.shots.iter().zip(profiles) {
        let own: Vec<usize> = (0..windows.len())
            .filter(|&i| windows[i].shot_id == shot.id)
            .collect();
        if own.is_empty() {
            continue;
        }
        for pick in plan_picks(
            shot.start_s,
            shot.end_s,
            *profile,
            &visual.stats,
            video_end_s,
        ) {
            let distance = |i: &usize| {
                let w = &windows[*i];
                if pick.t_s < w.start_s {
                    w.start_s - pick.t_s
                } else if pick.t_s >= w.end_s {
                    pick.t_s - w.end_s
                } else {
                    0.0
                }
            };
            let best = own
                .iter()
                .min_by(|a, b| distance(a).total_cmp(&distance(b)))
                .copied()
                .unwrap_or(own[0]);
            out[best].push(pick);
        }
    }
    let last_ok = (video_end_s - LAST_FRAME_MARGIN_S).max(0.0);
    for (win, picks) in windows.iter().zip(&mut out) {
        if picks.is_empty() {
            let mid = (win.start_s + win.end_s) / 2.0;
            picks.push(if mid <= last_ok {
                Pick {
                    t_s: mid,
                    reason: "tengah_segmen",
                }
            } else {
                Pick {
                    t_s: last_ok,
                    reason: "akhir_video",
                }
            });
        }
        picks.sort_by(|a, b| a.t_s.total_cmp(&b.t_s));
    }
    out
}

/// Ambil semua frame dengan beberapa proses ffmpeg sekaligus (paling banyak 4).
fn extract_all(input: &Path, stream: usize, jobs: &[(PathBuf, f64, (u32, u32))]) -> Result<()> {
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(4)
        .min(jobs.len());
    let next = AtomicUsize::new(0);
    let failed: Mutex<Option<Error>> = Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    if i >= jobs.len() || failed.lock().map(|f| f.is_some()).unwrap_or(true) {
                        break;
                    }
                    let (out, t_s, dims) = &jobs[i];
                    if let Err(e) = extract_frame(input, stream, *t_s, *dims, out) {
                        let mut f = failed.lock().unwrap_or_else(|p| p.into_inner());
                        f.get_or_insert(e);
                        break;
                    }
                }
            });
        }
    });
    match failed.into_inner().unwrap_or_else(|p| p.into_inner()) {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Frame yang sisi panjangnya di bawah ini diambil ulang lebih besar untuk OCR.
pub const OCR_MIN_LONG_SIDE: u32 = 1024;
/// Sisi panjang frame ambil ulang untuk OCR.
pub const OCR_LONG_SIDE: u32 = 1280;

/// Baca teks layar pada frame terpilih yang padat tepi, paling banyak 4 sekaligus,
/// lalu buang yang berulang. Kotak diskalakan ke ukuran tampilan video.
/// Di luar segmen rekaman layar (`screen[i]`), judul beberapa baris digabung.
fn read_screen_text(
    input: &Path,
    info: &MediaInfo,
    out_dir: &Path,
    frames: &[Vec<FrameRef>],
    screen: &[bool],
    reader: &dyn TextReader,
    (cache, sha): (Option<&crate::cache::Cache>, &str),
) -> Result<Deduped> {
    let reader_id = reader.cache_id();
    let jobs: Vec<(usize, usize, &FrameRef)> = frames
        .iter()
        .enumerate()
        .flat_map(|(i, fs)| fs.iter().enumerate().map(move |(k, f)| (i, k, f)))
        .collect();
    let (disp_w, disp_h) = info.display_dims();
    let read_one = |&(i, k, f): &(usize, usize, &FrameRef)| -> Result<Option<FrameText>> {
        let open = |p: &Path| {
            image::open(p)
                .map_err(|e| Error::Parse(format!("gagal membaca frame {}: {e}", p.display())))
        };
        let img = open(&out_dir.join(&f.path))?;
        let gray = img.to_luma8();
        if !ocr_candidate(gray.as_raw(), gray.width() as usize, gray.height() as usize) {
            return Ok(None);
        }
        // Teks kecil butuh resolusi: ambil ulang frame yang kecil, tanpa memperbesar video.
        let big = target_dims(disp_w, disp_h, OCR_LONG_SIDE);
        let rgb = if f.w.max(f.h) < OCR_MIN_LONG_SIDE && big.0.max(big.1) > f.w.max(f.h) {
            let tmp = out_dir.join(format!(".ocr-{i:06}-{k:02}.jpg"));
            let got =
                extract_frame(input, info.video_stream, f.t_s, big, &tmp).and_then(|()| open(&tmp));
            let _ = std::fs::remove_file(&tmp);
            got?.to_rgb8()
        } else {
            img.to_rgb8()
        };
        let (iw, ih) = rgb.dimensions();
        let (sx, sy) = (
            f64::from(disp_w) / f64::from(iw.max(1)),
            f64::from(disp_h) / f64::from(ih.max(1)),
        );
        let scale = |v: u32, s: f64, max: u32| ((f64::from(v) * s).round() as u32).min(max);
        // Kunci: isi gambar yang dibaca, bukan waktu frame.
        let params = reader_id.as_ref().map(|id| {
            serde_json::json!({
                "reader": id,
                "w": iw,
                "h": ih,
                "rgb": crate::timeline::sha256_bytes(rgb.as_raw()),
            })
        });
        let read: Vec<OcrLine> = cached(cache, sha, "ocr", versions::OCR, params, || {
            reader.read(&rgb)
        })?;
        let lines: Vec<OcrLine> = read
            .into_iter()
            .filter_map(|l| {
                let text = clean_line(&l.text)?;
                let [x0, y0, x1, y1] = l.bbox;
                Some(OcrLine {
                    text,
                    bbox: [
                        scale(x0, sx, disp_w),
                        scale(y0, sy, disp_h),
                        scale(x1, sx, disp_w),
                        scale(y1, sy, disp_h),
                    ],
                })
            })
            .collect();
        let lines = if screen.get(i).copied().unwrap_or(false) {
            lines
        } else {
            join_title_lines(lines)
        };
        Ok(Some(FrameText {
            t_s: f.t_s,
            segment: i,
            lines,
        }))
    };

    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(4)
        .min(jobs.len().max(1));
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Result<Option<FrameText>>>> = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let n = next.fetch_add(1, Ordering::SeqCst);
                    let Some(job) = jobs.get(n) else { break };
                    let r = read_one(job);
                    let failed = r.is_err();
                    results.lock().unwrap_or_else(|p| p.into_inner()).push(r);
                    if failed {
                        // Hentikan pekerja lain secepatnya.
                        next.store(jobs.len(), Ordering::SeqCst);
                        break;
                    }
                }
            });
        }
    });
    let mut texts = Vec::new();
    for r in results.into_inner().unwrap_or_else(|p| p.into_inner()) {
        if let Some(t) = r? {
            texts.push(t);
        }
    }
    Ok(dedupe(&texts, frames.len()))
}
