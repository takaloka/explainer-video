# Fase 3 bridge video ke token (gerak, teks, pembicara) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Timeline mode adaptive mendapat kalimat gerak kamera dan gerak objek per segmen, teks layar hasil OCR yang sudah dideduplikasi, dan label pembicara; pengemas memasukkan semuanya sebagai teks tanpa melewati biaya Fase 1.

**Architecture:** Gerak global dihitung dari proxy abu-abu 160 px 4 fps yang sudah ada (Fase 2) dengan block matching piramida murni Rust lalu model similaritas (geser, skala, putar) yang dicocokkan dengan kuadrat terkecil berulang; sisa vektor yang tidak ikut model adalah objek bergerak. Ini pengganti optical flow Farneback OpenCV yang disebut dokumen sebagai alternatif tanpa OpenCV ("block matching sederhana pada frame proxy"). OCR memakai `ocrs` 0.14 + `rten` 0.28 di balik fitur Cargo `ocr` dan trait `TextReader`; deduplikasi dan pemilihan frame murni Rust. Pembeda pembicara: jendela ucapan dari VAD, embedding (MFCC tanpa model, atau CAM++ WeSpeaker lewat `ort` fitur `onnx`), pengelompokan aglomeratif kosinus.

**Tech Stack:** Rust 1.88+ (fitur `ocr` butuh 1.94 karena `rten`), FFmpeg/ffprobe sebagai proses, `ocrs` 0.14 dan `rten` 0.28 (`onnx_format`, opsional), `ort` 2.0.0-rc.13 (opsional).

**Spec:** Claude Doc "Arsitektur bridge video ke token berbasis Rust" (https://claude.ai/artifact/2xPJcAH7eaPXM7qZ4xMySW): modul M2 (opsional pembeda pembicara, label pembicara), M7 (ubah gerak jadi kalimat: geser kiri/kanan, miring, zoom in/out, objek bergerak), M8 (OCR hanya pada frame yang padat teks), skema JSON (`speakers`, `camera`, `objects_motion`, `transcript[].speaker`, `on_screen_text[{t_s,text,bbox}]`), profil rekaman layar ("M7 diganti deteksi gulir dan klik"), algoritme pemangkasan ("teks dulu: transkrip, deskripsi gerak, teks layar yang sudah dideduplikasi"). Roadmap Fase 3: gerak, teks. Gerbang 3: pertanyaan soal gerak dan teks layar terjawab benar.

## Global Constraints

- Semua 203 tes bawaan Fase 1 dan 2 tetap lulus; mode fixed (`AnalyzeOptions::default()`) dan timeline `"0.1"` tidak berubah.
- Mode adaptive menulis `"version": "0.3"`. Bidang baru: `media.persistent_text`, `speakers` (tingkat atas), `segments[].camera`, `segments[].objects_motion`, `segments[].on_screen_text`, `segments[].speakers`, `transcript[].speaker`. Pack tetap membaca `0.1` dan `0.2`.
- Bidang kosong dihapus; waktu dibulatkan ke milidetik; kalimat dalam bahasa Indonesia.
- Proxy tetap satu decode 160 px 4 fps yang dialirkan; gerak dihitung di callback yang sama.
- Tidak ada unduhan saat build atau tes. Tes model asli hanya jalan bila variabel lingkungan diisi: `VBRIDGE_OCR_DET`, `VBRIDGE_OCR_REC` (ocrs), `VBRIDGE_ORT_LIB` + `VBRIDGE_SPEAKER_MODEL` (CAM++).
- Konvensi arah: vektor konten (dx, dy) piksel proxy per pasang frame; kamera geser ke kanan = konten bergerak ke kiri (dx < 0); tilt ke atas = konten turun (dy > 0); zoom in = skala > 1.
- Anggaran bawaan `pack` untuk timeline adaptive tetap setara biaya Fase 1 yang dihitung dari teks Fase 1 (tanpa bidang Fase 3) ditambah satu frame 768 px per segmen. Teks Fase 3 masuk dari anggaran itu dan dipangkas (pembuka, catatan gerak/pembicara, lalu teks layar tersebar merata) setelah menyisakan tempat untuk satu frame berprioritas tertinggi; anggaran bawaan paling sedikit teks Fase 1 + frame itu (tidak pernah gagal tanpa `--budget`).

## Review Focus

1. Shot polos tanpa tekstur (warna rata, gelap): tidak ada klaim gerak palsu; `camera` dihapus bila sebagian besar pasang frame tak bertekstur. → Task 1 `flat_frames_are_not_valid`, Task 2 `untextured_segment_has_no_camera`.
2. Pasang frame yang melintasi potongan shot tidak ikut kalimat gerak segmen. → Task 2 `cut_pair_is_ignored`.
3. Watermark atau nama kanal yang muncul di hampir semua frame tidak diulang per segmen. → Task 4 `persistent_text_moves_to_media`.
4. Satu pembicara (atau musik) tidak boleh diberi label S1/S2 palsu: label per transkrip dan per segmen hanya bila ≥ 2 pembicara. → Task 7 `single_voice_is_one_speaker`, Task 9.
5. OCR menghasilkan sampah (satu huruf, simbol): dibuang sebelum masuk timeline. → Task 4 `garbage_lines_are_dropped`.

---

### Task 1: Estimasi gerak global (block matching piramida)

**Files:** Create `crates/vbridge-core/src/motion.rs`; modify `lib.rs`.

**Interfaces:** Produces
- `pub struct LocalMotion { pub cx: f32, pub cy: f32, pub vx: f32, pub vy: f32, pub area: f32 }` (pusat 0..1, kecepatan sisa piksel proxy per pasang, porsi blok bertekstur).
- `pub struct GlobalMotion { pub dx: f32, pub dy: f32, pub scale: f32, pub rot: f32, pub valid: f32, pub local: Option<LocalMotion> }` (`valid` = porsi blok bertekstur yang ikut model, 0..1; `rot` radian).
- `pub fn estimate(prev: &[u8], cur: &[u8], w: usize, h: usize) -> GlobalMotion`.

Tes (tekstur sintetis deterministik, 160×90): `translation_is_recovered` (geser (3,-2) → |dx-3|,|dy+2| < 0.3), `large_translation_is_recovered` (geser 14 px → < 0.5), `zoom_is_recovered` (skala 1.03 di pusat → |scale-1.03| < 0.006), `rotation_is_recovered` (2° → |rot-0.0349| < 0.006), `identical_frames_are_static`, `flat_frames_are_not_valid` (valid < 0.1), `moving_object_is_local` (kotak bertekstur 24 px geser 4 px di kanan pada latar diam → |dx|<0.3, local.cx > 0.6, local.vx > 2).

Algoritme: blok 12 px dengan langkah 8 px, lewati blok dengan simpangan baku < 6; piramida 3 tingkat (÷4, ÷2, penuh), cari ±3 per tingkat dengan SAD, sub-piksel parabola di tingkat penuh; model similaritas x' = a·x − b·y + tx, y' = b·x + a·y + ty (koordinat terpusat) dengan kuadrat terkecil, lalu 3 putaran buang sisa > 1,0 px; `local` dari sisa yang besar (> 1,5 px) bila ≥ 3 blok dan ≥ 5% blok.

### Task 2: Kalimat gerak kamera dan objek

**Files:** Create `crates/vbridge-core/src/camera.rs`.

**Interfaces:** Consumes `GlobalMotion`. Produces `pub struct MotionSample { pub t_s: f64, pub m: GlobalMotion }`, `pub struct MotionText { pub camera: Option<String>, pub objects: Option<String> }`, `pub fn describe(samples: &[MotionSample], start_s: f64, end_s: f64, w: usize, h: usize, screen: bool) -> MotionText`. Sampel di `t_s` adalah pasang (t_s − 0,25, t_s); sampel pertama shot (t_s < start_s + 0,25 − ε) dibuang.

Ambang (laju per detik, fps proxy 4): geser |−dx/w·4| ≥ 0,04 lebar/s (pelan < 0,10, cepat ≥ 0,25); tilt sama dengan h; zoom |ln(scale)·4| ≥ 0,02/s (cepat ≥ 0,10); putar ≥ 3°/s; pasang dengan valid < 0,2 = tak diketahui; camera dihapus bila > 50% tak diketahui. Label pasang dihaluskan mayoritas jendela 5, run < 1 s digabung ke tetangga, frasa digabung dengan ", lalu ". Frasa: `statis`, `geser ke kanan|kiri`, `tilt ke atas|bawah`, `geser ke kanan dan ke atas` (diagonal), `zoom in|out`, `berputar searah|berlawanan arah jarum jam`, ditambah ` pelan|cepat`; goyang (rerata |laju − laju dihaluskan| ≥ 0,05 lebar/s) menambah `, goyang (kamera genggam)`. Mode layar: `layar diam`, `layar digulir ke bawah|atas` (konten naik = gulir ke bawah), `layar digeser ke kanan|kiri`, `tampilan diperbesar|diperkecil`. Objek: `local` ada di ≥ 30% pasang valid → `ada objek bergerak di kiri|tengah|kanan frame` + `, ke arah kanan|kiri|atas|bawah` bila |v| ≥ 0,05 lebar/s.

Tes: `static_shot`, `slow_pan_right`, `fast_pan_left`, `tilt_up`, `zoom_in_after_static` ("statis, lalu zoom in pelan"), `screen_scroll_down`, `untextured_segment_has_no_camera`, `cut_pair_is_ignored`, `object_on_the_right`, `shaky_handheld`.

### Task 3: Gerak masuk proxy, timeline 0.3, pack

**Files:** Modify `visual.rs` (`FrameStat.motion: Option<GlobalMotion>`), `adaptive.rs`, `timeline.rs` (`SCHEMA_VERSION_ADAPTIVE = "0.3"`, `Segment.camera`, `Segment.objects_motion`), `pack.rs` (header segmen: `, profil <p>` tidak ditambah; baris `Kamera: …` dan `Gerak objek: …` setelah header), tes `adaptive_it.rs`, fixture baru di `tests/common/mod.rs`: `pan_right.mp4` (crop 320×180 bergerak +40 px/s di gambar mandelbrot 960×540, 4 s), `zoom_in.mp4` (zoompan 1,0→1,3 dalam 4 s), `static_texture.mp4`.

Tes: `pan_video_says_pan_right`, `zoom_video_says_zoom_in`, `static_video_says_static`, `timeline_version_is_0_3`, pack `camera_text_is_in_payload`.

### Task 4: Inti OCR tanpa model

**Files:** Create `crates/vbridge-core/src/ocr.rs`.

**Interfaces:** Produces `pub struct OcrLine { pub text: String, pub bbox: [u32; 4] }` (x0,y0,x1,y1 piksel gambar), `pub trait TextReader: Send + Sync { fn read(&self, rgb: &image::RgbImage) -> Result<Vec<OcrLine>>; }`, `pub fn ocr_candidate(gray: &[u8], w: usize, h: usize) -> bool` (petak 4×4, kepadatan tepi maks ≥ `OCR_TILE_EDGES` yang dikalibrasi), `pub fn clean_line(s: &str) -> Option<String>` (≥ 2 karakter alfanumerik, ≥ 50% alfanumerik), `pub fn normalize(s) -> String`, `pub fn similar(a, b) -> bool` (rasio Levenshtein ≥ 0,85 pada teks ternormalisasi), `pub struct FrameText { pub t_s: f64, pub segment: usize, pub lines: Vec<OcrLine> }`, `pub struct Deduped { pub per_segment: Vec<Vec<ScreenText>>, pub persistent: Vec<String> }`, `pub fn dedupe(frames: &[FrameText], n_segments: usize) -> Deduped`. Teks yang muncul di ≥ 50% frame ber-OCR dan ≥ 3 segmen (dengan ≥ 4 frame ber-OCR) pindah ke `persistent`; selain itu baris yang mirip baris yang sudah dikeluarkan sebelumnya dibuang.

`ScreenText { t_s: f64, text: String, bbox: [u32;4] }` didefinisikan di `timeline.rs`.

Tes: `garbage_lines_are_dropped`, `similar_ignores_case_punctuation_and_small_ocr_errors`, `repeated_line_kept_once_at_first_time`, `persistent_text_moves_to_media`, `flat_frame_is_not_candidate`, `lower_third_frame_is_candidate`.

### Task 5: Pembaca ocrs (fitur `ocr`)

**Files:** Create `crates/vbridge-core/src/ocrs_reader.rs`; Cargo features `ocr = ["dep:ocrs", "dep:rten"]` di core dan CLI.

**Interfaces:** `pub struct OcrsReader` dengan `pub fn new(det: &Path, rec: &Path) -> Result<Self>` (path salah → `Error::NotFound`; model rusak → `Error::Model`), `impl TextReader`. `Rect` ocrs memakai (y, x): ubah ke (x0,y0,x1,y1).

Tes (`ocr_it.rs`, dilewati tanpa env): `reads_lower_third`, `missing_model_is_reported`.

### Task 6: OCR masuk pipeline

**Files:** `adaptive.rs` (`Engines.ocr: Option<&dyn TextReader>`), `timeline.rs` (`Segment.on_screen_text`, `MediaSection.persistent_text`), `pack.rs` (baris `Teks layar:` per segmen, kalimat teks tetap di pengantar), CLI `--ocr-det-model`, `--ocr-rec-model`.

Frame kandidat dibaca dari JPEG yang sudah diambil; bila sisi panjangnya < 1024, frame diambil ulang 1280 px ke file sementara di `out_dir` lalu dihapus. Bbox diskalakan ke ukuran tampilan video. Tes `ocr_reads_text_video_with_fake_reader` (pembaca palsu mengembalikan baris tetap → dedupe, bbox terskala), `no_reader_means_no_on_screen_text`.

### Task 7: Inti pembeda pembicara

**Files:** Create `crates/vbridge-core/src/fbank.rs` (FFT radix-2 sendiri, fbank Kaldi 80 mel: 25 ms/10 ms, Povey… sesuai opsi: jendela `hamming` untuk WeSpeaker, praemfasis 0,97, buang DC, snip edges, log daya, mel 20 Hz..8 kHz), `crates/vbridge-core/src/diarize.rs`.

**Interfaces:** `pub fn fbank(samples: &[f32], opts: &FbankOpts) -> Vec<[f32; 80]>`, `pub fn mfcc_from_fbank(…) -> Vec<[f32; 20]>`; `pub trait SpeakerEmbedder: Send + Sync { fn embed(&self, pcm16k: &[f32]) -> Result<Vec<f32>>; fn threshold(&self) -> f32; }`; `pub struct MfccEmbedder`; `pub struct Turn { pub start_s: f64, pub end_s: f64, pub speaker: usize }`; `pub fn diarize(pcm: &[f32], spans: &[SpeechSpan], emb: &dyn SpeakerEmbedder, num_speakers: Option<usize>) -> Result<Vec<Turn>>` (jendela 1,5 s langkah 0,75 s di dalam rentang ucapan, AHC rerata kosinus, cluster < 1 s total digabung ke terdekat (diubah dari 1,5 s saat implementasi), label urut kemunculan); `pub fn label_transcript(…)`; `pub fn speaker_summary(…)`.

Tes: `fft_matches_dft`, `fbank_matches_kaldi_reference` (fixture `tests/data/fbank_ref.json` dari `kaldi-native-fbank` untuk sinyal chirp deterministik, toleransi 1e-2), `two_flite_voices_are_two_speakers` (kal dan slt bergantian, akurasi waktu ≥ 85%), `single_voice_is_one_speaker`, `num_speakers_forces_count`, `labels_follow_first_appearance`.

### Task 8: Embedding CAM++ (fitur `onnx`)

**Files:** `crates/vbridge-core/src/speaker_onnx.rs`. `CamEmbedder::new(model: &Path)`: fbank hamming dari sampel ×32768, CMN, masukan `feats [1,T,80]`, keluaran `embs [1,512]`. Tes (`onnx_it.rs`): `cam_embedding_matches_python` (kosinus ≥ 0,99 terhadap embedding onnxruntime Python untuk satu ucapan flite yang sama), `cam_separates_two_male_voices` (awb vs rms).

### Task 9: Pembicara masuk pipeline

**Files:** `pipeline.rs` (`AnalyzeOptions.diarize: bool`, `AnalyzeOptions.num_speakers: Option<usize>`, `Engines.speaker: Option<&dyn SpeakerEmbedder>`), `adaptive.rs`, `timeline.rs` (`Timeline.speakers: Vec<SpeakerInfo { id, speech_s }>`, `Segment.speakers: Vec<String>`), CLI `--diarize`, `--speaker-model`, `--num-speakers`.

Label per transkrip dan per segmen hanya bila ≥ 2 pembicara; `speakers` tingkat atas selalu ditulis bila diarisasi berjalan dan ada ucapan. Tes `diarize_two_voices_video`, `diarize_off_by_default`, CLI `diarize_flag`.

### Task 10: Anggaran, ukur, README, review

- `phase1_equivalent_budget` memakai teks tanpa bidang Fase 3; bawaan = max(itu, teks penuh / 0,9). Tes `default_budget_with_phase3_text_never_fails`, `phase3_text_trades_images_not_tokens`.
- Ukur token per menit pada video campuran (Fase 1, Fase 2, Fase 3) dan tulis di README bersama yang belum teruji (Gerbang 1–3 dengan video asli dan API).
- clippy `-D warnings`, fmt, semua kombinasi fitur; review subagen; salin ke `/mnt/project-files/video-bridge`.
