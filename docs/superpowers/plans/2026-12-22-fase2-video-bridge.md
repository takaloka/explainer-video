# Fase 2 bridge video ke token (adaptif) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Membuat `vbridge analyze` memilih frame sesuai jenis isi tiap shot (profil per shot) dan `vbridge pack` memangkas isi sesuai anggaran token.

**Architecture:** Fase 1 tetap utuh dan menjadi mode `fixed` (bawaan pustaka). Mode `adaptive` menambah: VAD dan rasio bicara di jalur audio; satu decode proxy abu-abu yang dialirkan (selisih frame, dHash, kepadatan tepi) dan deteksi wajah di jalur visual; aturan klasifikasi profil per shot; sampler adaptif; pemangkas token di pengemas. Model ONNX (Silero VAD, UltraFace) berada di balik fitur Cargo `onnx` dan trait, sehingga tes memakai detektor palsu dan build bawaan tidak butuh ONNX Runtime.

**Tech Stack:** Rust 1.88+, FFmpeg/ffprobe sebagai proses, `ort` 2.0.0-rc.13 (`load-dynamic`, opsional), `image` 0.25 (resize JPEG saat pangkas).

**Spec:** Claude Doc "Arsitektur bridge video ke token berbasis Rust" (https://claude.ai/artifact/2xPJcAH7eaPXM7qZ4xMySW), bagian "Profil per jenis video", "Anggaran token", "Roadmap" Fase 2: VAD + rasio bicara, gerak: selisih frame, wajah via ort, aturan klasifikasi, sampler adaptif, pemangkas token. Gerbang 2: token per menit turun, jawaban tetap benar.

## Global Constraints

- Semua 106 tes Fase 1 tetap lulus; perilaku `AnalyzeOptions::default()` dan `build_claude_request` tidak berubah. Perubahan pada tes lama hanya mekanis (literal struct mendapat `..Default::default()`).
- Timeline mode fixed tetap `"version": "0.1"`; mode adaptive menulis `"version": "0.2"` (bidang baru: `media.dominant_profile`, `segments[].profile`, `segments[].features`). Pack membaca keduanya.
- Bidang kosong dihapus, bukan `null`; waktu dibulatkan ke milidetik.
- Video resolusi penuh tidak di-decode utuh: satu proxy abu-abu lebar 160 px, 4 fps, dialirkan (tidak ditampung).
- Tidak ada unduhan saat build atau tes. Tes model asli hanya jalan bila `VBRIDGE_ORT_LIB`, `VBRIDGE_SILERO_MODEL`, `VBRIDGE_FACE_MODEL` diisi; selain itu dilewati dengan pesan.
- Profil (nama JSON): `talking_head`, `cinematic`, `motion_graphics`, `screen_recording`, `action`, `music`.
- Sisi panjang frame per profil: talking_head 512, cinematic 768, motion_graphics 1024, screen_recording 1280, action 640, music 768. `--long-side` memaksa satu ukuran.
- Prioritas frame (pemangkas): `awal_shot` 4 > `perubahan_visual` 3 > `puncak_gerak`, `tengah_shot`, `akhir_shot`, `tengah_segmen`, `akhir_video` 2 > `interval_*` 1.
- Anggaran: 10% disisihkan untuk prompt dan jawaban; teks masuk dulu; bila frame tidak muat, turunkan satu tingkat resolusi (tingkat 1280, 1024, 768, 512; minimal 512) sebelum membuang, kecuali `screen_recording`.

## Review Focus

1. Video tanpa audio atau audio hening: rasio bicara tidak ada (bukan 0) dan profil tetap diputuskan dari aturan visual. → Task 6 tes `no_audio_still_gets_a_visual_profile`.
2. Shot sangat pendek (< 0,5 s) atau tanpa frame proxy: fitur tetap terisi (gerak 0) dan segmen tetap punya minimal satu frame. → Task 5 `shot_without_proxy_frames_has_zero_motion`, Task 7 `every_window_gets_a_frame`.
3. Audio lebih panjang dari video: frame pilihan sampler tidak melewati akhir jalur video (`akhir_video`). → Task 7 `picks_never_pass_video_end`.
4. Anggaran terlalu kecil bahkan untuk teks: pesan galat jelas berisi jumlah token yang dibutuhkan, bukan payload rusak. → Task 8 `budget_smaller_than_text_is_an_error`.
5. Model ONNX salah atau runtime tidak ada: galat jelas yang menyebut path, bukan panik. → Task 3/4 tes `missing_model_is_reported`.

---

### Task 1: Pemanggil proses yang dialirkan

**Files:** Modify `crates/vbridge-core/src/cmd.rs`

**Interfaces:** Produces `pub fn run_stream(program: &str, args: &[&OsStr], chunk: usize, on_chunk: impl FnMut(&[u8]) -> Result<()>) -> Result<()>`: memanggil `on_chunk` untuk tiap potongan tepat `chunk` byte dari stdout (sisa yang tidak penuh dibuang); stderr ditampung ekor 4096 byte seperti `run`.

- [ ] Tes `run_stream_delivers_exact_chunks` (`printf abcdefg` dengan chunk 3 → `["abc","def"]`), `run_stream_reports_failure` (`sh -c 'echo oops >&2; exit 3'` → `CommandFailed` berisi "oops"), `run_stream_propagates_callback_error`.
- [ ] Gagal → implementasi (stderr dibaca di thread terpisah agar pipa tidak macet) → lulus → commit.

### Task 2: VAD energi dan rasio bicara

**Files:** Create `crates/vbridge-core/src/vad.rs`; test fixture di `tests/common/mod.rs` (`speech.mp4`: flite 2 kalimat + video abu-abu; `chord.mp4`: akor sinus 220/277/330 Hz 6 s); Create `tests/vad_it.rs`.

**Interfaces:** Produces
- `pub struct SpeechSpan { start_s: f64, end_s: f64 }` (serde, r3)
- `pub trait VoiceDetector: Send + Sync { fn detect(&self, pcm16k: &[f32]) -> Result<Vec<SpeechSpan>>; }`
- `pub fn spans_from_flags(flags: &[bool], frame_s: f64, min_speech_s: f64, min_gap_s: f64) -> Vec<SpeechSpan>` (gabung celah < min_gap, buang ucapan < min_speech)
- `pub fn speech_ratio(spans: &[SpeechSpan], start_s: f64, end_s: f64) -> f32`
- `pub fn rms_dbfs(pcm16k: &[f32], start_s: f64, end_s: f64) -> Option<f32>`
- `pub struct EnergyVad;` impl `VoiceDetector`: frame 20 ms, jendela 0,5 s; jendela dianggap bicara bila energi di atas `max(lantai+12 dB, -50 dBFS)` dan rasio frame berenergi rendah (LSTER, di bawah 50% rerata energi jendela) ≥ 0,15. Ucapan bermodulasi suku kata; nada dan derau stabil tidak.
- [ ] Tes unit: `flags_merge_short_gaps_and_drop_blips`, `ratio_counts_overlap_only`, `rms_of_half_sine_is_minus_9_db`, `silence_has_no_speech`.
- [ ] Tes integrasi: `energy_vad_finds_flite_speech` (rasio dalam rentang ucapan ≥ 0,6, sebelum 2 s ≈ 0), `energy_vad_ignores_steady_chord_and_noise` (rasio < 0,1).
- [ ] Gagal → implementasi → lulus → commit.

### Task 3: Runtime ONNX dan Silero VAD (fitur `onnx`)

**Files:** Create `crates/vbridge-core/src/onnx.rs`, `crates/vbridge-core/src/silero.rs`; Modify `Cargo.toml` (workspace dep `ort = { version = "=2.0.0-rc.13", default-features = false, features = ["load-dynamic", "std"] }`, fitur `onnx = ["dep:ort"]` di core, `onnx = ["vbridge-core/onnx"]` di CLI); Test `tests/onnx_it.rs`.

**Interfaces:** Produces `pub fn init_runtime(lib: Option<&Path>) -> Result<()>` (sekali; tanpa path pakai `ORT_DYLIB_PATH`), `pub struct SileroVad` dengan `SileroVad::new(model: &Path) -> Result<Self>` dan impl `VoiceDetector`: potongan 512 sampel + konteks 64 sampel, state `[2,1,128]`, ambang 0,5, frame 32 ms, lalu `spans_from_flags(.., 0.25, 0.1)`. Galat baru `Error::Model(String)`.
- [ ] Tes `missing_model_is_reported` (selalu jalan), `silero_finds_flite_speech` dan `silero_ignores_chord` (jalan bila variabel lingkungan ada). Rujukan: Python onnxruntime memberi 53,6% frame bicara pada `speech.f32` (ucapan mulai 2,24 s).
- [ ] Gagal → implementasi → lulus (dengan dan tanpa `--features onnx`) → commit.

### Task 4: Deteksi wajah UltraFace (fitur `onnx`)

**Files:** Create `crates/vbridge-core/src/faces.rs` (trait, NMS, pemilihan per shot; selalu dikompilasi) dan bagian `UltraFace` di balik `#[cfg(feature = "onnx")]`; Test `tests/onnx_it.rs`.

**Interfaces:** Produces
- `pub struct FaceBox { x1, y1, x2, y2, score: f32 }` (koordinat ternormalisasi 0..1), `fn area(&self) -> f32`
- `pub trait FaceDetector: Send + Sync { fn detect(&self, rgb: &[u8], w: u32, h: u32) -> Result<Vec<FaceBox>>; }` (masukan RGB24 320×240)
- `pub fn nms(boxes: Vec<FaceBox>, iou: f32) -> Vec<FaceBox>`
- `pub fn grab_rgb(path: &Path, stream: usize, t_s: f64) -> Result<Vec<u8>>` (ffmpeg `-ss`, `scale=320:240,format=rgb24`, rawvideo)
- `pub struct FaceStats { faces: u32, largest_area: f32 }`, `pub fn face_stats(det: &dyn FaceDetector, path, stream, times: &[f64]) -> Result<FaceStats>` (median jumlah, median luas terbesar)
- `UltraFace::new(model) -> Result<Self>`: normalisasi `(x-127)/128`, CHW, skor kelas 1 > 0,7, NMS IoU 0,3.
- [ ] Tes unit: `nms_keeps_best_of_overlapping`, `face_stats_uses_median`. Tes model: `ultraface_finds_one_face_in_astronaut` (gambar dari `VBRIDGE_FACE_IMAGE`), `ultraface_finds_none_in_test_pattern`, `missing_model_is_reported`.
- [ ] Gagal → implementasi → lulus → commit.

### Task 5: Proxy dan fitur visual per shot

**Files:** Create `crates/vbridge-core/src/visual.rs`; Test unit di file itu + `tests/visual_it.rs`; fixture baru `text_page.mp4` (drawtext statis, ganti teks di 3 s, 6 s), `pan.mp4` (testsrc 1280 dipotong bergeser 200 px/s, 4 s), `promo.mp4` (drawtext besar bergerak, angka berganti 3×/s, 4 s).

**Interfaces:** Produces
- `pub const PROXY_WIDTH: u32 = 160; pub const PROXY_FPS: f64 = 4.0;`
- `pub struct FrameStat { t_s: f64, diff: f32, hash: u64, edges: f32 }` (diff = rerata |selisih| ke frame sebelumnya / 255; frame pertama 0)
- `pub fn mean_abs_diff(a: &[u8], b: &[u8]) -> f32`, `pub fn dhash(gray: &[u8], w: usize, h: usize) -> u64`, `pub fn hamming(a: u64, b: u64) -> u32`, `pub fn edge_density(gray, w, h) -> f32` (gradien maks-x/y > 48)
- `pub fn proxy_stats(path: &Path, info: &MediaInfo) -> Result<Vec<FrameStat>>` (ffmpeg `fps=4,scale=160:H,setsar=1,format=gray`, H dari ukuran tampilan, `run_stream`)
- `pub struct VisualStats { motion: f32, change_rate: f32, text_density: f32 }`, `pub fn shot_visual(stats: &[FrameStat], start_s: f64, end_s: f64) -> VisualStats` (diff frame pertama dalam shot diabaikan karena melintasi potongan; change_rate = porsi diff > 0,02)
- [ ] Tes unit: `identical_frames_have_zero_diff`, `dhash_is_stable_and_differs_for_different_images`, `edge_density_of_flat_is_zero`, `shot_without_proxy_frames_has_zero_motion`, `first_frame_of_shot_is_ignored`.
- [ ] Tes integrasi: `pan_has_high_motion` (≥ 0,08), `text_page_is_still_and_dense` (motion < 0,006, text ≥ 0,06), `promo_changes_often` (change_rate ≥ 0,5), `stats_cover_duration_at_4fps` (three_scenes: 24 ± 1 frame).
- [ ] Gagal → implementasi → lulus → commit.

### Task 6: Klasifikasi profil

**Files:** Create `crates/vbridge-core/src/profile.rs`.

**Interfaces:** Produces `pub enum Profile` (serde snake_case, nama di Global Constraints), `impl Profile { fn long_side(self) -> u32 }`, `pub struct ShotFeatures { duration_s: f64, visual: VisualStats, faces: Option<FaceStats>, speech_ratio: Option<f32>, audio_dbfs: Option<f32> }`, `pub fn classify(f: &ShotFeatures) -> Profile`, `pub fn dominant(items: &[(Profile, f64)]) -> Option<Profile>` (bobot durasi; seri → urutan enum).

Aturan berurutan (konstanta publik): musik = bicara < 0,1 dan audio ≥ -30 dBFS, lalu aturan visual 2/4/5 dicoba dulu dan musik hanya bila tak ada yang cocok; layar = gerak < 0,006 dan teks 0,06–0,35; talking head = bicara > 0,6, gerak < 0,03, dan (wajah tepat 1 dengan luas ≥ 0,04, atau wajah tidak diketahui dan shot > 8 s); motion graphics = teks 0,06–0,35 dan change_rate ≥ 0,5; aksi = gerak ≥ 0,08; selain itu cinematic.
- [ ] Tes satu per aturan + `music_with_visual_text_motion_is_motion_graphics`, `no_audio_still_gets_a_visual_profile`, `two_faces_is_not_talking_head`, `dominant_weights_by_duration`, `profile_json_names`.
- [ ] Gagal → implementasi → lulus → commit.

### Task 7: Sampler adaptif dan pipeline mode adaptive

**Files:** Create `crates/vbridge-core/src/sampler.rs`; Modify `pipeline.rs`, `timeline.rs` (bidang 0.2, `Default` pada struct), `transcribe.rs` tidak berubah; Test `tests/adaptive_it.rs`.

**Interfaces:**
- `pub struct Pick { t_s: f64, reason: &'static str }`, `pub fn reason_priority(reason: &str) -> u8`
- `pub fn plan_picks(start_s, end_s, profile: Profile, stats: &[FrameStat], video_end_s: f64) -> Vec<Pick>`: talking_head = awal (+0,5 s) + tiap 10 s; cinematic/music = shot ≤ 4 s tengah, selain itu awal/tengah/akhir (akhir = selesai − 0,5 s); motion_graphics = awal + frame proxy dengan diff ≥ 0,02, paling rapat 1/3 s; screen_recording = awal + saat akumulasi diff sejak pilihan terakhir ≥ 0,02, minimal tiap 5 s; action = awal + tiap 1 s + puncak diff. Lalu buang yang dHash-nya berjarak ≤ 4 dari pilihan berprioritas sama/lebih tinggi; waktu > batas video jadi `akhir_video`.
- `pipeline::Engines<'a> { transcriber: Option<&'a dyn Transcriber>, vad: Option<&'a dyn VoiceDetector>, faces: Option<&'a dyn FaceDetector> }`, `pub fn analyze_with(input, out_dir, opts, engines: &Engines) -> Result<Analysis>`; `analyze` menjadi pembungkus. `AnalyzeOptions` tambah `adaptive: bool` (bawaan false) dan `fixed_long_side: bool` (bawaan false; true = `long_side` dipakai di semua profil). `TranscriptStatus::NoSpeech` bila VAD tidak menemukan ucapan (Whisper dilewati).
- Frame mode adaptive: `frames/{segmen:06}_{k:02}.jpg`; frame lama berpola itu ikut dibersihkan; segmen tanpa pilihan mendapat `tengah_segmen`; ekstraksi paralel (≤ jumlah inti).
- [ ] Tes unit sampler: tiap profil, `picks_never_pass_video_end`, `near_duplicates_are_dropped`, `screen_picks_on_change_and_every_5s`.
- [ ] Tes integrasi: `fixed_mode_is_unchanged` (versi 0.1, tanpa profil), `adaptive_three_scenes` (0.2, profil per segmen, `dominant_profile`), `text_page_is_screen_recording_with_change_frames`, `pan_is_action_with_frame_per_second`, `talking_head_with_fake_face` (speech.mp4 + detektor palsu 1 wajah besar), `every_window_gets_a_frame`, `no_speech_skips_whisper`, `rerun_cleans_adaptive_frames`.
- [ ] Gagal → implementasi → lulus → commit.

### Task 8: Pemangkas token

**Files:** Create `crates/vbridge-core/src/budget.rs`; Modify `pack.rs` (fungsi baru), dep `image` jadi dependensi biasa core.

**Interfaces:** `pub fn clean_transcript(text: &str) -> String` (buang kata pengisi eh, em, ehm, emm, hmm, uh, um, umm, eee; satukan kata yang terulang langsung tanpa membedakan huruf besar); `pub fn priority_order(frames: &[(f64, u8)]) -> Vec<usize>` (prioritas turun, di dalam prioritas sebar merata); `pub fn next_tier(long_side: u32) -> Option<u32>`; `pack::build_claude_request_budget(timeline, dir, opts: &PackOptions, budget_tokens: u64) -> Result<(Value, PackStats)>`. `PackStats` tambah `images_downscaled: usize`, `budget_tokens: Option<u64>`, `tokens_per_min: f64`.
- [ ] Tes: `fillers_and_repeats_are_removed`, `meaningful_words_are_kept`, `priority_then_spread`, `tiers`, `budget_keeps_highest_priority_frames`, `downscale_before_drop`, `screen_recording_is_not_downscaled`, `budget_smaller_than_text_is_an_error`, `resized_image_is_valid_jpeg_with_new_size`, `old_builder_unchanged`.
- [ ] Gagal → implementasi → lulus → commit.

### Task 9: CLI, ukur gerbang 2, README

**Files:** Modify `crates/vbridge-cli/src/main.rs`, `tests/cli.rs`, `README.md`.

**Interfaces:** `analyze`: `--sampler adaptive|fixed` (bawaan adaptive), `--long-side` opsional (tanpa = per profil; mode fixed bawaan 768), `--vad-model`, `--face-model`, `--onnxruntime` (fitur `onnx`; tanpa fitur → galat yang menyebut cara build). `pack`: `--budget <token>`.
- [ ] Tes CLI: `adaptive_analyze_then_budget_pack`, `fixed_sampler_matches_phase1`, `vad_model_without_onnx_feature_says_how_to_build`.
- [ ] Ukur token per menit Fase 1 vs Fase 2 pada fixture (catat di README), `cargo clippy --all-targets -- -D warnings`, `cargo fmt --all --check`, semua tes dengan dan tanpa fitur, commit, salin ke `/mnt/project-files/video-bridge`.
