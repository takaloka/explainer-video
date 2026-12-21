# Fase 1 Bridge Video ke Token — Rencana Implementasi

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Satu CLI Rust (`vbridge`) yang mengubah file video menjadi `timeline.json` + folder frame JPEG, lalu menyusun payload Claude Messages API dari hasil itu.

**Architecture:** Workspace dua crate: `vbridge-core` (pustaka, semua logika) dan `vbridge-cli` (biner tipis). Semua kerja media memanggil biner `ffmpeg`/`ffprobe` lewat `std::process::Command` (tanpa ffmpeg-next, tanpa OpenCV). Transkripsi lewat trait `Transcriber`; implementasi whisper-rs ada di balik fitur Cargo `whisper`. Logika murni (parser, aturan waktu, perakitan) dipisah dari pemanggilan proses agar bisa diuji unit; pemanggilan proses diuji integrasi dengan video uji yang dibuat ffmpeg lavfi saat tes berjalan.

**Tech Stack:** Rust 1.97 (edisi 2024), FFmpeg 6.1 CLI, serde/serde_json, thiserror, sha2, base64, clap, anyhow, whisper-rs 0.16 (opsional), image + assert_cmd + tempfile (dev).

**Spec:** Claude Doc "Arsitektur bridge video ke token berbasis Rust" (https://claude.ai/artifact/2xPJcAH7eaPXM7qZ4xMySW). Fase 1 menurut roadmap dokumen itu: probe + audio 16 kHz, Whisper bercap waktu, shot via scdet, 1 frame per shot, timeline.json, kirim ke Claude. Gerbang 1: transkrip dan shot benar di video uji.

## Global Constraints

- Semua waktu dalam detik (float) dari awal file (titik nol = `format.start_time`), dibulatkan 3 desimal di JSON.
- Bidang kosong dihapus dari JSON, bukan `null` (`skip_serializing_if`).
- `version` timeline = `"0.1"`.
- Audio untuk Whisper: PCM f32 16 kHz mono.
- Deteksi shot: filter `scdet`, ambang bawaan 10.
- Segmen mengikuti shot; shot > 30 s dipecah menjadi jendela yang sama panjang, masing-masing ≤ 30 s.
- Sisi panjang frame bawaan 768 px; tidak pernah memperbesar gambar.
- Token gambar Claude diperkirakan dengan rumus di dokumen arsitektur (dicek ulang di dokumentasi Claude saat Task 7).
- Tidak ada nama/ID model yang ditulis mati di kode; `--model` wajib diisi pengguna.
- Bebas warning: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test` hijau.

## Review Focus

1. **Video tanpa jalur audio** → timeline tetap jadi, tanpa transkrip, tanpa error (Task 4, Task 8).
2. **File yang cap waktunya tidak mulai dari 0 (MPEG-TS)** → potongan shot dan frame tetap di detik yang benar dari awal file (Task 5, Task 6).
3. **Metadata rotasi ponsel** → lebar/tinggi tampilan ditukar, frame keluar tegak (Task 2, Task 6).
4. **Audio yang mulai lebih lambat dari video** → transkrip tidak bergeser (PCM diberi hening di depan) (Task 4).
5. **File yang bukan video / tidak ada** → pesan error jelas yang menyebut file dan stderr ffmpeg, bukan panic (Task 2, Task 8).

---

### Task 1: Kerangka workspace + pemanggil proses

**Files:** `Cargo.toml`, `crates/vbridge-core/{Cargo.toml,src/lib.rs,src/error.rs,src/cmd.rs}`, `crates/vbridge-cli/{Cargo.toml,src/main.rs}`, `.gitignore`, `crates/vbridge-core/tests/common/mod.rs`

**Interfaces — Produces:**
- `enum Error { Io(std::io::Error), ToolMissing{tool:String}, CommandFailed{cmd:String, code:Option<i32>, stderr:String}, Parse(String), Json(serde_json::Error), NoVideoStream(PathBuf), NotFound(PathBuf) }`, `type Result<T>`
- `cmd::run(program:&str, args:&[&OsStr]) -> Result<Vec<u8>>` (stdout; gagal → `CommandFailed` dengan 4 KB terakhir stderr; biner tak ada → `ToolMissing`)
- tes: `common::fixture(name) -> PathBuf` membuat video uji sekali per proses di `CARGO_TARGET_TMPDIR`

- [ ] Tes: `run_returns_stdout` (`echo hi` → `b"hi\n"`), `run_reports_failure_with_stderr` (`sh -c "echo oops >&2; exit 3"` → `CommandFailed{code:Some(3), stderr berisi "oops"}`), `run_reports_missing_tool` (`tidak-ada-xyz` → `ToolMissing`)
- [ ] Lihat merah, implementasi, lihat hijau, fmt + clippy, commit

### Task 2: M0 Probe

**Files:** `src/probe.rs`, `tests/probe_it.rs`, `tests/data/ffprobe_*.json`

**Interfaces — Produces:**
- `struct MediaInfo { duration_s:f64, start_time_s:f64, fps:Option<f64>, vfr:bool, width:u32, height:u32, rotation:i32, video_codec:String, audio_tracks:u32 }` + `fn display_dims(&self)->(u32,u32)` (tukar bila rotasi ±90/270)
- `fn parse_ffprobe(json:&str) -> Result<MediaInfo>` (murni), `fn probe(path:&Path) -> Result<MediaInfo>` (memanggil `ffprobe -v error -count_packets -show_format -show_streams -print_format json`)
- `fn parse_rate("30000/1001") -> Option<f64>`; `"0/0"` → `None`

Aturan: rotasi dari `side_data_list[].rotation` lalu `tags.rotate`, dinormalkan ke 0/90/180/270. fps = `avg_frame_rate`, atau `nb_read_packets/durasi` bila avg tidak ada. `vfr` = beda relatif `r_frame_rate` vs fps tersebut > 2%. Durasi = `format.duration`, cadangan durasi stream terpanjang. Tidak ada stream video → `NoVideoStream`.

- [ ] Tes unit dengan JSON contoh: rate pecahan, rotasi -90 → 270 dan dimensi tukar, avg 0/0 dihitung dari paket, vfr terdeteksi, tanpa video → error
- [ ] Tes integrasi: `three_scenes.mp4` (6 s, 320x240, 25 fps, 1 audio), `rotated.mp4` (rotasi 90 → display 240x320), `no_audio.mp4` (audio_tracks 0), `offset.ts` (start_time ≈ 1,43), `vfr.mkv` (vfr true), file teks → `CommandFailed`, path tak ada → `NotFound`
- [ ] merah → hijau → commit

### Task 3: Fixture video uji

Dibuat di Task 2 (dipakai bersama). `common::fixture` membuat: `three_scenes.mp4` (testsrc 2 s, merah 2 s, smptebars 2 s, sine 440 Hz), `no_audio.mp4`, `silent_audio.mp4` (anullsrc), `late_audio.mp4` (audio mulai 1 s setelah video, `-itsoffset 1`), `rotated.mp4` (`-display_rotation 90`, salinan stream), `offset.ts` (mpeg2 + mp2), `vfr.mkv` (1 s 30 fps + 1 s 10 fps, passthrough), `long_shot.mp4` (65 s satu adegan, 64x48, untuk pemecahan segmen).

### Task 4: M2 Audio + trait Transcriber

**Files:** `src/audio.rs`, `src/transcribe.rs`, `tests/audio_it.rs`

**Interfaces — Produces:**
- `fn extract_pcm16k(path:&Path) -> Result<Option<Vec<f32>>>` — `None` bila tidak ada jalur audio. ffmpeg `-vn -ac 1 -ar 16000 -af aresample=async=1:first_pts=0 -f f32le -`
- `fn peak_dbfs(pcm:&[f32]) -> f32` (kosong → `f32::NEG_INFINITY`), `const SILENCE_DBFS: f32 = -60.0`
- `struct TranscriptSegment { start_s:f64, end_s:f64, text:String, speaker:Option<String> }`
- `trait Transcriber: Send + Sync { fn transcribe(&self, pcm16k:&[f32]) -> Result<Vec<TranscriptSegment>>; }`
- `fn transcribe_if_audible(pcm:&[f32], t:&dyn Transcriber) -> Result<Vec<TranscriptSegment>>` — lewati Whisper bila puncak < -60 dBFS (cegah teks karangan saat hening)

- [ ] Tes unit: peak sinus amplitudo 0,5 ≈ -6,02 dB; hening → lewati (fake transcriber menghitung panggilan = 0); bersuara → dipanggil 1 kali
- [ ] Tes integrasi: `three_scenes.mp4` → 96000 ± 1600 sampel, puncak > -10 dB; `no_audio.mp4` → `None`; `silent_audio.mp4` → puncak < -60; `late_audio.mp4` → detik pertama hening (puncak < -60), detik kedua bersuara
- [ ] merah → hijau → commit

### Task 5: M3 Deteksi shot

**Files:** `src/shots.rs`, `tests/shots_it.rs`

**Interfaces — Produces:**
- `struct Shot { id:u32, start_s:f64, end_s:f64 }`
- `fn parse_scdet(output:&str) -> Vec<f64>` — ambil `pts_time` dari baris `frame:` yang diikuti `lavfi.scd.time=`
- `fn shots_from_cuts(cuts:&[f64], duration_s:f64) -> Vec<Shot>` — urutkan, buang potongan < 0,25 s dari tepi atau dari potongan sebelumnya, id mulai 0
- `fn detect_cuts(path:&Path, threshold:f64) -> Result<Vec<f64>>` — `-an -vf scale=160:-2,scdet=threshold=T,metadata=mode=print:file=- -f null -`

- [ ] Tes unit: parser pada keluaran contoh; tanpa potongan → 1 shot penuh; potongan di 0,1 dan di durasi-0,1 dibuang; potongan berdekatan digabung
- [ ] Tes integrasi: `three_scenes.mp4` → potongan ≈ [2,0; 4,0] (±0,1); `offset.ts` → sama (titik nol benar); `long_shot.mp4` → tidak ada potongan
- [ ] merah → hijau → commit

### Task 6: M6 Frame (1 per segmen)

**Files:** `src/frames.rs`, `tests/frames_it.rs`

**Interfaces — Produces:**
- `fn target_dims(w:u32, h:u32, long_side:u32) -> (u32,u32)` — skala proporsional, genap, tidak memperbesar, minimal 2
- `fn extract_frame(path:&Path, t_s:f64, dims:(u32,u32), out:&Path) -> Result<()>` — `-ss t -i path -frames:v 1 -vf scale=W:H -q:v 3 -y out`; file tidak terbentuk → `Error::Parse`

- [ ] Tes unit `target_dims`: 1920x1080@768 → 768x432; 320x240@768 → 320x240; 1080x1920@512 → 288x512; 641x361@320 → 320x180 (genap)
- [ ] Tes integrasi (warna piksel tengah dengan crate `image`): `three_scenes.mp4` t=3,0 → merah; `offset.ts` t=3,0 → merah; `rotated.mp4` → JPEG 240x320
- [ ] merah → hijau → commit

### Task 7: M9 Timeline + M10 payload Claude

**Files:** `src/timeline.rs`, `src/pack.rs`

**Interfaces — Produces:**
- `struct Timeline { version, media: MediaSection, segments: Vec<Segment> }`, `struct MediaSection { file, sha256, duration_s, fps?, vfr, width, height, rotation, audio_tracks }`, `struct Segment { id, start_s, end_s, shot_id, frames: Vec<FrameRef>, transcript: Vec<TranscriptSegment> }`, `struct FrameRef { t_s, path, w, h, reason }`
- `fn split_shots(shots:&[Shot], max_len:f64) -> Vec<(u32 /*shot_id*/, f64, f64)>`
- `fn assign_transcript(windows, transcript) -> Vec<Vec<TranscriptSegment>>` — per titik tengah segmen ucapan; titik tengah = akhir video masuk segmen terakhir
- `fn sha256_file(path) -> Result<String>`
- `fn estimate_image_tokens(w,h) -> u32`, `fn build_claude_request(tl:&Timeline, dir:&Path, model:&str, prompt:&str, max_tokens:u32, max_images:usize) -> Result<(serde_json::Value, PackStats)>`

- [ ] Baca skill claude-api untuk format blok gambar base64 dan rumus token gambar sebelum menulis tes pack
- [ ] Tes: pemecahan 65 s → 3 jendela 21,667 s; 30 s tepat → 1; penugasan transkrip per titik tengah; JSON tidak berisi `null`, waktu 3 desimal, `fps` hilang bila `None`; payload berisi teks dan gambar berselang-seling sesuai urutan waktu, gambar dipangkas rata ke `max_images`, estimasi token benar
- [ ] merah → hijau → commit

### Task 8: Pipeline + CLI + whisper + README

**Files:** `src/pipeline.rs`, `crates/vbridge-cli/src/main.rs`, `crates/vbridge-cli/tests/cli.rs`, `src/whisper.rs` (fitur `whisper`), `README.md`

**Interfaces — Produces:**
- `struct AnalyzeOptions { long_side:u32 /*768*/, scene_threshold:f64 /*10*/, max_segment_s:f64 /*30*/ }`
- `fn analyze(input:&Path, out_dir:&Path, opts:&AnalyzeOptions, transcriber:Option<&dyn Transcriber>) -> Result<Timeline>` — jalur audio dan visual di dua thread (`std::thread::scope`), tulis `timeline.json` + `frames/NNNNNN.jpg`
- CLI: `vbridge analyze <video> -o <dir> [--whisper-model PATH --language id] [--long-side] [--scene-threshold]`; `vbridge pack <dir> --model ID [--prompt] [--max-images 100] [--max-tokens 4096] -o payload.json`

- [ ] Tes pipeline dengan fake transcriber: `three_scenes.mp4` → 3 segmen, 3 frame ada di disk, transkrip palsu masuk segmen benar; `no_audio.mp4` → tanpa transkrip; `long_shot.mp4` → 3 segmen
- [ ] Tes CLI (assert_cmd): analyze lalu pack menghasilkan payload JSON valid; file tak ada → exit ≠ 0 dengan pesan menyebut path
- [ ] `cargo build --features whisper` lulus (model ggml tidak bisa diunduh di lingkungan ini → transkripsi asli tidak diuji ujung ke ujung, dicatat di README)
- [ ] README bahasa Indonesia: syarat, build, jalankan, tes, apa yang belum
- [ ] fmt + clippy + test penuh, commit, salin ke folder proyek
