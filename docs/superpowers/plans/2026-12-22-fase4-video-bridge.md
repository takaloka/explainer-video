# Fase 4 bridge video ke token: rencana implementasi

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Membuat bridge siap dipakai luas: GPU bila ada dan cache per modul, adapter Gemini, video panjang dua tahap, crate + CLI + server HTTP, build Windows, dan Gerbang 4 ("video 1 jam selesai dalam target waktu").

**Architecture:** Semua tambahan berada di belakang opsi; perilaku bawaan dan isi `timeline.json` tidak berubah (diuji dengan membandingkan timeline semua video uji sebelum dan sesudah Fase 4). Cache adalah lapisan di sekitar modul yang mahal (transkrip, VAD, pembicara, scdet, proxy, wajah, OCR). Adapter Gemini dan tahap video panjang memakai perakit payload yang sama dengan Claude, dengan rumus token gambar per target.

**Tech Stack:** Rust 1.97 (MSRV 1.88), FFmpeg 6.1, whisper-rs 0.16, ort 2.0.0-rc.13 (load-dynamic), ureq 3 (klien HTTP untuk `send`), tiny_http 0.12 (server).

**Spec:** Claude Doc "Arsitektur bridge video ke token berbasis Rust", bagian "Anggaran token dan cara mengirim ke model", "Performa dan paralelisme", "Jebakan build dan deployment", roadmap Fase 4 dan Gerbang 4.

## Global Constraints

- "Cache per modul: kunci cache = hash file + versi modul + parameter. Mengubah ambang sampler tidak perlu mengulang transkripsi."
- "GPU bila ada: decode dengan -hwaccel (cuda, videotoolbox atau d3d11va), Whisper dengan fitur cuda/metal/vulkan, model ONNX dengan execution provider CUDA atau TensorRT."
- "Untuk video panjang (di atas sekitar 20 menit), pakai dua tahap: tahap 1 kirim ringkasan per potongan 5 menit dengan frame resolusi rendah, tahap 2 kirim ulang hanya segmen yang relevan dengan pertanyaan pada resolusi penuh."
- Gemini: "sekitar 263 token per detik video pada mode bawaan ... sekitar 100 token per detik pada resolusi rendah, dan audio 32 token per detik"; bridge mengirim video (atau potongannya) ditambah teks timeline.
- Tidak ada GPU atau kunci API di lingkungan pengembangan: jalur GPU di balik opsi/fitur dengan cadangan CPU; adapter Gemini dan `send` diuji dengan server palsu lokal. Tidak memanggil API berbayar.
- Semua 332 tes yang ada tetap hijau; clippy `-D warnings` dan fmt bersih di semua set fitur.

## Review Focus

1. Cache basi: file video sama tetapi model Whisper, bahasa atau ambang berubah harus menghitung ulang; file cache rusak tidak boleh menggagalkan analisis.
2. GPU yang diminta tetapi tidak ada (`--hwaccel cuda` tanpa driver, EP CUDA dengan ONNX Runtime CPU) harus jatuh ke CPU dengan catatan, bukan gagal.
3. Jawaban tahap 1 yang tidak berisi rentang waktu yang bisa dibaca harus memberi galat yang jelas, bukan payload kosong.
4. Server HTTP: path traversal di `/frames/`, unggahan melebihi batas, job yang gagal tetap bisa dibaca statusnya.
5. Path Windows (`C:\...`) untuk masukan ffmpeg dan folder cache bawaan per sistem operasi.

---

### Task 1: Cache per modul (`crates/vbridge-core/src/cache.rs`)
- `pub struct CacheKey { pub file_sha256: String, pub module: &'static str, pub version: u32, pub params: serde_json::Value }`, `fn digest(&self) -> String`.
- `pub struct Cache`, `Cache::open(dir) -> Result<Cache>`, `get_or_compute<T: Serialize + DeserializeOwned>(&self, key, compute) -> Result<T>`, `hits()`, `misses()`. File `<dir>/<module>/<digest>.json`, tulis atomik, file rusak dihitung ulang.
- `cache_id()` (bawaan `None` = tidak di-cache) di `Transcriber`, `VoiceDetector`, `FaceDetector`, `SpeakerEmbedder`, `TextReader`; mesin bawaan memberi id dari sha256 file model.
- `Engines.cache: Option<&Cache>`; modul yang di-cache di mode adaptive: transkrip, VAD, giliran pembicara, scdet, proxy, wajah, OCR per frame.
- Tes: hit kedua tidak memanggil `compute`; ganti parameter = miss; file rusak = hitung ulang; analisis kedua dengan transcriber penghitung tidak memanggil transkripsi lagi; ganti `scene_threshold` tidak mengulang transkrip; timeline identik dengan dan tanpa cache.
- CLI: cache bawaan di folder cache sistem (`$XDG_CACHE_HOME/vbridge`, `~/Library/Caches/vbridge`, `%LOCALAPPDATA%\vbridge`), `--cache-dir`, `--no-cache`.

### Task 2: GPU (`crates/vbridge-core/src/gpu.rs`, `onnx.rs`, `whisper.rs`)
- `pub enum Hwaccel { None, Auto, Cuda, Videotoolbox, D3d11va, Vaapi, Qsv }` + `FromStr`; `AnalyzeOptions.hwaccel`. Dipakai decode proxy dan scdet; bila ffmpeg gagal dengan hwaccel, ulang tanpa hwaccel dan catat.
- `pub enum OnnxDevice { Cpu, Auto, Cuda, TensorRt, CoreMl, DirectMl }`, `onnx::set_device()`, `onnx::device_report()`; EP didaftarkan `fail_silently` sehingga jatuh ke CPU.
- Fitur cargo `whisper-cuda`, `whisper-metal`, `whisper-vulkan`; `WhisperTranscriber::with_gpu(model, lang, use_gpu)`.
- CLI `--gpu` (= `--hwaccel auto --onnx-device auto`), `--hwaccel`, `--onnx-device`.
- Tes: argumen ffmpeg per hwaccel; `--hwaccel cuda` di mesin tanpa CUDA menghasilkan statistik proxy yang sama dengan CPU; EP CUDA dengan ONNX Runtime CPU melaporkan cadangan CPU dan hasil Silero sama.

### Task 3: Adapter Gemini (`pack.rs`, `crates/vbridge-core/src/answer.rs`)
- `pub enum Target { Claude, Gemini }` di `PackOptions.target`; `Target::image_tokens(w, h)`: Claude ⌈w/28⌉×⌈h/28⌉; Gemini 258 bila kedua sisi ≤ 384, selain itu 258 per petak 768×768.
- Badan Gemini: `contents[0].parts` (text, `inline_data`), `generationConfig.maxOutputTokens`. Mode video Gemini: `file_data` dari URI pengguna + teks timeline tanpa frame, token 263/s (100/s dengan resolusi rendah).
- `answer::parse(target, json) -> Result<Answer>` untuk jawaban dan galat Claude dan Gemini.
- `vbridge send` (ureq): kirim payload dengan kunci dari `ANTHROPIC_API_KEY` / `GEMINI_API_KEY`, `--endpoint` untuk uji.
- Tes: bentuk badan Gemini; pemangkas tidak mengecilkan gambar bila biaya tidak turun; parse jawaban dan galat; `send` ke server palsu.

### Task 4: Video panjang dua tahap (`crates/vbridge-core/src/longform.rs`)
- `overview_request(timeline, dir, opts, chunk_s=300, budget)`: teks per potongan 5 menit, frame ≤ 512 px, prompt meminta rentang relevan dalam JSON.
- `parse_ranges(text) -> Result<Vec<(f64, f64)>>` dari JSON atau `mm:ss-mm:ss`; `restrict(timeline, ranges, pad_s) -> Timeline`.
- CLI `pack --stage overview|detail`, `--ranges`, `--ranges-from`; `vbridge ask` menjalankan keduanya lewat `send` bila video > 20 menit.
- Tes: potongan 5 menit dan sisi frame ≤ 512; rentang dari jawaban; segmen di luar rentang dibuang; `ask` dua tahap ke server palsu.
- Gerbang 4: video uji 1 jam (gabungan video uji asli) dianalisis; target waktu dicatat di README.

### Task 5: Crate, CLI, server HTTP
- Metadata crate `vbridge-core` (readme, keywords, categories), contoh `examples/analyze.rs`, `cargo package` lolos (tanpa publish).
- Server `vbridge serve` (tiny_http, `crates/vbridge-cli/src/server.rs`): `GET /health`, `POST /v1/jobs` (unggah video), `GET /v1/jobs/{id}`, `/timeline`, `/frames/{nama}`, `POST /v1/jobs/{id}/pack`, `DELETE /v1/jobs/{id}`; token opsional; batas unggahan.
- Tes: alur unggah → selesai → pack lewat TCP sungguhan; path traversal ditolak; unggahan terlalu besar 413; token salah 401.

### Task 6: Windows
- Tinjau path (`file:` + `C:\`), folder cache, nama pustaka ONNX; `cargo check --target x86_64-pc-windows-gnu` dan `-msvc`; tautkan `vbridge.exe` dengan zig bila bisa; workflow CI GitHub untuk Linux, macOS, Windows.

### Task 7: Gerbang dan README
- Bandingkan timeline semua video uji dengan biner sebelum Fase 4; ukur waktu video 1 jam dengan dan tanpa cache; README Fase 4.
