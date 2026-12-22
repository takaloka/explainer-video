# Kalibrasi dan uji dengan video asli: rencana kerja

> **Untuk agen:** SUB-SKILL WAJIB: superpowers:executing-plans (dijalankan langsung di sesi ini). Langkah memakai kotak centang (`- [ ]`).

**Tujuan:** setel ulang ambang aturan vbridge dengan video asli (bukan sintetis) dan ukur Gerbang 1 sampai 3.

**Arsitektur:** set video uji asli di luar repositori (`test-videos/`), kunci jawaban dan alat ukur di `eval/` (Python, tanpa dependensi selain numpy untuk alat bantu). Perubahan kode hanya pada aturan yang terbukti salah di set kalibrasi; set holdout hanya untuk mengukur.

**Tech stack:** Rust 1.97, FFmpeg 6.1, ONNX Runtime 1.29, model Silero/UltraFace/ocrs/CAM++. Whisper ggml tidak bisa diunduh (huggingface.co dan openaipublic diblokir).

**Spec:** Claude Doc "Arsitektur bridge video ke token berbasis Rust" (Gerbang 1: transkrip dan shot benar pada 10 video uji; Gerbang 2: token per menit turun dan jawaban tetap benar; Gerbang 3: pertanyaan gerak dan teks layar terjawab benar).

## Global Constraints

- Semua tes lama tetap lulus (284 bawaan, 301 semua fitur); clippy `-D warnings` dan fmt bersih.
- Anggaran bawaan `pack` tidak boleh melewati biaya Fase 1.
- Video uji tidak masuk git.
- Ambang dipilih hanya dari set kalibrasi (bbb, chrome, classroom, headpose, store-aisle, screencast, talk-2spk); holdout (driver, face-walking, person-bicycle-car, talk-jfk, video-uji-1, video-uji-2) hanya diukur.

## Review Focus

- Kamera diam dengan objek besar yang bergerak (orang mendekat, mobil lewat) tidak boleh terbaca zoom atau geser.
- Rekaman layar yang menggulir tidak boleh terbaca cinematic; kamera diam berlatar rapi tidak boleh terbaca rekaman layar.
- Potongan antar klip dengan komposisi mirip (skor scdet rendah) tanpa menambah potongan palsu pada gulir layar dan gerak cepat.
- OCR pada tekstur (rak, interior mobil, coretan) tidak boleh menghasilkan baris sampah.
- Overlay diam (logo, subtitle) di atas kamera bergerak: dicatat sebagai batasan bila aturan diam memakai porsi blok tak berubah.

---

### Task 1: Set uji, kunci jawaban, alat ukur

**Files:** Create `eval/manifest.json`, `eval/truth.json`, `eval/run.py`, `eval/score.py`, `crates/vbridge-core/examples/motion_dump.rs`.

- [x] Unduh video berlisensi bebas yang bisa dijangkau, catat sumber, lisensi dan sha256.
- [x] Kunci jawaban dari frame rapat: potongan (keras 0,3 s, bertahap 1,0 s), label kamera, teks layar, 40 pertanyaan.
- [x] Ukur baseline: `python3 eval/run.py ... && python3 eval/score.py <out>`.

### Task 2: Potongan bersekor rendah yang terisolasi

**Files:** Modify `crates/vbridge-core/src/shots.rs`.

**Interfaces:** Produces `pub fn cuts_from_scores(frames: &[(f64, f64)], threshold: f64) -> Vec<f64>`; `parse_scdet_scores(output: &str) -> Vec<(f64, f64)>`. Konstanta `ISOLATED_MIN_SCORE = 5.0`, `ISOLATED_RATIO = 3.0`, `ISOLATED_WINDOW_S = 1.0`.

- [ ] Tes: skor ≥ ambang selalu potongan; skor 5,8 dengan tetangga ≤ 0,6 dalam 1 s menjadi potongan; deret 5,7 yang berulang (gulir) bukan potongan; skor 4,7 dengan tetangga 3,4 bukan potongan.
- [ ] Implementasi, `detect_cuts` memakai skor semua frame.
- [ ] Tes lama lulus, commit.

### Task 3: Porsi piksel diam untuk rekaman layar

**Files:** Modify `visual.rs`, `profile.rs`, `adaptive.rs` (agregasi).

**Interfaces:** `FrameStat.still: f32` (porsi piksel proxy yang persis sama dengan frame sebelumnya), `VisualStats.still: f32` (median per shot), `SCREEN_MIN_STILL = 0.9` menggantikan `SCREEN_MAX_MOTION` di aturan layar.

- [ ] Tes: shot dengan still 0,99 dan gerak 0,013 (gulir) = screen_recording; shot dengan still 0,6, gerak 0,005, tepi 0,087 (kamera kelas) = bukan screen_recording.
- [ ] Implementasi, commit.

### Task 4: Kamera diam bila blok bertekstur tak berubah

**Files:** Modify `motion.rs`.

**Interfaces:** Konstanta `STILL_DIFF = 1.5` (rerata |selisih| per piksel blok), `STATIC_SHARE = 0.15`. Bila porsi blok bertekstur (std ≥ 6, tanpa syarat sudut) yang tak berubah ≥ 0,15, model = identitas; objek dihitung terhadap identitas.

- [ ] Tes: latar garis diam + kotak bertekstur besar bergeser (3, 1) px → dx≈0, skala 1, objek vx≈3; geser seluruh frame tetap terukur.
- [ ] Implementasi, commit.

### Task 5: Saring sampah OCR dari bentuk kata

**Files:** Modify `ocr.rs` (`clean_line`).

- [ ] Tes: buang `PtReY`, `OvIu`, `LTT`, `Mwwwwwwosample`, `51pnbw`; pertahankan `decoration sample`, `BGOLDENLAP STUDIOS)`, `cargo 1.97.0`, `pay Load.json' (perintah 'pack')`, `50%`.
- [ ] Implementasi, commit.

### Task 6: Gerbang dan laporan

- [ ] Jalankan ulang set, bandingkan dengan baseline (kalibrasi dan holdout terpisah).
- [ ] Gerbang 2 dan 3: pembaca buta (sub-agen tanpa kunci jawaban) menjawab dari payload Fase 1 dan Fase 3; nilai dengan kunci.
- [ ] README: hasil kalibrasi, ambang baru, batasan; commit; salin ke folder proyek.
