# vbridge: bridge video ke token (Fase 1)

`vbridge` mengubah satu file video menjadi bahan yang bisa dibaca model AI:

- `timeline.json`: info media dan daftar segmen berurutan waktu. Tiap segmen membawa rentang waktu, nomor shot, frame kunci dan transkrip yang jatuh di rentangnya.
- `frames/`: satu frame JPEG per segmen.
- `payload.json` (perintah `pack`): badan permintaan Claude Messages API yang siap dikirim, berisi teks dan gambar berselang-seling sesuai urutan waktu.

Ini Fase 1 dari dokumen arsitektur "Arsitektur bridge video ke token berbasis Rust": probe, audio 16 kHz, Whisper bercap waktu, deteksi shot dengan `scdet`, frame per segmen, `timeline.json`, dan payload untuk Claude.

## Syarat

- Rust 1.88 atau lebih baru (dikembangkan dengan 1.97).
- FFmpeg dan ffprobe di `PATH` (diuji dengan FFmpeg 6.1).
- Hanya untuk transkripsi: CMake dan compiler C/C++ (whisper.cpp dibangun otomatis oleh crate `whisper-rs`), plus file model Whisper format ggml, misalnya `ggml-base.bin` atau `ggml-small.bin`. File model diunduh terpisah dan tidak ikut di repositori.

## Build

```bash
# Tanpa transkripsi (cepat, tanpa CMake)
cargo build --release

# Dengan transkripsi Whisper lokal
cargo build --release --features whisper
```

Biner ada di `target/release/vbridge`.

## Menjalankan

```bash
# 1. Analisis video
vbridge analyze video.mp4 -o hasil/

# Dengan transkrip bahasa Indonesia (butuh build --features whisper)
vbridge analyze video.mp4 -o hasil/ --whisper-model models/ggml-small.bin --language id

# 2. Susun payload untuk Claude (ID model wajib diisi sendiri)
vbridge pack hasil/ --model <id-model> -o hasil/payload.json \
  --prompt "Apa yang dibicarakan di menit pertama?"
```

Opsi `analyze`:

| Opsi | Bawaan | Arti |
|---|---|---|
| `--long-side` | 768 | Sisi panjang frame dalam piksel; video kecil tidak diperbesar |
| `--scene-threshold` | 10 | Ambang `scdet` 0 sampai 100; makin kecil makin peka terhadap potongan |
| `--max-segment` | 30 | Shot yang lebih panjang dipecah menjadi segmen sama panjang, masing-masing paling lama sekian detik |

Opsi `pack`: `--max-images` (bawaan 100, sisanya dibuang merata), `--max-tokens` (bawaan 4096), `--prompt`.

`vbridge` tidak mengirim apa pun ke internet. Untuk mengirim payload, pakai kredensial Anthropic Anda sendiri, misalnya:

```bash
curl https://api.anthropic.com/v1/messages \
  -H "x-api-key: $ANTHROPIC_API_KEY" \
  -H "anthropic-version: 2023-06-01" \
  -H "content-type: application/json" \
  --data-binary @hasil/payload.json
```

## Isi timeline.json

```json
{
  "version": "0.1",
  "media": {
    "file": "video.mp4", "sha256": "…", "duration_s": 64.031, "fps": 29.97,
    "vfr": false, "width": 1080, "height": 1920, "rotation": 270, "audio_tracks": 1
  },
  "segments": [
    {
      "id": 0, "start_s": 0.0, "end_s": 12.012, "shot_id": 0,
      "frames": [{ "t_s": 6.006, "path": "frames/000000.jpg", "w": 432, "h": 768, "reason": "tengah_segmen" }],
      "transcript": [{ "start_s": 1.2, "end_s": 4.8, "text": "…" }]
    }
  ]
}
```

Aturan:

- Semua waktu dalam detik dari awal file (sama dengan angka di pemutar video), dibulatkan ke milidetik. File yang cap waktunya tidak mulai dari 0 (misalnya MPEG-TS) tetap dihitung dari awal file.
- `width` dan `height` adalah ukuran tampilan: piksel tidak persegi (misalnya DVD 720x576 yang tampil 16:9) sudah dikoreksi dan metadata rotasi video ponsel sudah diterapkan. Frame JPEG juga sudah tegak dan berproporsi benar.
- `rotation` mengikuti konvensi display matrix ffprobe: derajat berlawanan arah jarum jam (0, 90, 180, 270).
- Bila audio lebih panjang dari video (misalnya podcast dengan gambar singkat), timeline tetap mencakup seluruh durasi; segmen setelah video berakhir memakai frame terakhir video dengan `reason` `akhir_video`.
- Bidang yang kosong dihapus, bukan diisi `null`.
- Transkrip masuk ke segmen yang memuat titik tengah potongan ucapannya.
- Audio yang hening total (puncak di bawah -60 dBFS) tidak dikirim ke Whisper, supaya Whisper tidak mengarang teks.

## Tes

```bash
cargo test --workspace                     # 106 tes
cargo test --workspace --features vbridge-cli/whisper,vbridge-core/whisper   # 109 tes
cargo clippy --all-targets -- -D warnings
cargo fmt --all --check
```

Tes membuat sendiri video uji kecil dengan sumber `lavfi` FFmpeg (tiga adegan, tanpa audio, audio hening, audio terlambat 1 detik, video 2 detik dengan audio 6 detik, rotasi ponsel, piksel anamorfik, MPEG-TS dengan offset waktu, VFR, WebM tanpa durasi, satu shot 65 detik). Tidak ada media yang diunduh.

## Yang belum di Fase 1

- **Transkripsi asli belum diuji ujung ke ujung.** Kode Whisper dibangun dan diuji untuk model yang tidak ada atau rusak, tetapi file model ggml tidak bisa diunduh di lingkungan pengembangan. Di tes, transkripsi memakai transcriber palsu lewat trait `Transcriber`. Coba sekali dengan model asli sebelum dipakai serius.
- Belum ada VAD dan rasio bicara, profil per jenis video, sampler adaptif, analisis gerak, deteksi wajah, OCR, pembeda pembicara, pemangkasan sesuai anggaran token, cache, atau adapter Gemini. Semua itu Fase 2 sampai 4 di dokumen arsitektur.
- Frame selalu satu per segmen di titik tengahnya; jalur audio dan visual berjalan di dua thread, tetapi pengambilan frame masih satu per satu.
- Perkiraan token gambar memakai rumus petak 28×28 piksel dan belum memakai batas per gambar dari API; angka pastinya bisa dicek dengan endpoint penghitung token Anthropic. Ukuran total permintaan juga belum dicek, jadi hati-hati bila `--long-side` dibuat besar.
- Audio diekstrak utuh ke memori (sekitar 0,5 sampai 0,9 GB pada puncaknya untuk video 2 jam). Membaca bertahap masuk rencana fase skala.

## Struktur

```
crates/vbridge-core/src/
  cmd.rs        menjalankan ffmpeg/ffprobe dan melaporkan stderr bila gagal
  probe.rs      M0: durasi, fps, VFR, rotasi, start_time
  audio.rs      M2: PCM 16 kHz mono, puncak dBFS
  transcribe.rs trait Transcriber, gerbang hening
  whisper.rs    Whisper lokal (fitur `whisper`)
  shots.rs      M3: scdet → daftar shot
  frames.rs     M6: ukuran frame dan ekstraksi JPEG
  timeline.rs   M9: skema timeline.json
  pack.rs       M10: payload Claude Messages API
  pipeline.rs   alur analyze dari ujung ke ujung
crates/vbridge-cli/src/main.rs   perintah analyze dan pack
docs/superpowers/plans/          rencana kerja Fase 1
```
