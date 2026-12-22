# vbridge: bridge video ke token (Fase 2)

`vbridge` mengubah satu file video menjadi bahan yang bisa dibaca model AI:

- `timeline.json`: info media dan daftar segmen berurutan waktu. Tiap segmen membawa rentang waktu, nomor shot, frame kunci dan transkrip yang jatuh di rentangnya.
- `frames/`: satu frame JPEG per segmen.
- `payload.json` (perintah `pack`): badan permintaan Claude Messages API yang siap dikirim, berisi teks dan gambar berselang-seling sesuai urutan waktu.

Ini Fase 2 dari dokumen arsitektur "Arsitektur bridge video ke token berbasis Rust". Fase 1 (probe, audio 16 kHz, Whisper bercap waktu, deteksi shot dengan `scdet`, satu frame per segmen, `timeline.json`, payload untuk Claude) tetap ada sebagai `--sampler fixed`. Fase 2 menambah mode `adaptive` (bawaan CLI):

- **VAD dan rasio bicara:** VAD energi tanpa model (selalu ada) atau Silero VAD (`--vad-model`).
- **Gerak:** satu proxy abu-abu 160 px, 4 fps, yang dialirkan (tidak ditampung), memberi selisih frame, dHash dan kepadatan tepi.
- **Wajah:** UltraFace RFB-320 lewat ONNX Runtime (`--face-model`), berapa wajah dan seberapa besar.
- **Profil per shot:** `talking_head`, `cinematic`, `motion_graphics`, `screen_recording`, `action`, `music`, dengan aturan berurutan dokumen arsitektur.
- **Sampler adaptif:** frame dipilih sesuai profil, frame yang nyaris sama dibuang, ukuran frame per profil.
- **Pemangkas token** (`pack --budget`): teks dulu, frame menurut prioritas, resolusi diturunkan sebelum frame dibuang.

## Syarat

- Rust 1.88 atau lebih baru (dikembangkan dengan 1.97).
- FFmpeg dan ffprobe di `PATH` (diuji dengan FFmpeg 6.1).
- Hanya untuk transkripsi: CMake dan compiler C/C++ (whisper.cpp dibangun otomatis oleh crate `whisper-rs`), plus file model Whisper format ggml, misalnya `ggml-base.bin` atau `ggml-small.bin`. File model diunduh terpisah dan tidak ikut di repositori.
- Hanya untuk Silero VAD dan deteksi wajah (fitur `onnx`): pustaka ONNX Runtime 1.22 atau lebih baru (`libonnxruntime.so`, `.dylib` atau `onnxruntime.dll`; diuji dengan 1.29 dari paket pip `onnxruntime`) dan file model `silero_vad.onnx` (repositori snakers4/silero-vad, v5) serta `version-RFB-320.onnx` (repositori Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB). Pustaka dimuat saat program berjalan, jadi build tidak mengunduh apa pun.

## Build

```bash
# Tanpa transkripsi (cepat, tanpa CMake)
cargo build --release

# Dengan transkripsi Whisper lokal
cargo build --release --features whisper

# Dengan Silero VAD dan deteksi wajah (ONNX Runtime dimuat saat berjalan)
cargo build --release --features onnx
```

Biner ada di `target/release/vbridge`.

## Menjalankan

```bash
# 1. Analisis video (mode adaptive, VAD energi, tanpa deteksi wajah)
vbridge analyze video.mp4 -o hasil/

# Dengan Silero VAD dan deteksi wajah (butuh build --features onnx)
vbridge analyze video.mp4 -o hasil/ \
  --vad-model models/silero_vad.onnx --face-model models/version-RFB-320.onnx \
  --onnxruntime /path/ke/libonnxruntime.so

# Perilaku Fase 1: satu frame di tengah tiap segmen
vbridge analyze video.mp4 -o hasil/ --sampler fixed

# Dengan transkrip bahasa Indonesia (butuh build --features whisper)
vbridge analyze video.mp4 -o hasil/ --whisper-model models/ggml-small.bin --language id

# 2. Susun payload untuk Claude (ID model wajib diisi sendiri)
vbridge pack hasil/ --model <id-model> -o hasil/payload.json \
  --prompt "Apa yang dibicarakan di menit pertama?"

# Anggaran sendiri (bawaan untuk timeline adaptive: setara biaya Fase 1)
vbridge pack hasil/ --model <id-model> -o hasil/payload.json --budget 60000
```

Opsi `analyze`:

| Opsi | Bawaan | Arti |
|---|---|---|
| `--sampler` | `adaptive` | `adaptive` (profil per shot, Fase 2) atau `fixed` (satu frame di tengah tiap segmen, Fase 1) |
| `--long-side` | per profil | Sisi panjang frame dalam piksel, untuk semua frame; tanpa ini mode adaptive memakai ukuran per profil dan mode fixed 768. Video kecil tidak diperbesar |
| `--vad-model` | | `silero_vad.onnx`; tanpa ini dipakai VAD energi (fitur `onnx`) |
| `--face-model` | | `version-RFB-320.onnx`; tanpa ini jumlah wajah tidak diketahui (fitur `onnx`) |
| `--onnxruntime` | `ORT_DYLIB_PATH` | Path pustaka ONNX Runtime; hanya bersama `--vad-model` atau `--face-model` |
| `--scene-threshold` | 10 | Ambang `scdet` 0 sampai 100; makin kecil makin peka terhadap potongan |
| `--max-segment` | 30 | Shot yang lebih panjang dipecah menjadi segmen sama panjang, masing-masing paling lama sekian detik |

Opsi `pack`: `--max-images` (bawaan 100), `--max-tokens` (bawaan 4096), `--prompt`, `--budget`, `--no-budget`.

Anggaran bawaan: untuk timeline mode adaptive, `pack` tanpa `--budget` memakai anggaran **setara biaya Fase 1** video itu, yaitu teks ditambah satu frame per segmen pada sisi panjang 768 px (ukuran bawaan Fase 1), ditambah cadangan 10%. Jadi token per menit tidak pernah lebih tinggi dari Fase 1, tetapi isinya frame yang dipilih menurut profil; sebagian dikecilkan agar muat lebih banyak frame. Anggaran ikut panjang video, jadi tidak ada satu angka yang terlalu kecil untuk video panjang atau terlalu besar untuk klip pendek. Beri `--budget <token>` untuk anggaran lain, atau `--no-budget` untuk perilaku Fase 1 (gambar di atas `--max-images` dibuang merata). Timeline Fase 1 (`--sampler fixed`) tetap dikemas seperti dulu kecuali `--budget` diberikan.

Cara kerja anggaran:

1. 10% anggaran disisihkan; sisanya untuk isi permintaan (teks dan gambar). Anggaran ini hanya untuk masukan: jawaban model diatur `--max-tokens` dan tidak ikut dihitung, jadi bila anggaran dipakai sebagai batas konteks, kurangi dulu dengan `--max-tokens`.
2. Teks masuk dulu; transkrip dibersihkan dari kata pengisi (eh, em, ehm, emm, hmm, uh, um, umm, eee) dan kata yang terulang langsung. Bila teks saja tidak muat, `pack` gagal dan menyebut anggaran minimal.
3. Frame masuk menurut prioritas alasannya: `awal_shot` > `perubahan_visual` > `puncak_gerak`, `tengah_shot`, `akhir_shot`, `tengah_segmen`, `akhir_video` > `interval_*`; di dalam satu prioritas, frame dipilih tersebar merata dalam waktu.
4. Bila tidak semua muat, frame berprioritas terendah diturunkan satu tingkat resolusi (1280, 1024, 768, 512) lebih dulu, baru frame dibuang. Segmen `screen_recording` tidak pernah dikecilkan karena teksnya kecil.

`vbridge` tidak mengirim apa pun ke internet. Untuk mengirim payload, pakai kredensial Anthropic Anda sendiri, misalnya:

```bash
curl https://api.anthropic.com/v1/messages \
  -H "x-api-key: $ANTHROPIC_API_KEY" \
  -H "anthropic-version: 2023-06-01" \
  -H "content-type: application/json" \
  --data-binary @hasil/payload.json
```

## Profil per shot (mode adaptive)

| Profil | Aturan (berurutan) | Frame yang diambil | Sisi panjang |
|---|---|---|---|
| `music` | Rasio bicara < 0,1 dan audio ≥ -30 dBFS, bila aturan visual di bawah (layar, motion graphics, aksi) tidak cocok | Seperti cinematic | 768 |
| `screen_recording` | Gerak < 0,006, kepadatan tepi 0,06 sampai 0,35, tanpa wajah besar | Awal shot, setiap kali gambar berubah, minimal tiap 5 detik | 1280 |
| `talking_head` | Rasio bicara > 0,6, gerak < 0,03, dan tepat satu wajah seluas ≥ 0,015 frame (atau, tanpa detektor wajah, shot > 8 detik) | Awal shot lalu tiap 10 detik | 512 |
| `motion_graphics` | Kepadatan tepi 0,06 sampai 0,35 dan ≥ 50% frame proxy berubah | Awal shot dan tiap perubahan, paling rapat 3 per detik | 1024 |
| `action` | Gerak ≥ 0,08 | Awal shot, tiap 1 detik, dan puncak gerak | 640 |
| `cinematic` | Selain itu | Tengah shot bila ≤ 4 detik; selain itu awal, tengah, akhir | 768 |

Setelah dipilih, frame yang dHash-nya hampir sama (beda ≤ 4 bit) dengan frame berprioritas sama atau lebih tinggi dibuang, jadi talking head yang diam hanya menyisakan satu frame. Segmen yang tidak kebagian frame mendapat frame di tengahnya (`tengah_segmen`). Frame diambil paralel (paling banyak 4 proses ffmpeg).

Ambang di atas adalah titik awal dari dokumen arsitektur dan kalibrasi dengan video uji sintetis; perlu dikalibrasi ulang dengan 20 sampai 30 video asli per jenis. Dua penyesuaian dari dokumen: luas wajah minimal 0,015 (wajah bingkai kepala dan bahu sekitar 0,02 sampai 0,07, wajah webcam kecil di pojok rekaman layar sekitar 0,005), dan shot dengan wajah besar tidak pernah dianggap rekaman layar, karena kepadatan tepi juga tinggi pada foto yang detail.

`text_density` adalah perkiraan dari kepadatan tepi tajam, belum OCR (OCR masuk Fase 3).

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

Mode adaptive menulis `"version": "0.2"` dengan bidang tambahan:

```json
{
  "version": "0.2",
  "media": { "…": "…", "dominant_profile": "talking_head" },
  "segments": [
    {
      "id": 0, "start_s": 0.0, "end_s": 14.0, "shot_id": 0,
      "profile": "talking_head",
      "features": { "motion": 0.0, "faces": 1, "text_density": 0.11, "speech_ratio": 0.752 },
      "frames": [{ "t_s": 0.5, "path": "frames/000000_00.jpg", "w": 512, "h": 288, "reason": "awal_shot" }]
    }
  ]
}
```

`faces` tidak ada bila detektor wajah tidak dipakai; `speech_ratio` tidak ada bila video tanpa audio atau audionya hening total. `pack` membaca timeline 0.1 dan 0.2.

Aturan:

- Semua waktu dalam detik dari awal file (sama dengan angka di pemutar video), dibulatkan ke milidetik. File yang cap waktunya tidak mulai dari 0 (misalnya MPEG-TS) tetap dihitung dari awal file.
- `width` dan `height` adalah ukuran tampilan: piksel tidak persegi (misalnya DVD 720x576 yang tampil 16:9) sudah dikoreksi dan metadata rotasi video ponsel sudah diterapkan. Frame JPEG juga sudah tegak dan berproporsi benar.
- `rotation` mengikuti konvensi display matrix ffprobe: derajat berlawanan arah jarum jam (0, 90, 180, 270).
- Bila audio lebih panjang dari video (misalnya podcast dengan gambar singkat), timeline tetap mencakup seluruh durasi; segmen setelah video berakhir memakai frame terakhir video dengan `reason` `akhir_video`.
- Bidang yang kosong dihapus, bukan diisi `null`.
- Transkrip masuk ke segmen yang memuat titik tengah potongan ucapannya.
- Audio yang hening total (puncak di bawah -60 dBFS) tidak dikirim ke Whisper, supaya Whisper tidak mengarang teks.
- Mode adaptive dengan `--vad-model`: bila Silero tidak menemukan ucapan, Whisper juga dilewati. VAD energi saja tidak pernah membatalkan Whisper, karena bisa keliru pada ucapan di atas musik yang keras.

## Tes

```bash
cargo test --workspace                                                # 203 tes (106 dari Fase 1)
cargo test --workspace --features vbridge-core/onnx,vbridge-cli/onnx  # 210 tes
cargo test --workspace --features vbridge-core/whisper,vbridge-cli/whisper,vbridge-core/onnx,vbridge-cli/onnx  # 213 tes
cargo clippy --all-targets -- -D warnings
cargo fmt --all --check
```

Tes membuat sendiri video uji kecil dengan sumber `lavfi` FFmpeg (tiga adegan, tanpa audio, audio hening, audio terlambat 1 detik, video 2 detik dengan audio 6 detik, rotasi ponsel, piksel anamorfik, MPEG-TS dengan offset waktu, VFR, WebM tanpa durasi, satu shot 65 detik; Fase 2 menambah ucapan sintetis `flite`, akor sinus, derau putih, halaman teks `drawtext` yang berganti, kamera menggeser, teks promo yang bergerak, dan video 1 fps). Tidak ada media yang diunduh.

Tes model ONNX asli (`tests/onnx_it.rs`) hanya jalan bila variabel berikut diisi, selain itu dilewati:

```bash
export VBRIDGE_ORT_LIB=/path/ke/libonnxruntime.so
export VBRIDGE_SILERO_MODEL=models/silero_vad.onnx
export VBRIDGE_FACE_MODEL=models/version-RFB-320.onnx
export VBRIDGE_FACE_IMAGE=foto-satu-wajah.png
```

## Gerbang 2: token per menit

Diukur pada video campuran 37 detik 640x360 (14 s talking head dari foto dan ucapan sintetis, 9 s halaman teks, 4 s kamera menggeser, 4 s teks promo, 6 s tiga adegan dengan nada sinus), dengan Silero dan UltraFace. Kelima profil terdeteksi benar (talking_head, screen_recording, action, motion_graphics, music).

| Cara | Gambar | Perkiraan token per menit |
|---|---|---|
| Fase 1 (`--sampler fixed`, 1 frame per segmen) | 7 | 3.627 |
| Fase 2 bawaan (anggaran setara Fase 1, 2.489 token) | 9 (6 dikecilkan) | 3.575 |
| Fase 2 `--budget 4000` | 15 (11 dikecilkan) | 5.751 |
| Fase 2 `--no-budget` | 18 | 8.807 |
| Sampling tetap 1 fps (pembanding dokumen) | 37 | sekitar 18.000 |

Artinya: dengan anggaran bawaan, token per menit sedikit di bawah Fase 1, tetapi payload berisi 9 frame terpilih (awal tiap shot, halaman teks baru, perubahan promo), bukan 7 frame di tengah segmen. Tanpa anggaran (`--no-budget`), mode adaptive memakai sekitar separuh token sampling tetap 1 fps. Bagian kedua gerbang, "jawaban tetap benar", belum diuji karena butuh mengirim payload ke model dengan kredensial pengguna.

## Yang belum

- **Transkripsi asli belum diuji ujung ke ujung.** File model Whisper ggml tidak bisa diunduh di lingkungan pengembangan; di tes, transkripsi memakai transcriber palsu. Coba sekali dengan model asli sebelum dipakai serius.
- **Ambang profil belum dikalibrasi dengan video asli**, hanya dengan video uji sintetis dan satu foto wajah. VAD energi bisa menganggap musik yang berdenyut kuat sebagai ucapan; pakai Silero untuk rasio bicara yang lebih andal.
- Tanpa `--face-model`, foto diam dengan narasi bisa terbaca `screen_recording` (gerak nol dan tepi padat); video talking head asli biasanya bergerak sedikit sehingga tidak kena aturan ini.
- `text_density` masih dari kepadatan tepi; OCR, kalimat gerak kamera, pembeda pembicara dan dedupe teks layar masuk Fase 3. Cache, GPU, adapter Gemini dan video panjang dua tahap masuk Fase 4.
- Frame untuk deteksi wajah diregangkan ke 320x240 (bukan letterbox); luas relatif tidak berubah, tetapi model dilatih dengan gambar yang tidak diregangkan.
- Pengambilan frame mode adaptive baru berjalan setelah jalur audio selesai (profil butuh rasio bicara).
- Perkiraan token gambar memakai rumus petak 28×28 piksel dan belum memakai batas per gambar dari API; ukuran total permintaan juga belum dicek.
- Audio diekstrak utuh ke memori (sekitar 0,5 sampai 0,9 GB pada puncaknya untuk video 2 jam). Urutan prioritas pemangkas dan pencarian hash sampler O(n²) terhadap jumlah frame; cukup untuk ratusan frame, perlu dipercepat untuk video berjam-jam.

## Struktur

```
crates/vbridge-core/src/
  cmd.rs        menjalankan ffmpeg/ffprobe (juga dialirkan) dan melaporkan stderr bila gagal
  probe.rs      M0: durasi, fps, VFR, rotasi, start_time
  audio.rs      M2: PCM 16 kHz mono, puncak dBFS
  transcribe.rs trait Transcriber, gerbang hening
  vad.rs        VAD energi, rasio bicara, RMS
  silero.rs     Silero VAD v5 (fitur `onnx`)
  onnx.rs       memuat ONNX Runtime saat berjalan (fitur `onnx`)
  visual.rs     M1/M4: proxy abu-abu, selisih frame, dHash, kepadatan tepi
  faces.rs      M4: trait FaceDetector, NMS, UltraFace (fitur `onnx`)
  profile.rs    M5: aturan profil per shot
  sampler.rs    M6: pilih frame per profil
  budget.rs     M10: kata pengisi, urutan prioritas, tingkat resolusi
  whisper.rs    Whisper lokal (fitur `whisper`)
  shots.rs      M3: scdet → daftar shot
  frames.rs     M6: ukuran frame dan ekstraksi JPEG
  timeline.rs   M9: skema timeline.json
  pack.rs       M10: payload Claude Messages API, pemangkas anggaran
  pipeline.rs   alur analyze dari ujung ke ujung, mode fixed
  adaptive.rs   alur mode adaptive
crates/vbridge-cli/src/main.rs   perintah analyze dan pack
docs/superpowers/plans/          rencana kerja Fase 1 dan Fase 2
```
