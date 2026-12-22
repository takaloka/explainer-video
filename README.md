# vbridge: bridge video ke token (Fase 4: GPU, cache, Gemini, video panjang, server)

`vbridge` mengubah satu file video menjadi bahan yang bisa dibaca model AI:

- `timeline.json`: info media dan daftar segmen berurutan waktu. Tiap segmen membawa rentang waktu, nomor shot, frame kunci dan transkrip yang jatuh di rentangnya.
- `frames/`: satu frame JPEG per segmen.
- `payload.json` (perintah `pack`): badan permintaan Claude Messages API atau Gemini `generateContent` yang siap dikirim, berisi teks dan gambar berselang-seling sesuai urutan waktu.

Fase 4 menambah cache per modul, GPU bila ada, adapter Gemini, video panjang dua tahap, perintah `send` dan `ask`, server HTTP (`vbridge serve`), pustaka `vbridge-core` yang siap dikemas sebagai crate, dan build Windows; lihat bagian "Fase 4" di bawah.

Ini Fase 3 dari dokumen arsitektur "Arsitektur bridge video ke token berbasis Rust". Fase 1 (probe, audio 16 kHz, Whisper bercap waktu, deteksi shot dengan `scdet`, satu frame per segmen, `timeline.json`, payload untuk Claude) tetap ada sebagai `--sampler fixed`. Fase 2 menambah mode `adaptive` (bawaan CLI):

- **VAD dan rasio bicara:** VAD energi tanpa model (selalu ada) atau Silero VAD (`--vad-model`).
- **Gerak:** satu proxy abu-abu 160 px, 4 fps, yang dialirkan (tidak ditampung), memberi selisih frame, dHash dan kepadatan tepi.
- **Wajah:** UltraFace RFB-320 lewat ONNX Runtime (`--face-model`), berapa wajah dan seberapa besar.
- **Profil per shot:** `talking_head`, `cinematic`, `motion_graphics`, `screen_recording`, `action`, `music`, dengan aturan berurutan dokumen arsitektur.
- **Sampler adaptif:** frame dipilih sesuai profil, frame yang nyaris sama dibuang, ukuran frame per profil.
- **Pemangkas token** (`pack --budget`): teks dulu, frame menurut prioritas, resolusi diturunkan sebelum frame dibuang.

Fase 3 menambah, juga di mode `adaptive` (timeline versi 0.3):

- **Gerak kamera dan objek:** dari proxy yang sama, tanpa OpenCV: block matching piramida, model geser-skala-putar dengan pembuangan pencilan, dan saringan sudut Shi-Tomasi. Hasilnya kalimat per segmen: `statis`, `geser ke kanan pelan`, `tilt ke atas`, `zoom in`, `goyang (kamera genggam)`, `statis, lalu zoom in pelan`, dan untuk rekaman layar `layar digulir ke bawah`. Sisa gerak yang tidak ikut kamera menjadi `ada objek bergerak di kanan frame, ke arah kiri`. Selalu jalan, tanpa model.
- **Teks layar (OCR):** PP-OCRv3 lewat ONNX Runtime (`--ocr-engine ppocr`, fitur `onnx`; membaca judul bergaya, baris miring diluruskan dulu) atau ocrs lewat fitur `ocr` (`--ocr-engine ocrs`, bawaan). Judul beberapa baris yang bertumpuk rata tengah digabung jadi satu baris (kecuali di rekaman layar). Hanya frame terpilih yang padat tepi yang dibaca; frame yang kecil diambil ulang 1280 px. Teks yang berulang dibuang, teks yang tampil hampir sepanjang video (watermark, nama kanal) dipindah ke `media.persistent_text`, jam atau penghitung di tempat yang sama paling banyak 5 kali.
- **Pembeda pembicara** (`--diarize`, eksperimental): jendela 1,5 s di rentang ucapan VAD, embedding MFCC tanpa model atau CAM++ WeSpeaker (`--speaker-model`, fitur `onnx`), pengelompokan aglomeratif. Label `S1`, `S2` di transkrip dan segmen hanya bila ada 2 pembicara atau lebih.

## Syarat

- Rust 1.88 atau lebih baru (dikembangkan dengan 1.97).
- FFmpeg dan ffprobe di `PATH` (diuji dengan FFmpeg 6.1).
- Hanya untuk transkripsi: CMake dan compiler C/C++ (whisper.cpp dibangun otomatis oleh crate `whisper-rs`), plus file model Whisper format ggml, misalnya `ggml-base.bin` atau `ggml-small.bin` dari `https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin` (unduhannya dialihkan ke CDN Hugging Face `*.hf.co`; diuji dengan `ggml-small.bin` sha256 `1be3a9b2…87b` dan `ggml-base.bin` sha256 `60ed5bc3…efe`). Pakai model multibahasa (tanpa `.en`) untuk bahasa Indonesia; `ggml-large-v3-turbo-q5_0.bin` (574 MB, sha256 diawali `394221709cd5ad1f`) lebih akurat untuk bahasa Indonesia daripada `ggml-small.bin`, sekitar 30 s untuk video 21 s di CPU 4 inti. File model diunduh terpisah dan tidak ikut di repositori.
- Hanya untuk OCR PP-OCR (fitur `onnx`): ONNX Runtime seperti di bawah, plus `ch_PP-OCRv3_det_infer.onnx` dan `ch_PP-OCRv3_rec_infer.onnx`. Keduanya konversi ONNX dari PaddleOCR (Apache-2.0) oleh RapidAI, diambil dari paket PyPI `rapidocr_onnxruntime` (folder `rapidocr_onnxruntime/models/` di dalam wheel). Kamus huruf dibaca dari metadata model.
- Hanya untuk OCR ocrs (fitur `ocr`): Rust 1.94 atau lebih baru (syarat crate `rten`), plus file model ocrs `text-detection.onnx` dan `text-recognition.onnx` dari bucket ocrs-models (`https://ocrs-models.s3-accelerate.amazonaws.com/text-detection.onnx`, lalu `text-recognition.onnx`). Tidak butuh pustaka native. ocrs hanya membaca huruf Latin.
- Hanya untuk CAM++ (fitur `onnx`): `wespeaker_en_voxceleb_CAM++.onnx` (model WeSpeaker; salinan ONNX-nya ada di rilis v0.1.0 repositori thewh1teagle/pyannote-rs). Tanpa model ini `--diarize` memakai MFCC.
- Hanya untuk Silero VAD, deteksi wajah dan CAM++ (fitur `onnx`): pustaka ONNX Runtime 1.22 atau lebih baru (`libonnxruntime.so`, `.dylib` atau `onnxruntime.dll`; diuji dengan 1.29 dari paket pip `onnxruntime`) dan file model `silero_vad.onnx` (repositori snakers4/silero-vad, v5) serta `version-RFB-320.onnx` (repositori Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB). Pustaka dimuat saat program berjalan, jadi build tidak mengunduh apa pun.

## Build

```bash
# Tanpa transkripsi (cepat, tanpa CMake)
cargo build --release

# Dengan transkripsi Whisper lokal
cargo build --release --features whisper

# Dengan Silero VAD, deteksi wajah dan CAM++ (ONNX Runtime dimuat saat berjalan)
cargo build --release --features onnx

# Dengan OCR teks layar (Rust 1.94+)
cargo build --release --features ocr

# Semuanya (CPU)
cargo build --release --features whisper,onnx,ocr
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

# Fase 3: teks layar dan pembeda pembicara (butuh build --features ocr dan onnx)
vbridge analyze video.mp4 -o hasil/ \
  --ocr-det-model models/text-detection.onnx --ocr-rec-model models/text-recognition.onnx \
  --speaker-model "models/wespeaker_en_voxceleb_CAM++.onnx"

# Pembeda pembicara tanpa model (MFCC), dua pembicara
vbridge analyze video.mp4 -o hasil/ --diarize --num-speakers 2

# Perilaku Fase 1: satu frame di tengah tiap segmen
vbridge analyze video.mp4 -o hasil/ --sampler fixed

# Dengan transkrip bahasa Indonesia (butuh build --features whisper)
vbridge analyze video.mp4 -o hasil/ --whisper-model models/ggml-large-v3-turbo-q5_0.bin --language id \
  --whisper-prompt "Takaloka, Bojonegoro, Next.js, ChatGPT, AI, tech stack"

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
| `--whisper-prompt` | | Prompt awal Whisper (paling banyak 2000 karakter): kosakata yang sering salah dengar, misalnya nama merek, kota dan istilah teknis; hanya bersama `--whisper-model`, ikut kunci cache |
| `--vad-model` | | `silero_vad.onnx`; tanpa ini dipakai VAD energi (fitur `onnx`) |
| `--face-model` | | `version-RFB-320.onnx`; tanpa ini jumlah wajah tidak diketahui (fitur `onnx`) |
| `--ocr-det-model`, `--ocr-rec-model` | | Model OCR, harus berpasangan; menyalakan OCR teks layar |
| `--ocr-engine` | `ocrs` | `ocrs` (fitur `ocr`) atau `ppocr` (fitur `onnx`, model PP-OCRv3, juga butuh `--onnxruntime` atau `ORT_DYLIB_PATH`) |
| `--diarize` | mati | Bedakan pembicara dengan MFCC (eksperimental, lihat batasan) |
| `--speaker-model` | | `wespeaker_en_voxceleb_CAM++.onnx`; menyalakan `--diarize` dengan CAM++ (fitur `onnx`) |
| `--num-speakers` | | Paksa jumlah pembicara (minimal 1); menyalakan `--diarize` |
| `--onnxruntime` | `ORT_DYLIB_PATH` | Path pustaka ONNX Runtime; hanya bersama `--vad-model`, `--face-model` atau `--speaker-model` |
| `--scene-threshold` | 10 | Ambang `scdet` 0 sampai 100; makin kecil makin peka terhadap potongan |
| `--max-segment` | 30 | Shot yang lebih panjang dipecah menjadi segmen sama panjang, masing-masing paling lama sekian detik |

Opsi `pack`: `--max-images` (bawaan 100), `--max-tokens` (bawaan 4096), `--prompt`, `--budget`, `--no-budget`; Fase 4: `--target claude|gemini`, `--video-uri`, `--video-mime`, `--low-res`, `--stage full|overview|detail`, `--ranges`, `--ranges-from`.

Opsi `analyze` Fase 4: `--cache-dir`, `--no-cache`, `--gpu`, `--hwaccel`, `--onnx-device`, `--whisper-cpu`.

Anggaran bawaan: untuk timeline mode adaptive, `pack` tanpa `--budget` memakai anggaran **setara biaya Fase 1** video itu, yaitu teks Fase 1 (rentang waktu dan transkrip, tanpa catatan Fase 3) ditambah satu frame per segmen pada sisi panjang 768 px (ukuran bawaan Fase 1), ditambah cadangan 10%. Catatan Fase 3 (gerak, pembicara, teks layar) masuk dari anggaran ini, tidak ditambahkan di atasnya. Jadi token per menit tidak pernah lebih tinggi dari Fase 1 (kecuali video yang bahkan satu frame pun tidak muat: anggaran paling sedikit teks Fase 1 ditambah satu frame), tetapi isinya frame yang dipilih menurut profil; sebagian dikecilkan agar muat lebih banyak frame. Anggaran ikut panjang video, jadi tidak ada satu angka yang terlalu kecil untuk video panjang atau terlalu besar untuk klip pendek. Beri `--budget <token>` untuk anggaran lain, atau `--no-budget` untuk perilaku Fase 1 (gambar di atas `--max-images` dibuang merata). Timeline Fase 1 (`--sampler fixed`) tetap dikemas seperti dulu kecuali `--budget` diberikan.

Cara kerja anggaran:

1. 10% anggaran disisihkan; sisanya untuk isi permintaan (teks dan gambar). Anggaran ini hanya untuk masukan: jawaban model diatur `--max-tokens` dan tidak ikut dihitung, jadi bila anggaran dipakai sebagai batas konteks, kurangi dulu dengan `--max-tokens`.
2. Teks Fase 1 masuk dulu; transkrip dibersihkan dari kata pengisi (eh, em, ehm, emm, hmm, uh, um, umm, eee) dan kata yang terulang langsung. Bila teks ini saja tidak muat, `pack` gagal dan menyebut anggaran minimal.
3. Lalu teks Fase 3, setelah menyisakan tempat untuk satu frame berprioritas tertinggi: pembicara dan teks yang selalu tampil di pembuka, catatan Kamera/Gerak objek/Pembicara per segmen, lalu baris teks layar: frame tersebar dalam waktu (berulang kali yang paling jauh dari frame yang sudah masuk, jadi momen yang terpencil masuk sebelum deretan yang rapat), dari tiap frame 3 baris teratas dulu (perintah terminal dan keluarannya tetap bersama), lalu 3 berikutnya. Yang tidak muat dibuang dan dihitung di keluaran (`N catatan atau baris teks layar dibuang`).
4. Frame masuk menurut prioritas alasannya (di dalam satu prioritas, berulang kali frame yang paling jauh dalam waktu dari semua frame yang sudah masuk): `awal_shot` (juga frame pertama tiap shot, apa pun alasannya, supaya shot pendek tidak kalah) > `perubahan_visual`, `puncak_objek` > `puncak_gerak`, `tengah_shot`, `akhir_shot`, `tengah_segmen`, `akhir_video` > `interval_*`.
5. Bila tidak semua muat, frame berprioritas terendah diturunkan satu tingkat resolusi (1280, 1024, 768, 512) lebih dulu, baru frame dibuang. Frame `screen_recording` langsung turun ke 768 px dan tidak lebih kecil (teksnya juga masuk sebagai baris OCR; pembaca buta masih membaca teks terminal 768 px).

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
| `screen_recording` | Median porsi piksel proxy yang persis sama dengan frame sebelumnya ≥ 0,9, gerak < 0,03, kepadatan tepi 0,06 sampai 0,35, tanpa wajah besar | Awal shot, setiap kali gambar berubah, minimal tiap 5 detik | 1280 |
| `talking_head` | Rasio bicara > 0,6, gerak < 0,03, dan tepat satu wajah seluas ≥ 0,015 frame (atau, tanpa detektor wajah, shot > 8 detik) | Awal shot lalu tiap 10 detik | 512 |
| `motion_graphics` | Kepadatan tepi 0,06 sampai 0,35, ≥ 50% frame proxy berubah, dan median porsi piksel rata (sama dengan tetangga kanan dan bawah) ≥ 0,25 | Awal shot dan tiap perubahan, paling rapat 3 per detik | 1024 |
| `action` | Gerak ≥ 0,08 | Awal shot, tiap 1 detik, dan puncak gerak | 640 |
| `cinematic` | Selain itu | Tengah shot bila ≤ 4 detik; selain itu awal, tengah, akhir, plus `puncak_objek` (saat objek bergerak tampak terbesar) per kejadian gerak objek (frame bergerak yang berjarak paling lama 1 s, minimal 2 frame) | 768 |

Setelah dipilih, frame yang dHash-nya hampir sama (beda ≤ 4 bit) dengan frame berprioritas sama atau lebih tinggi dibuang, jadi talking head yang diam hanya menyisakan satu frame. Segmen yang tidak kebagian frame mendapat frame di tengahnya (`tengah_segmen`). Frame diambil paralel (paling banyak 4 proses ffmpeg).

Ambang di atas berasal dari dokumen arsitektur, video uji sintetis, dan kalibrasi dengan 13 video asli (lihat "Kalibrasi dengan video asli"); 20 sampai 30 video asli per jenis masih lebih baik. Dua penyesuaian dari dokumen: luas wajah minimal 0,015 (wajah bingkai kepala dan bahu sekitar 0,02 sampai 0,07, wajah webcam kecil di pojok rekaman layar sekitar 0,005), dan shot dengan wajah besar tidak pernah dianggap rekaman layar, karena kepadatan tepi juga tinggi pada foto yang detail.

`text_density` adalah perkiraan dari kepadatan tepi tajam untuk aturan profil; teks yang benar-benar terbaca ada di `on_screen_text` (OCR).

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

`faces` tidak ada bila detektor wajah tidak dipakai; `speech_ratio` tidak ada bila video tanpa audio atau audionya hening total.

Fase 3 menulis `"version": "0.3"` dengan bidang tambahan (semuanya dihapus bila kosong):

```json
{
  "version": "0.3",
  "media": { "…": "…", "persistent_text": ["takaloka.in"] },
  "speakers": [{ "id": "S1", "speech_s": 52.4 }, { "id": "S2", "speech_s": 31.0 }],
  "segments": [
    {
      "id": 12, "start_s": 96.4, "end_s": 118.0, "shot_id": 7, "profile": "talking_head",
      "camera": "statis, lalu zoom in pelan",
      "objects_motion": "ada objek bergerak di tengah frame",
      "speakers": ["S1", "S2"],
      "frames": [{ "t_s": 97.0, "path": "frames/000012_00.jpg", "w": 512, "h": 288, "reason": "awal_shot" }],
      "on_screen_text": [{ "t_s": 97.0, "text": "Narasumber: Ketua Komunitas", "bbox": [40, 900, 820, 980] }],
      "transcript": [{ "start_s": 96.5, "end_s": 103.2, "speaker": "S1", "text": "…" }]
    }
  ]
}
```

- `camera`: kalimat gerak kamera dari pasang frame proxy yang seluruhnya di dalam segmen (pasang yang melintasi potongan dibuang). Tidak ada bila kurang dari 1 s pasang terukur, bila lebih dari separuh pasang tidak bertekstur dan bagian terukurnya kurang dari 2 s, dan selalu tidak ada untuk `motion_graphics` (geraknya animasi, bukan kamera). Arah ditulis dari sudut kamera: konten bergerak ke kiri berarti kamera geser ke kanan. Ambang: geser/tilt 0,04 lebar per detik (pelan < 0,10, cepat ≥ 0,25), zoom 2% per detik (pelan < 5%, cepat ≥ 10%), putar 3° per detik; potongan gerak di bawah 1 s digabung ke tetangganya.
- `transition`: `dissolve` bila segmen dibuka transisi bertahap. Segmen ini tidak menambah anggaran bawaan `pack` (Fase 1 tidak mendeteksinya).
- Kalimat `bergerak cepat (arah tidak terukur)`: bila separuh pasang tidak terukur, median selisih frame ≥ 0,1 dan hampir tidak ada blok yang diam (kamera genggam cepat). Kalimat gerak dengan median blok diam ≥ 0,03 dianggap `statis` (latar polos dengan objek besar).
- `objects_motion`: ada bila sisa gerak di luar gerak kamera muncul di sekurangnya 30% pasang terukur; posisi kiri, tengah atau kanan, dan arah bila kecepatannya ≥ 0,05 lebar per detik.
- `on_screen_text`: baris baru saja, dengan waktu frame tempat pertama terbaca. `bbox` `[x0, y0, x1, y1]` dalam piksel ukuran tampilan video. Dua baris dianggap sama bila angkanya persis sama dan teksnya mirip (rasio Levenshtein ≥ 0,85, tahan salah baca kecil). Baris yang kurang dari 3 huruf/angka dibuang (2 boleh bila ada angka, misalnya `50%`).
- `speakers` tingkat atas selalu ada bila `--diarize` jalan dan ada ucapan; `segments[].speakers` dan `transcript[].speaker` hanya bila ada 2 pembicara atau lebih.

`pack` membaca timeline 0.1, 0.2 dan 0.3. Untuk 0.3, header segmen mendapat baris `Kamera: …`, `Gerak objek: …`, `Pembicara: …`; teks layar masuk sebagai blok `Teks layar:` setelah frame; pembuka menyebut pembicara dan teks yang selalu tampil.

Aturan:

- Semua waktu dalam detik dari awal file (sama dengan angka di pemutar video), dibulatkan ke milidetik. File yang cap waktunya tidak mulai dari 0 (misalnya MPEG-TS) tetap dihitung dari awal file.
- `width` dan `height` adalah ukuran tampilan: piksel tidak persegi (misalnya DVD 720x576 yang tampil 16:9) sudah dikoreksi dan metadata rotasi video ponsel sudah diterapkan. Frame JPEG juga sudah tegak dan berproporsi benar.
- `rotation` mengikuti konvensi display matrix ffprobe: derajat berlawanan arah jarum jam (0, 90, 180, 270).
- Bila audio lebih panjang dari video (misalnya podcast dengan gambar singkat), timeline tetap mencakup seluruh durasi; segmen setelah video berakhir memakai frame terakhir video dengan `reason` `akhir_video`.
- Bidang yang kosong dihapus, bukan diisi `null`.
- Potongan adegan: skor `scdet` ≥ `--scene-threshold` (bawaan 10), atau skor ≥ 5 yang setidaknya 3 kali skor tertinggi frame lain dalam 1 detik (potongan antar klip yang komposisinya mirip; gulir layar dan gerak cepat yang skornya tinggi berturut-turut tidak terhitung). Dissolve dan transisi bertahap terdeteksi dari proxy: frame tengah yang mendekati campuran linear frame 2 sampai 4 langkah sebelum dan sesudahnya (sisa ≤ 0,4 kali perbedaan keduanya, selisih ≥ 0,06), sementara frame di luar jendela itu tidak berubah banyak dan kedua ujungnya tidak mirip (korelasi ≤ 0,4). Potongan bertahap yang kurang dari 1 s dari potongan biasa digabung. Segmen yang dibuka dissolve diberi `"transition": "dissolve"`; pasang frame proxy dalam 1 s dari pusat dissolve tidak dipakai untuk gerak kamera, dan frame `akhir_shot` diambil 1 s sebelum batas.
- Transkrip masuk ke segmen yang memuat titik tengah potongan ucapannya. Whisper memakai beam search 5 (seperti CLI whisper.cpp): decoding greedy pada rekaman rapat asli mengulang satu kalimat 9 kali dengan cap waktu tiap 1 s. Penanda pergantian pembicara `>>` dibuang, dan potongan yang hanya tag suara (`[Music]`, `(whimpering)`, `♪`) atau gumaman (`Hmm-hmm`) tidak masuk transkrip.
- Frame kosong (kepadatan tepi proxy < 0,005, misalnya terminal yang baru berisi kursor) mengalah pada frame berisi di shot yang sama; shot yang seluruhnya kosong tetap mendapat frame.
- Audio yang hening total (puncak di bawah -60 dBFS) tidak dikirim ke Whisper, supaya Whisper tidak mengarang teks.
- Mode adaptive dengan `--vad-model`: bila Silero tidak menemukan ucapan, Whisper juga dilewati. VAD energi saja tidak pernah membatalkan Whisper, karena bisa keliru pada ucapan di atas musik yang keras.

## Fase 4

Semua tambahan Fase 4 di belakang opsi: tanpa opsi baru, `timeline.json` sama persis dengan Fase 3 (dicek byte per byte pada 14 video uji, mode adaptive dan fixed, dengan Whisper, Silero, wajah dan pembeda pembicara).

### Cache per modul

`analyze` menyimpan hasil modul yang mahal di folder cache sistem (`~/.cache/vbridge` atau `$XDG_CACHE_HOME/vbridge` di Linux, `~/Library/Caches/vbridge` di macOS, `%LOCALAPPDATA%\vbridge\cache` di Windows). Kunci tiap hasil adalah sha256 file video, versi modul dan parameternya, termasuk sha256 file model, bahasa Whisper dan hwaccel. Yang di-cache: transkrip Whisper, rentang VAD, giliran pembicara, potongan `scdet`, statistik proxy (gerak, dHash, tepi, dissolve), wajah per shot, dan hasil OCR per isi gambar. Jadi mengubah `--scene-threshold`, `--max-segment` atau ambang sampler tidak mengulang transkripsi.

```bash
vbridge analyze video.mp4 -o hasil/                       # cache bawaan
vbridge analyze video.mp4 -o hasil/ --cache-dir cache/    # folder lain
vbridge analyze video.mp4 -o hasil/ --no-cache            # tanpa cache
```

Keluaran mencetak `Cache: N hasil dipakai ulang, M dihitung`. File cache yang rusak dihitung ulang; cache yang tidak bisa ditulis tidak menggagalkan analisis. Id cache tidak memuat perangkat (GPU atau CPU) dan versi whisper.cpp atau ONNX Runtime; hasil yang dihitung di CPU dipakai ulang di GPU dan sebaliknya, jadi hapus folder cache setelah mengganti versi pustaka itu. Mesin tanpa id cache (misalnya transcriber buatan sendiri lewat pustaka yang tidak mengisi `cache_id`) selalu dihitung ulang. Folder cache boleh dihapus kapan saja. Pada 14 video uji (mode adaptive dengan Whisper base, Silero, wajah dan pembeda pembicara, CPU 4 inti), analisis yang mengisi cache memakan 121 s total dan analisis kedua 26 s; timeline keduanya identik dengan analisis tanpa cache.

### GPU

```bash
vbridge analyze video.mp4 -o hasil/ --gpu                 # = --hwaccel auto --onnx-device auto
vbridge analyze video.mp4 -o hasil/ --hwaccel cuda        # none, auto, cuda, videotoolbox, d3d11va, vaapi, qsv
vbridge analyze video.mp4 -o hasil/ --onnx-device cuda    # cpu, auto, cuda, tensorrt, coreml, directml
cargo build --release --features whisper-cuda             # Whisper di GPU: whisper-cuda, whisper-metal, whisper-vulkan, whisper-hipblas
```

- **Decode:** `--hwaccel` dipakai untuk dua decode penuh (proxy dan `scdet`). Hwaccel yang diminta tetapi tidak bisa dipakai di mesin itu dicek dengan decode 1 detik lebih dulu; bila gagal, analisis memakai CPU dan mencetak `Catatan: decode GPU (cuda) tidak bisa dipakai ...`. `auto` membiarkan FFmpeg memilih atau memakai CPU. Bawaannya CPU, supaya hasil sama persis di semua mesin.
- **ONNX:** execution provider CUDA, TensorRT (cadangan CUDA), CoreML atau DirectML dicoba berurutan dan jatuh ke CPU bila tidak ada di ONNX Runtime yang dimuat. Butuh pustaka ONNX Runtime versi GPU (misalnya paket `onnxruntime-gpu`), dengan CUDA dan cuDNN yang cocok. Baris `Perangkat:` di keluaran menyebut yang benar-benar dipakai.
- **Whisper:** fitur build `whisper-cuda` (CUDA Toolkit), `whisper-metal` (macOS), `whisper-vulkan` (Vulkan SDK) atau `whisper-hipblas` (ROCm). Build dengan fitur ini memakai GPU kecuali `--whisper-cpu`.
- `scdet` dan proxy kini men-decode bersamaan (dua proses FFmpeg), hasilnya sama.

Jalur GPU belum pernah dijalankan di GPU sungguhan (lingkungan pengembangan tanpa GPU); yang diuji adalah cadangan CPU: `--hwaccel cuda` tanpa driver memberi timeline yang sama dengan CPU, dan EP CUDA dengan ONNX Runtime CPU memberi rentang Silero yang sama.

### Gemini

```bash
# Frame + teks, seperti Claude, dalam bentuk generateContent
vbridge pack hasil/ --target gemini --model <id-model-gemini> -o gemini.json

# Video langsung (unggah dulu lewat Files API Gemini) + teks timeline, tanpa frame
vbridge pack hasil/ --target gemini --model <id> --video-uri <uri-file> [--video-mime video/mp4] [--low-res] -o gemini.json
```

Badan Gemini: `contents[0].parts` berisi `text` dan `inline_data` (gambar base64), dan `generationConfig.maxOutputTokens`. Model ada di URL (`/v1beta/models/<model>:generateContent`), bukan di badan. Perkiraan token gambar Gemini: 258 per gambar bila kedua sisinya ≤ 384 px, selain itu 258 per petak 768×768 (perkiraan bridge dari aturan di dokumentasi token Gemini). Karena gambar kecil tetap 258 token, pemangkas tidak mengecilkan frame bila biayanya tidak turun. Video langsung diperkirakan 263 token per detik (66 dengan `--low-res`) ditambah 32 per detik audio. Permintaan inline Gemini dibatasi sekitar 20 MB; untuk video atau payload besar pakai Files API.

### Kirim dan tanya

`vbridge` tetap tidak mengirim apa pun tanpa diminta. Dua perintah ini memakai kunci Anda sendiri dari variabel lingkungan:

```bash
export ANTHROPIC_API_KEY=...     # atau GEMINI_API_KEY / GOOGLE_API_KEY untuk gemini
vbridge send hasil/payload.json --out jawaban.json                       # Claude (model dari payload)
vbridge send gemini.json --target gemini --model <id-model-gemini>

vbridge ask hasil/ --model <id-model> --prompt "Kapan harga disebut?"   # pack + send sekaligus
```

Jawaban dicetak ke stdout; pemakaian token dan alasan berhenti ke stderr. Galat API (misalnya terlalu banyak gambar) dicetak dengan pesan dari API. `--endpoint` mengganti alamat API (proxy perusahaan atau server uji).

### Video panjang dua tahap

Untuk video di atas sekitar 20 menit:

1. **Tahap 1** (`pack --stage overview`): seluruh video dengan judul per potongan 5 menit (`=== Potongan 3: 600 s sampai 900 s ===`), frame paling besar 512 px, anggaran bawaan 60.000 token. Prompt meminta model menjawab singkat bila bisa, lalu menulis rentang yang perlu dilihat sebagai `{"rentang": [[mulai_s, akhir_s], ...]}` (paling banyak 5).
2. **Tahap 2** (`pack --stage detail`): hanya segmen yang menyentuh rentang itu (diperlebar 5 s), resolusi penuh, anggaran seperti `pack` biasa. Rentang dari `--ranges 600-660,12:30-14:05` atau `--ranges-from jawaban.json` (badan JSON dari `send --out`, atau teks; bila tidak ada JSON, pasangan waktu seperti `12:30-14:05` atau `750 s sampai 845 s` dibaca dari teks).

`vbridge ask` menjalankan keduanya sendiri bila video lebih dari 20 menit (`--two-stage auto`, atau `always`/`never`). Jawaban tahap 1 yang tidak berisi rentang yang bisa dipakai menjadi galat yang jelas, bukan payload kosong.

### Server HTTP

```bash
vbridge serve --data-dir data/ [--addr 127.0.0.1:8080] [--token RAHASIA] [--max-upload-mb 2048] \
  [semua opsi analyze: --whisper-model, --vad-model, --gpu, --cache-dir, ...]
```

| Metode dan alamat | Isi |
|---|---|
| `GET /health` | `{"ok": true, "version": ...}` (tanpa token) |
| `POST /v1/jobs?name=klip.mp4` | Badan = isi file video. Jawab `202 {"id", "status": "queued"}` |
| `GET /v1/jobs` | Semua job |
| `GET /v1/jobs/<id>` | `status`: `queued`, `running`, `done`, `failed` (dengan `error`); `summary` berisi jumlah segmen, frame, durasi, catatan |
| `GET /v1/jobs/<id>/timeline` | `timeline.json` (409 bila belum selesai) |
| `GET /v1/jobs/<id>/frames/<nama>` | Frame JPEG; hanya nama buatan bridge |
| `POST /v1/jobs/<id>/pack` | JSON `{"model", "prompt", "target", "budget", "no_budget", "stage", "ranges", "max_images", "max_tokens"}`; jawab payload siap kirim, header `x-vbridge-images` dan `x-vbridge-tokens` |
| `DELETE /v1/jobs/<id>` | Hapus job dan filenya (409 bila sedang berjalan) |

Model dimuat sekali saat server mulai. Job dianalisis satu per satu di latar belakang. Dengan `--token` (atau `VBRIDGE_TOKEN`), setiap alamat `/v1/` butuh `Authorization: Bearer <token>`; server yang mendengar di luar `127.0.0.1` tanpa token mencetak peringatan. Job hanya diingat selama server hidup.

### Pustaka (crate `vbridge-core`)

`vbridge-core` siap dikemas (`cargo package -p vbridge-core` lolos, termasuk build ulang dari paketnya), dengan dokumentasi crate berisi contoh, `README.md` crate, dan `examples/analyze.rs`. Belum dipublikasikan ke crates.io. Contoh singkat ada di `cargo doc --open -p vbridge-core`.

### Windows

- Build tanpa Whisper (`--features onnx,ocr`) ditautkan menjadi `vbridge.exe` dari Linux dengan `cargo zigbuild --target x86_64-pc-windows-gnu`; semua tes dan contoh juga terkompilasi untuk Windows. Belum dijalankan di Windows sungguhan.
- TLS untuk `send`/`ask` memakai rustls dengan ring, bukan aws-lc-rs yang di Windows butuh CMake dan NASM.
- FFmpeg dan ffprobe harus ada di `PATH` (misalnya `winget install Gyan.FFmpeg` atau `choco install ffmpeg-full`). ONNX Runtime: `onnxruntime.dll` lewat `--onnxruntime` atau `ORT_DYLIB_PATH`. Whisper di Windows butuh CMake dan Visual Studio Build Tools (lihat BUILDING.md whisper-rs).
- `.github/workflows/ci.yml` menguji Linux, macOS dan Windows (fmt, clippy, tes, build rilis) dan menyimpan binernya. Workflow ini belum pernah jalan karena repositori belum punya remote GitHub. Sebagian video uji butuh filter `flite`, yang tidak ada di semua build FFmpeg.

### Gerbang 4: video 1 jam

Dokumen arsitektur menulis Gerbang 4 sebagai "video 1 jam selesai dalam target waktu" tanpa angka. Target yang dipakai di sini: **analisis video 1 jam selesai dalam 15 menit (0,25 kali durasi) di CPU 4 inti tanpa GPU, dengan Whisper base**.

Video uji: 60 menit, 1280x720 30 fps H.264 dengan audio AAC, berupa gabungan 11 video uji asli (8 menit 15 detik) yang diulang. Bagian berucapnya hanya sekitar 8%, jadi transkripsi lebih ringan daripada rekaman rapat satu jam penuh.

| Analisis (mode adaptive, CPU 4 inti) | Waktu | Hasil |
|---|---|---|
| Tanpa model (VAD energi, tanpa Whisper) | 186 s (3,1 menit) | 263 segmen, 695 frame |
| Whisper base, Silero, wajah, pembeda pembicara, cache kosong | 490 s (8,2 menit) | 263 segmen, 702 frame, 52 potongan ucapan, 211 hasil modul masuk cache |
| Sama, cache terisi | 56 s | Timeline identik byte per byte |

Gerbang 4 lolos untuk target di atas. Untuk video satu jam yang penuh ucapan atau model Whisper `small`, transkripsi di CPU bisa beberapa kali lebih lama; pakai build `whisper-cuda` atau `whisper-metal`. Sisa waktu terbesar di luar Whisper adalah dua decode penuh (proxy dan `scdet`, kini bersamaan) dan pengambilan frame wajah dengan seek per shot.

## Tes

```bash
cargo test --workspace                                                # 389 tes (333 sampai kalibrasi, 56 dari Fase 4)
cargo test --workspace --features vbridge-core/onnx,vbridge-cli/onnx  # 401 tes (tes model asli jalan bila variabel di bawah diisi)
cargo test --workspace --features vbridge-core/ocr,vbridge-cli/ocr    # 393 tes
cargo test --workspace --features vbridge-cli/whisper,vbridge-cli/onnx,vbridge-cli/ocr  # 412 tes
cargo clippy --workspace --all-targets --features vbridge-cli/whisper,vbridge-cli/onnx,vbridge-cli/ocr -- -D warnings
cargo fmt --all --check
```

`--all-features` tidak bisa dipakai lagi karena ikut menyalakan fitur Whisper GPU yang butuh CUDA Toolkit, Metal atau Vulkan SDK. Tes Fase 4 memakai server HTTP palsu lokal untuk `send`, `ask` dan Gemini, menjalankan `vbridge serve` sungguhan di port acak, dan membandingkan timeline dengan dan tanpa cache.

Tes membuat sendiri video uji kecil dengan sumber `lavfi` FFmpeg (tiga adegan, tanpa audio, audio hening, audio terlambat 1 detik, video 2 detik dengan audio 6 detik, rotasi ponsel, piksel anamorfik, MPEG-TS dengan offset waktu, VFR, WebM tanpa durasi, satu shot 65 detik; Fase 2 menambah ucapan sintetis `flite`, akor sinus, derau putih, halaman teks `drawtext` yang berganti, kamera menggeser, teks promo yang bergerak, dan video 1 fps; Fase 3 menambah tekstur diam, geser dan zoom dengan arah yang diketahui, teks bawah layar dan watermark, serta dua suara `flite` bergantian, satu suara, dan dua suara pria). Tidak ada media yang diunduh. Filterbank dicek terhadap keluaran `kaldi-native-fbank` dan embedding CAM++ terhadap onnxruntime Python; angka acuannya disimpan di `crates/vbridge-core/tests/data/`.

Tes model ONNX asli (`tests/onnx_it.rs`) hanya jalan bila variabel berikut diisi, selain itu dilewati:

```bash
export VBRIDGE_ORT_LIB=/path/ke/libonnxruntime.so
export VBRIDGE_SILERO_MODEL=models/silero_vad.onnx
export VBRIDGE_FACE_MODEL=models/version-RFB-320.onnx
export VBRIDGE_FACE_IMAGE=foto-satu-wajah.png
export VBRIDGE_SPEAKER_MODEL=models/wespeaker_en_voxceleb_CAM++.onnx
```

Tes OCR asli (`tests/ocr_it.rs`, fitur `ocr`) butuh `VBRIDGE_OCR_DET=models/text-detection.onnx` dan `VBRIDGE_OCR_REC=models/text-recognition.onnx`. Tes PP-OCR asli (`tests/ppocr_it.rs`, fitur `onnx`) butuh `VBRIDGE_ORT_LIB`, `VBRIDGE_PPOCR_DET` dan `VBRIDGE_PPOCR_REC`. Tes Whisper asli (`tests/whisper_it.rs`, fitur `whisper`, sebaiknya `--release`) butuh `VBRIDGE_WHISPER_MODEL`.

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

## Fase 3: token per menit dan video asli

Diukur dengan build rilis (4 inti) pada tiga video. "Fase 3 penuh" = Silero, UltraFace, OCR dan CAM++. Semua memakai anggaran bawaan `pack`.

| Video | Fase 1 | Fase 2 | Fase 3 gerak saja | Fase 3 penuh |
|---|---|---|---|---|
| Campuran sintetis 38 s (teks bawah layar, geser, zoom, dua suara, halaman kode, promo) | 2.068 (4 gambar) | 1.830 (5) | 1.905 (5) | 1.828 (3 gambar, 43 baris teks layar) |
| video-uji-1.mov, 11 s, iPhone HEVC tegak 1080x1920, kamera genggam | 17.524 (7) | 16.884 (11) | 16.446 (10) | 17.460 (10) |
| video-uji-2.mp4, 10 s, 540x960 tanpa audio, talking head | 3.121 (1) | 3.121 (1) | 1.929 (1, dikecilkan) | 1.929 (1, dikecilkan) |

Angka adalah perkiraan token per menit video, dengan jumlah gambar di dalam kurung. Fase 3 tidak pernah melewati Fase 1 dengan anggaran bawaan. Catatan Fase 3 mengambil sebagian tempat gambar: di video campuran, 43 baris kode dan teks layar menggantikan 2 frame; di video-uji-2, frame turun dari 768 ke 512 px. Waktu analisis Fase 3 penuh: 7,3 s (campuran), 16,6 s (video-uji-1), 2,2 s (video-uji-2); gerak saja hampir sama dengan Fase 2.

Hasil pada video asli:

- **video-uji-1.mov:** HEVC dan orientasi tegak terbaca benar (1080x1920). 7 segmen, profil dominan `action`. Segmen pertama: `geser ke kanan dan ke atas cepat, goyang (kamera genggam)`. Lima segmen berikutnya tanpa kalimat kamera, karena pada proxy 4 fps kamera genggam yang cepat membuat kebanyakan pasang frame tidak terukur. Teks kecil di pojok layar dikenali sebagai teks yang selalu tampil; papan toko terbaca `BGOLDENLAP STUDIOS)`. Judul berhuruf tebal bergaya (misalnya pertanyaan di awal video) hampir tidak terbaca: ocrs menghasilkan potongan seperti `PWBERS` dan `Ptneroaa`. 1 pembicara (1,3 s ucapan).
- **video-uji-2.mp4:** tanpa audio, jalur audio dilewati tanpa galat. 1 segmen `cinematic` dengan 1 wajah, `statis`, dan `ada objek bergerak di tengah frame` (gerak tangan). Bukan `talking_head` karena rasio bicara tidak diketahui tanpa audio. Tidak ada teks layar.

Gerbang 3 (pertanyaan soal gerak dan teks layar terjawab benar oleh model) belum diuji, karena butuh mengirim payload ke API dengan kredensial pengguna. Gerbang 1 dan 2 juga masih menunggu Whisper asli dan uji jawaban model.

## Kalibrasi dengan video asli

Set uji: 13 video, 7 untuk kalibrasi (Big Buck Bunny 60 s, iklan stop-motion Chrome, kamera kelas, dua wajah, lorong toko, rekaman terminal asli, gabungan dua wajah dengan rekaman rapat dua pembicara) dan 6 holdout yang hanya diukur (kamera mobil, lorong kantor, kamera parkir, gabungan satu wajah dengan pidato, dua video pengguna). Sumber, lisensi dan sha256 ada di `eval/manifest.json`; videonya tidak masuk repositori. Kunci jawaban dibuat dari frame rapat tanpa melihat keluaran vbridge (`eval/truth.json`: potongan, label kamera, teks layar, 40 pertanyaan).

```bash
python3 eval/run.py --bin target/release/vbridge --models models/ --out /tmp/eval --ort /path/ke/libonnxruntime.so
python3 eval/score.py /tmp/eval --split calib   # atau holdout, all
cargo run --release --example motion_dump -p vbridge-core -- video.mp4 > gerak.csv
```

Hasil sebelum dan sesudah kalibrasi (Silero, UltraFace, OCR, CAM++, tanpa Whisper):

| Ukuran | Kalibrasi sebelum | Kalibrasi sesudah | Holdout sebelum | Holdout sesudah |
|---|---|---|---|---|
| Potongan: presisi, recall | 1,00, 0,73 | 1,00, 0,73 | 1,00, 0,55 | 1,00, 0,82 |
| Profil dominan benar | 5/7 | 7/7 | 6/6 | 6/6 |
| Kamera (benar, salah, tidak ada) | 8, 2, 2 | 10, 2, 0 | 8, 2, 4 | 9, 1, 4 |
| Teks kunci terbaca OCR | 5/9 | 8/9 | 1/3 | 1/3 |
| Token per menit Fase 3 dibanding Fase 1, terburuk | 1,30 | 0,99 | 1,00 | 1,00 |

Yang diubah, semuanya lewat tes yang gagal dulu:

1. **Potongan bersekor rendah yang terisolasi** (`shots.rs`): potongan kamera mobil (skor 5,8 sampai 8,8) kini terdeteksi; gulir terminal (5,7 berturut-turut) tidak.
2. **Rekaman layar dari piksel yang persis diam** (`visual.rs`, `profile.rs`): terminal yang menggulir (gerak 0,013) dulu terbaca `cinematic`, kamera kelas yang diam (gerak 0,005) terbaca `screen_recording` dan payloadnya 1,3 kali Fase 1. Layar asli 0,996 piksel persis sama; kamera diam asli 0,53 sampai 0,78.
3. **Motion graphics butuh bidang rata**: kamera mobil (holdout) terbaca `motion_graphics` setelah perubahan 1 karena detail di jendela berubah. Grafis asli 0,34 ke atas piksel rata, rekaman kamera 0,06 sampai 0,12. Perubahan ini dipicu video holdout, jadi hasil profil holdout untuk aturan ini tidak lagi sepenuhnya independen.
4. **Kamera diam bila ≥ 10% blok bertekstur tidak berubah** (`motion.rs`): kamera yang bergerak memberi 0 sampai 0,01, kamera diam dengan orang atau mobil besar 0,1 sampai 0,7. Orang yang mendekat kini objek, bukan `zoom in`.
5. **Saringan bentuk kata OCR** (`ocr.rs`).
6. **Frame `puncak_objek`** (`sampler.rs`): pada kamera diam, frame awal, tengah dan akhir sering kosong; mobil atau orang hanya lewat sebentar.
7. **Rekaman layar boleh 768 px, baris teks layar per potongan 3 baris** (`pack.rs`).

Diarisasi tidak diubah: CAM++ memberi 2 pembicara pada rekaman rapat asli dan 1 pada pidato, keduanya benar.

### Gerbang

Pembaca buta: sub-agen Claude terpisah yang hanya melihat isi payload (teks dan gambar, tanpa kunci jawaban dan tanpa video) menjawab 40 pertanyaan; satu sub-agen untuk payload Fase 1, sub-agen baru untuk payload Fase 3. Ini pengganti pengecekan lewat API, bukan pengiriman ke API. Jawaban di `eval/pembaca-buta/` (`answers_f3.json` putaran 1, `answers_f3_r2.json` putaran 2, `answers_f1_r3.json` dan `answers_f3_r3.json` putaran 3), dinilai dengan `eval/grade.py` lalu dicek manual: jawaban yang lolos kata kunci tetapi isinya salah dihitung salah (pbc-1 Fase 1 menyebut mobil dan sepeda tidak terlihat; pbc-1 Fase 3 putaran 1 urutannya salah). Soal transkrip tidak dihitung (39 soal).

## Kalibrasi putaran 2

Yang diubah, semuanya lewat tes yang gagal dulu:

1. **Dissolve** (`visual.rs`, `shots.rs`, `adaptive.rs`): lihat aturan potongan di atas. Recall potongan 0,77 ke 0,85, presisi tetap 1,00.
2. **Kamera diam di latar polos** (`camera.rs`, `motion.rs`): potongan gerak yang median blok diamnya ≥ 0,03 dianggap statis.
3. **Kamera genggam cepat** (`camera.rs`): `bergerak cepat (arah tidak terukur)` alih-alih tanpa kalimat.
4. **PP-OCRv3** (`ppocr.rs`, CLI `--ocr-engine`): skor kotak dari piksel teksnya sendiri, persegi panjang miring lewat momen kedua, potongan miring diluruskan dengan sampel bilinear bila lebih dari 3°; judul beberapa baris digabung (`ocr.rs`).
5. **Pilihan frame** (`sampler.rs`, `pack.rs`): `puncak_objek` per kejadian gerak objek (bukan per jendela 15 s) dan tidak dibuang dHash (objek kecil tidak mengubah dHash seluruh frame); di antara frame kembar berprioritas sama, yang lebih akhir menang (teks bertambah sepanjang shot); frame pertama tiap shot setara `awal_shot`; baris teks layar tersebar dalam waktu.

Sebelum (putaran 1) dan sesudah (putaran 2), Silero, UltraFace, OCR, CAM++, tanpa Whisper. Teks dicocokkan tanpa spasi untuk kedua putaran (OCR kadang menghilangkan spasi antarkata):

| Ukuran | Kalibrasi sebelum | Kalibrasi sesudah | Holdout sebelum | Holdout sesudah |
|---|---|---|---|---|
| Potongan: presisi, recall | 1,00, 0,73 | 1,00, 0,87 | 1,00, 0,82 | 1,00, 0,82 |
| Profil dominan benar | 7/7 | 7/7 | 6/6 | 6/6 |
| Kamera (benar, salah, tidak ada) | 10, 2, 0 | 11, 1, 0 | 9, 1, 4 | 12, 0, 2 |
| Teks kunci terbaca OCR | 8/9 | 8/9 | 1/3 | 3/3 |
| Token per menit Fase 3 dibanding Fase 1: terburuk, rata-rata | 0,99, 0,88 | 0,99, 0,92 | 1,00, 0,83 | 1,00, 0,86 |

Ambang dissolve, latar polos dan kamera cepat dikalibrasi dengan Big Buck Bunny, iklan Chrome, video dua wajah dan video-uji-1; video-uji-1 holdout, jadi hasil kamera holdout tidak sepenuhnya independen. PP-OCR dipilih tanpa menyetel ambang pada video uji (ambang bawaan PaddleOCR).

| Gerbang | Putaran 1 | Putaran 2 | Putaran 3 (Whisper asli) |
|---|---|---|---|
| 1. Transkrip dan shot benar | Shot recall 0,77 (20/26), presisi 1,00. Transkrip belum diuji. | Shot recall 0,85 (22/26), presisi 1,00. Transkrip belum diuji (unduhan model diblokir). | Shot sama. Transkrip dengan `ggml-small.bin`: pidato JFK WER 0,00; rekaman rapat dua pembicara terbaca utuh, cap waktu dan label pembicara konsisten dengan isi (tidak ada acuan kata per kata, jadi tanpa WER); 8 dari 8 video tanpa ucapan tidak menghasilkan transkrip. Lolos untuk bahasa Inggris. Bahasa Indonesia (klip WhatsApp pengguna 21 s, 55 kata, teks acuan dari pengguna): bahasa terdeteksi otomatis, tanpa pengulangan atau kalimat karangan, WER `ggml-small` 0,40, `large-v3-turbo` 0,345, turbo dengan `--whisper-prompt` kosakata 0,31 (prompt itu memuat nama yang ada di teks acuan, jadi angka ini tidak independen). Hampir semua salah di istilah Inggris dan nama (`AI` → `EA`, `ChatGPT` → `CGPT`, `Bojonegoro` → `Bucun Negara`, `tech stack` → `tag-tag`); 3 dari 19 kata yang dihitung salah hanya beda ejaan dengan acuan (`Legends`, `portrait`, `thank`). Bahasa Indonesia jalan dengan makna terjaga, tetapi baru satu klip. |
| 2. Token per menit turun, jawaban tetap benar | Fase 3 rata-rata 0,86 kali Fase 1. Benar: Fase 1 31/39, Fase 3 32/39. | Fase 3 rata-rata 0,89 kali Fase 1. Benar: Fase 1 31/39, Fase 3 36/39. | Fase 3 rata-rata 0,90 kali Fase 1, tertinggi 0,998. Dengan transkrip, 40 soal: Fase 1 33/40, Fase 3 **38/40**; soal isi Fase 3 18/18. Lolos. |
| 3. Pertanyaan gerak dan teks layar | Fase 3 16/20, Fase 1 15/20. | Fase 3 17/20, Fase 1 15/20. | Fase 3 **18/20** (teks 7/8, gerak 11/12), Fase 1 15/20. Daftar file `ls` kini terbaca (frame terminal kosong tidak lagi jadi satu-satunya gambar). Masih salah: logo 3D Big Buck Bunny, arah mobil putih di kamera parkir. Lolos sebagian. |

## Kalibrasi putaran 3

1. **Whisper asli** (`whisper.rs`, `transcribe.rs`): beam search 5, tag suara, penanda `>>` dan gumaman dibuang; `eval/score.py` menghitung WER (acuan JFK di `eval/truth.json`) dan kata karangan di video tanpa ucapan.
2. **Frame kosong mengalah** (`sampler.rs`): rekaman terminal dulu hanya mengirim frame 0,5 s yang kosong.
3. **Dicoba lalu dibatalkan:** kalimat gerak objek per kejadian bercap waktu (`ada objek bergerak: 14.2–19.5 s di kiri frame, ke arah kiri atas`). Catatannya memakan anggaran sehingga 3 video kehilangan satu gambar; pembaca buta lalu salah di 2 soal isi yang sebelumnya benar, dan soal arah mobil tetap salah.

4. **Celah waktu terbesar** (`budget.rs`): di dalam satu prioritas, frame berikutnya yang paling jauh dalam waktu dari semua frame yang sudah masuk. Setelah perubahan 2 membuang frame parkiran yang kosong, pemilihan merata per indeks memilih orang dua kali dan melewatkan mobil putih (pbc-1 sempat salah); kini orang, mobil putih, pesepeda dan mobil kedua masuk.

Jawaban pembaca buta putaran 3 di `eval/pembaca-buta/answers_f1_r3.json` dan `answers_f3_r3.json` (pembaca baru untuk 6 video yang payloadnya berubah setelah perubahan 4; payload Fase 1 tidak berubah).

## Yang belum

- **Transkripsi bahasa Indonesia baru diuji dengan satu klip** (21 s, WER 0,31 sampai 0,40); istilah Inggris dan nama sering salah dengar, `--whisper-prompt` membantu sedikit. Bahasa Inggris sudah diuji (pidato dan rekaman rapat). Tes biasa memakai transcriber palsu; tes Whisper asli jalan bila `VBRIDGE_WHISPER_MODEL` diisi.
- **Ambang dikalibrasi dengan 13 video asli saja**, 1 sampai 3 per jenis; belum ada ucapan bahasa Indonesia berlisensi bebas, talking head asli dengan suara sinkron, atau rekaman layar aplikasi grafis. VAD energi bisa menganggap musik yang berdenyut kuat sebagai ucapan; pakai Silero untuk rasio bicara yang lebih andal.
- Tanpa `--face-model`, foto diam dengan narasi bisa terbaca `screen_recording` (gerak nol dan tepi padat); video talking head asli biasanya bergerak sedikit sehingga tidak kena aturan ini.
- **Fase 4 belum diuji di perangkat sungguhan:** GPU (CUDA, Metal, Vulkan, DirectML), API Claude dan Gemini asli (hanya server palsu lokal; HTTPS ke API asli belum dicoba), dan Windows atau macOS (hanya kompilasi lintas platform). Rumus token gambar Gemini adalah perkiraan.
- Server HTTP tidak menyimpan daftar job antar-restart dan menganalisis satu job per waktu.
- **Gerak kamera dari proxy 4 fps:** cukup untuk geser, zoom dan tilt yang wajar, tetapi kamera genggam yang cepat atau geser lebih dari sekitar 0,65 lebar frame per detik sering tidak terukur: kalimatnya `bergerak cepat (arah tidak terukur)` atau, di segmen di bawah 1 s, tidak ada. Gerak objek hanya posisi dan arah, tanpa nama objek. Kamera diam di depan latar polos kini statis bila sekurangnya 3% blok diam; video dua wajah 0 sampai 30 s masih terbaca zoom out pelan. Logo atau teks diam yang menutupi 10% blok bertekstur di atas kamera yang bergerak membuat pasang itu terbaca diam. Deteksi klik di rekaman layar belum ada. Proxy yang lebih rapat untuk profil `action` adalah kandidat Fase 4.
- **OCR:** PP-OCRv3 (kamus China dan Latin) membaca judul bergaya dan baris miring, tetapi logo 3D seperti judul Big Buck Bunny masih salah baca, spasi antarkata kadang hilang (`Openanewbrowser.`), dan penggabung judul kadang menggabung dua teks yang kebetulan bertumpuk (dua label kecil). ocrs masih pratinjau awal dan hanya huruf Latin (aksara Jawa atau Arab butuh Tesseract). Teks bergaya tebal, miring atau bergerak cepat sering salah baca; ocrs tidak memberi skor keyakinan, jadi sampah disaring dari panjang, porsi huruf dan bentuk kata (huruf besar kecil berselang-seling, huruf berulang 4 kali, kata tanpa vokal); potongan huruf besar pendek dari tekstur (`TZEA`, `MHAU`) masih lolos. Satu frame yang gagal dibaca menghentikan seluruh analisis. Frame dengan sedikit blok bertekstur bisa memberi `valid` tinggi dari sedikit blok.
- **Pembeda pembicara eksperimental:** ambang MFCC (0,33) dan CAM++ (0,6) hanya dikalibrasi dengan suara sintetis `flite`; suara asli, musik bervokal dan ruangan bergema belum diuji. Ucapan di bawah 0,5 s tidak berlabel. Pengelompokan O(n³) terhadap jumlah jendela: sekitar 12 s untuk satu jam ucapan, perlu dipercepat untuk video berjam-jam.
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
  visual.rs     M1/M4: proxy abu-abu, selisih frame, dHash, kepadatan tepi, gerak global
  motion.rs     M7: block matching piramida, model geser-skala-putar, objek dari sisa
  camera.rs     M7: kalimat gerak kamera dan objek per segmen
  ocr.rs        M8: frame kandidat, pembersih baris, dedupe teks layar
  ocrs_reader.rs M8: pembaca ocrs (fitur `ocr`)
  ppocr.rs      M8: pembaca PP-OCRv3 (detektor DB, potongan miring, pengenal CTC; fitur `onnx`)
  fbank.rs      M2: filterbank log-mel 80 bin setara Kaldi, MFCC
  diarize.rs    M2: jendela ucapan, embedding MFCC, pengelompokan, label pembicara
  speaker_onnx.rs M2: embedding CAM++ WeSpeaker (fitur `onnx`)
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
  cache.rs      cache per modul (Fase 4)
  gpu.rs        hwaccel FFmpeg, perangkat ONNX, backend GPU Whisper (Fase 4)
  answer.rs     membaca jawaban Claude dan Gemini (Fase 4)
  longform.rs   video panjang dua tahap: potongan, rentang, pembatasan timeline (Fase 4)
crates/vbridge-cli/src/main.rs   perintah analyze, pack, send, ask, serve
crates/vbridge-cli/src/client.rs klien HTTP ke API model (Fase 4)
crates/vbridge-cli/src/server.rs server HTTP (Fase 4)
crates/vbridge-core/examples/analyze.rs  contoh pemakaian pustaka
crates/vbridge-core/examples/motion_dump.rs  statistik proxy per frame (CSV) untuk kalibrasi
crates/vbridge-core/examples/ocr_image.rs    baca gambar dengan ocrs atau PP-OCR (fitur `ocr` dan `onnx`)
eval/                            set uji video asli: manifes, kunci jawaban, run.py, score.py, grade.py, jawaban pembaca buta
docs/superpowers/plans/          rencana kerja Fase 1, 2, 3, kalibrasi dan Fase 4
.github/workflows/ci.yml         CI Linux, macOS, Windows (belum pernah jalan)
```
