# Riwayat pengembangan vbridge

vbridge dibangun bertahap mengikuti dokumen arsitektur "Arsitektur bridge video ke token berbasis Rust". Halaman ini mencatat apa yang ditambah di tiap fase, cara mengukurnya (gerbang), dan hasil kalibrasi dengan video asli. Untuk pemakaian sehari-hari, lihat [README](../README.md) dan [referensi](referensi.md).

## Fase 1 sampai 3

`vbridge` mengubah satu file video menjadi bahan yang bisa dibaca model AI:

- `timeline.json`: info media dan daftar segmen berurutan waktu. Tiap segmen membawa rentang waktu, nomor shot, frame kunci dan transkrip yang jatuh di rentangnya.
- `frames/`: satu frame JPEG per segmen.
- `payload.json` (perintah `pack`): badan permintaan Claude Messages API atau Gemini `generateContent` yang siap dikirim, berisi teks dan gambar berselang-seling sesuai urutan waktu.

Fase 1 (probe, audio 16 kHz, Whisper bercap waktu, deteksi shot dengan `scdet`, satu frame per segmen, `timeline.json`, payload untuk Claude) tetap ada sebagai `--sampler fixed`. Fase 2 menambah mode `adaptive` (bawaan CLI):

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

## Fase 4

Fase 4 menambah cache per modul, GPU bila ada, adapter Gemini, video panjang dua tahap, perintah `send` dan `ask`, server HTTP (`vbridge serve`), pustaka `vbridge-core` yang siap dikemas sebagai crate, dan build Windows. Detailnya di bagian "Fase 4" pada [referensi](referensi.md); hasil Gerbang 4 (video 1 jam) juga ada di sana.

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

1. **Dissolve** (`visual.rs`, `shots.rs`, `adaptive.rs`): lihat aturan potongan di bagian "Isi timeline.json" pada [referensi](referensi.md). Recall potongan 0,77 ke 0,85, presisi tetap 1,00.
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
