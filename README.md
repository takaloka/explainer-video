# vbridge

Model AI seperti Claude atau Gemini bisa membaca teks dan gambar, tapi tidak bisa langsung "menonton" video panjang. Kalau semua frame dikirim, biayanya mahal dan konteksnya cepat penuh. Kalau frame diambil asal, momen pentingnya bisa terlewat.

**vbridge** menjembatani itu. Kamu beri satu file video, vbridge menontonnya dulu: mendengarkan suaranya, mencari pergantian adegan, melihat gerak kamera, membaca teks di layar, lalu memilih frame yang benar-benar penting. Hasilnya ringkasan berurutan waktu yang bisa langsung kamu kirim ke model, dengan jumlah token yang terkendali.

Ditulis dengan Rust dan memakai FFmpeg. Semua analisis jalan di komputermu sendiri. vbridge tidak mengirim apa pun ke internet, kecuali kamu sendiri menyuruhnya lewat `send` atau `ask`.

## Mulai cepat

Yang kamu butuhkan: [Rust](https://rustup.rs) 1.88 atau lebih baru, dan FFmpeg (termasuk `ffprobe`) yang bisa dipanggil dari terminal.

```bash
git clone https://github.com/takaloka/explainer-video
cd explainer-video
cargo build --release
```

Analisis sebuah video:

```bash
./target/release/vbridge analyze video.mp4 -o hasil/
```

Di folder `hasil/` sekarang ada `timeline.json` (isi video per segmen waktu) dan folder `frames/` (gambar yang dipilih). Lalu tanyakan sesuatu tentang videonya ke model, memakai kunci API milikmu sendiri:

```bash
export ANTHROPIC_API_KEY=...
./target/release/vbridge ask hasil/ --model <id-model> --prompt "Apa yang dibicarakan di menit pertama?"
```

`<id-model>` diisi ID model yang mau kamu pakai. Build bawaan ini belum punya transkripsi suara; untuk itu lihat bagian berikut.

## Supaya hasilnya lebih lengkap

Build bawaan sudah bisa memotong adegan, membaca gerak kamera dan memilih frame. Fitur lain dinyalakan saat build, dan sebagian butuh file model yang diunduh terpisah (model tidak ikut di repositori ini):

| Ingin | Build dengan | Butuh |
|---|---|---|
| Transkrip ucapan (Whisper, termasuk bahasa Indonesia) | `--features whisper` | CMake, compiler C/C++, file model Whisper ggml |
| Deteksi ucapan yang lebih akurat (Silero), deteksi wajah, pembeda pembicara dengan model CAM++ | `--features onnx` | Pustaka ONNX Runtime dan file model ONNX |
| Membaca teks di layar | `--features ocr` atau `onnx` | File model OCR |

Contoh transkrip bahasa Indonesia:

```bash
cargo build --release --features whisper
./target/release/vbridge analyze video.mp4 -o hasil/ \
  --whisper-model models/ggml-large-v3-turbo-q5_0.bin --language id \
  --whisper-prompt "Takaloka, Bojonegoro"
```

`--whisper-prompt` berisi kata yang sering salah dengar, misalnya nama merek atau kota. Daftar lengkap model, tempat mengunduhnya, dan semua opsinya ada di [referensi](docs/referensi.md).

## Cara kerjanya, singkat

1. **Dengar:** audio diambil, bagian yang berisi ucapan dicari, lalu ditranskrip bila Whisper dipasang.
2. **Lihat:** vbridge mencari pergantian adegan, gerak kamera (geser, zoom, goyang), wajah, dan teks di layar.
3. **Kenali jenisnya:** tiap adegan diberi profil, misalnya orang bicara ke kamera, rekaman layar, motion graphics, adegan aksi atau musik. Profil ini menentukan berapa banyak frame yang perlu diambil. Orang yang bicara di depan kamera cukup satu frame tiap 10 detik, sedangkan rekaman layar diambil setiap kali tampilannya berubah.
4. **Kemas:** semuanya disusun berurutan waktu: teks dulu, lalu frame menurut kepentingannya. Kalau anggaran token tidak cukup, gambar diperkecil dulu sebelum ada yang dibuang.

Secara bawaan, biaya tokennya dijaga setara cara paling sederhana (satu frame di tengah tiap segmen), tapi frame yang masuk dipilih lebih tepat.

## Perintah yang tersedia

| Perintah | Gunanya |
|---|---|
| `vbridge analyze` | Menganalisis video, menulis `timeline.json` dan `frames/` |
| `vbridge pack` | Menyusun badan permintaan untuk Claude atau Gemini (`payload.json`), tanpa mengirim |
| `vbridge send` | Mengirim payload ke API dengan kuncimu sendiri |
| `vbridge ask` | `pack` dan `send` sekaligus. Video di atas 20 menit otomatis dibaca dua tahap: ringkasan dulu, lalu bagian yang relevan saja |
| `vbridge serve` | Server HTTP: unggah video, analisis di latar belakang, ambil hasilnya |

Jalankan `vbridge <perintah> --help` untuk semua opsi. Beberapa contoh lain:

```bash
# Hanya menyusun payload, untuk dikirim sendiri nanti
./target/release/vbridge pack hasil/ --model <id-model> -o hasil/payload.json \
  --prompt "Apa yang dibicarakan di menit pertama?"

# Payload untuk Gemini
./target/release/vbridge pack hasil/ --target gemini --model <id-model-gemini> -o gemini.json

# Pakai GPU bila ada
./target/release/vbridge analyze video.mp4 -o hasil/ --gpu
```

Hasil yang mahal (transkrip, deteksi adegan, OCR) disimpan di cache. Menganalisis video yang sama untuk kedua kalinya jauh lebih cepat: video 1 jam di CPU 4 inti (dengan Whisper base) makan sekitar 8 menit pertama kali, dan 56 detik saat diulang.

## Yang perlu kamu tahu

- **Bahasa Indonesia baru diuji dengan satu klip.** Maknanya terjaga, tapi istilah Inggris dan nama sering salah dengar. `--whisper-prompt` sedikit membantu.
- **GPU, API Claude dan Gemini asli, serta Windows dan macOS belum dicoba di perangkat sungguhan.** Yang sudah diuji adalah cadangan CPU, server API palsu, dan kompilasi lintas platform.
- **Kamera genggam yang bergerak cepat** sering tidak terukur arahnya, dan teks bergaya (tebal, miring, bergerak) kadang salah baca.
- **Pembeda pembicara masih eksperimental.**

Daftar batasan lengkapnya ada di [referensi](docs/referensi.md#batasan-yang-diketahui).

## Untuk pengembang

```bash
cargo test --workspace     # 389 tes, video uji dibuat sendiri dengan FFmpeg
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
```

Inti analisisnya juga bisa dipakai sebagai pustaka Rust (`crates/vbridge-core`, contoh di `crates/vbridge-core/examples/analyze.rs`). CI di GitHub menguji Linux, macOS dan Windows di setiap push.

## Dokumentasi lain

- [Referensi](docs/referensi.md): syarat dan model, semua opsi, isi `timeline.json`, cara kerja anggaran token, server HTTP, tes, struktur kode.
- [Riwayat pengembangan](docs/riwayat-pengembangan.md): fase 1 sampai 4, gerbang uji, dan hasil kalibrasi dengan video asli.
