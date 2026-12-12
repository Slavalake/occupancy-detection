# Occupancy Detection

Proyek Final Kecerdasan Buatan — Iskandar Zacfaron, E1E125044, Universitas Halu Oleo.

Sistem mendeteksi ruangan kosong/terisi menggunakan Extra Trees dan AdaBoost,
kemudian menghasilkan rekomendasi melalui 12 aturan Forward Chaining–Certainty
Factor. Antarmuka tersedia sebagai formulir Google Colab.

## Data

- Sumber utama: [UCI Occupancy Detection](https://archive.ics.uci.edu/dataset/357/occupancy+detection).
- DOI: https://doi.org/10.24432/C5X01N; lisensi dataset **CC BY 4.0**.
- 20.560 rekaman; fitur suhu, kelembapan, cahaya, CO₂, dan rasio kelembapan.
- Data latih 8.143 rekaman; dua berkas uji 2.665 dan 9.752 rekaman.
- Jadwal lokal penelitian berasal dari dokumen Teknik Informatika UHO semester
  ganjil 2026/2027, dibatasi pada 13 kegiatan IT-LAB.SI. Dokumen internal dan CSV
  jadwal aktual tidak disertakan dalam repo ini. Gunakan data lokal yang diizinkan.

Format CSV jadwal: `room_id,day_of_week,start_time,end_time,source,verified_date`.
Hari 0=Senin sampai 6=Minggu; waktu HH:MM. Jadwal bukan bukti keterisian aktual.

## Metode dan hasil

Lima fold expanding-window, jeda 60 rekaman, seed 42. Parameter dipilih dari
macro-F1 validasi data latih saja. Uji 1 merupakan periode sebelum latih,
sedangkan uji 2 sesudah latih; hasilnya dilaporkan terpisah.

| Model | CV macro-F1 | Akurasi uji 1 | Akurasi uji 2 | Macro-F1 uji 2 |
| --- | --- | --- | --- | --- |
| Extra Trees | 0,8566 | 95,08% | 97,73% | 0,9671 |
| AdaBoost | 0,8814 | 97,26% | 96,70% | 0,9481 |

AdaBoost dipilih berdasarkan validasi. Extra Trees unggul pada uji kedua;
keunggulan tidak berlaku untuk semua periode. Seluruh 23 pemeriksaan aturan
lulus; ini uji spesifikasi, bukan validasi pakar atau efektivitas lapangan.
Angka berasal dari run Colab yang digunakan pada paper. Detail ada di CSV hasil.

CF kesimpulan = minimum dukungan premis × bobot aturan. Dukungan berulang memakai
maksimum agar bukti saling bergantung tidak dihitung ganda. Bobot merupakan asumsi
awal. Skor model dan CF bukan probabilitas terkalibrasi atau persentase energi hemat.

## Berkas

- `Occupancy_Detection.ipynb`: notebook mandiri, termasuk kode, pengujian dan formulir.
- `train_evaluate.py`, `rule_engine.py`, `test_rules.py`: kode yang dapat dibaca terpisah.
- `ringkasan_evaluasi.csv`, `pengujian_aturan.csv`: hasil run Colab.
- `sensitivitas_cf.csv`: hasil sensitivitas skenario.
- `requirements-colab.txt`: versi pustaka eksplisit pada sel persiapan Colab.
- `DEVELOPMENT.md`: catatan proses dan batas riwayat Git.
- `AI_USAGE.md`: pernyataan bantuan AI.

