# Dashboard Analitik Instagram

Dashboard analitik komprehensif berbasis Streamlit untuk analisis performa akun Instagram, memberikan wawasan mendalam tentang metrik engagement, analisis sentimen, optimasi konten, dan rekomendasi strategis.

## 📊 Gambaran Umum

Dashboard ini menganalisis data Instagram untuk memberikan wawasan yang dapat ditindaklanjuti bagi pembuat konten dan bisnis. Ini memproses data posting termasuk likes, komentar, reach, impresi, dan keterangan untuk menghasilkan analitik komprehensif dan rekomendasi bertenaga AI.

## 🚀 Fitur

### Analitik Inti
- **Dashboard KPI**: Metrik performa real-time termasuk tingkat engagement, reach, dan indeks performa konten
- **Analisis Sentimen**: Penilaian sentimen otomatis dari keterangan menggunakan VADER dan TextBlob
- **Optimasi Hashtag**: Analisis performa hashtag dengan korelasi engagement
- **Analisis Waktu**: Waktu posting optimal dan wawasan performa hari dalam seminggu
- **Analisis Konten**: Perbandingan performa di berbagai jenis konten (foto, reel, carousel)

### Fitur Lanjutan
- **Mesin Rekomendasi**: Rekomendasi strategis bertenaga AI untuk perbaikan konten
- **Analisis Korelasi**: Hubungan statistik antara berbagai metrik engagement
- **Generasi Word Cloud**: Representasi visual kata-kata yang paling sering digunakan dalam keterangan
- **Laporan Otomatis**: Ekspor laporan PDF dan Excel komprehensif
- **Preprocessing Data**: Pembersihan dan normalisasi otomatis data Instagram

### Manajemen Data
- **Integrasi Database**: Penyimpanan dan pengambilan data berbasis SQLite
- **Sumber Data Ganda**: Dukungan untuk upload file CSV dan Excel
- **Generasi Data Sampel**: Data sampel realistis bawaan untuk pengujian
- **Ekspor Data**: Beberapa format ekspor untuk analisis lebih lanjut

## 🛠️ Instalasi

### Prasyarat
- Python 3.8 atau lebih tinggi
- Manajer paket pip

### Pengaturan
1. Klon repositori:
```bash
git clone <repository-url>
cd instagram-analytics-dashboard
```

2. Instal dependensi:
```bash
pip install -r requirements.txt
```

3. Jalankan aplikasi:
```bash
streamlit run app.py
```

## 📋 Persyaratan Data

Dashboard menerima data Instagram dalam format CSV atau Excel dengan kolom berikut:

### Kolom Wajib
- `post_id`: Pengidentifikasi unik untuk setiap posting
- `caption`: Teks keterangan posting
- `hashtags`: Hashtag yang dipisahkan koma (dapat diekstrak otomatis dari keterangan)
- `likes`: Jumlah likes
- `comments`: Jumlah komentar
- `shares`: Jumlah shares
- `saves`: Jumlah saves
- `reach`: Reach posting
- `impressions`: Impresi posting
- `followers`: Jumlah pengikut pada saat posting
- `date`: Tanggal posting (format YYYY-MM-DD)
- `type`: Jenis konten (photo, reel, carousel)

### Kolom Opsional
- `sentiment_score`: Skor sentimen yang telah dihitung sebelumnya (dihasilkan otomatis jika hilang)

## 📁 Struktur Proyek

```
instagram-analytics-dashboard/
├── app.py                 # Aplikasi Streamlit utama
├── main.py               # Titik masuk alternatif
├── requirements.txt      # Dependensi Python
├── README.md            # Dokumentasi proyek
├── dummy_instagram_data.csv    # Data CSV sampel
├── dummy_instagram_data.xlsx   # Data Excel sampel
├── data/
│   └── instagram_data.db      # Database SQLite
└── modules/
    ├── __init__.py
    ├── content_analysis.py    # Analisis performa konten
    ├── data_preprocessing.py  # Utilitas pembersihan data
    ├── database.py           # Operasi database
    ├── kpi_analysis.py       # Perhitungan KPI
    ├── recommendation_engine.py # Rekomendasi AI
    ├── report_generator.py   # Generasi laporan PDF/Excel
    ├── sentiment_analysis.py # Penilaian sentimen
    ├── statistical_analysis.py # Komputasi statistik
    └── time_analysis.py      # Analisis berbasis waktu
```

## 🎯 Penggunaan

### Memulai
1. Luncurkan dashboard menggunakan `streamlit run app.py`
2. Upload data Instagram Anda melalui sidebar atau hasilkan data sampel
3. Jelajahi tab analisis yang berbeda:
   - **Dashboard**: Gambaran umum dengan metrik dan grafik utama
   - **Analisis KPI**: Indikator performa terperinci
   - **Analisis Sentimen**: Wawasan sentimen audiens
   - **Analisis Hashtag**: Optimasi performa hashtag
   - **Analisis Waktu**: Jadwal posting optimal
   - **Analisis Konten**: Performa jenis konten
   - **Rekomendasi**: Saran strategis bertenaga AI
   - **Laporan**: Ekspor laporan komprehensif

### Upload Data
- Dukungan untuk file CSV dan Excel
- Preprocessing dan validasi data otomatis
- Umpan balik real-time tentang kualitas data

### Fitur Analisis
- Grafik dan visualisasi interaktif menggunakan Plotly
- Desain responsif dengan UI modern
- Perhitungan KPI real-time
- Analisis sentimen otomatis
- Pelacakan performa hashtag

## 🤖 Mesin Rekomendasi

Sistem rekomendasi bertenaga AI menyediakan:

### Rekomendasi Waktu
- Jam posting optimal berdasarkan data engagement
- Hari terbaik dalam seminggu
- Waktu konten musiman

### Rekomendasi Konten
- Jenis konten dengan performa teratas
- Saran optimasi hashtag
- Rekomendasi panjang dan gaya keterangan

### Rekomendasi Engagement
- Strategi untuk meningkatkan tingkat engagement
- Optimasi sentimen konten
- Saran interaksi audiens

## 📊 Metrik Utama

### KPI Utama
- **Tingkat Engagement**: (Likes + Komentar + Saves) / Reach × 100
- **Indeks Performa Konten (CPI)**: Skor tertimbang dari metrik engagement
- **Efisiensi Reach**: Rasio Impresi vs Reach
- **Tingkat Pertumbuhan Pengikut**: Peningkatan pengikut bulan ke bulan

### Metrik Sentimen
- **Skor Sentimen**: Analisis sentimen komposit (-1 sampai +1)
- **Distribusi Sentimen**: Rasio posting Positif/Netral/Negatif
- **Tren Sentimen**: Perubahan sentimen dari waktu ke waktu

## 🔧 Detail Teknis

### Library yang Digunakan
- **Streamlit**: Kerangka aplikasi web
- **Pandas**: Manipulasi dan analisis data
- **Plotly**: Visualisasi interaktif
- **Scikit-learn**: Utilitas machine learning
- **VADER**: Analisis sentimen media sosial
- **TextBlob**: Pemrosesan teks dan sentimen
- **SQLite**: Penyimpanan database
- **FPDF**: Generasi laporan PDF
- **XlsxWriter**: Generasi laporan Excel

### Fitur Performa
- Pemrosesan data efisien untuk dataset besar
- Caching untuk performa yang lebih baik
- Desain responsif untuk mobile dan desktop
- Penanganan error dan validasi data

## 📈 Data Sampel

Aplikasi ini menyertakan generasi data sampel untuk pengujian:
- Metrik engagement realistis
- Jenis konten dan keterangan yang bervariasi
- Data time-series yang mencakup beberapa bulan
- Kombinasi hashtag yang beragam

## 🤝 Berkontribusi

1. Fork repositori
2. Buat branch fitur (`git checkout -b feature/FiturHebat`)
3. Commit perubahan Anda (`git commit -m 'Tambahkan beberapa FiturHebat'`)
4. Push ke branch (`git push origin feature/FiturHebat`)
5. Buka Pull Request

## 📄 Lisensi

Proyek ini dilisensikan di bawah Lisensi MIT - lihat file LICENSE untuk detail.

## 📞 Dukungan

Untuk pertanyaan atau dukungan:
- Buka issue di GitHub
- Periksa dokumentasi
- Tinjau struktur data sampel

## 🔄 Pembaruan

### Versi 1.0.0
- Rilis awal dengan fitur analitik inti
- Analisis sentimen dan mesin rekomendasi
- Generasi laporan PDF dan Excel
- Desain dashboard responsif

---

**Catatan**: Dashboard ini dirancang untuk tujuan pendidikan dan analitik. Selalu pastikan Anda memiliki otorisasi yang tepat untuk menganalisis data Instagram dan mematuhi ketentuan layanan platform.
