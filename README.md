# BrewMetrics — Implementasi Metode Numerik dalam Optimasi Harga Jual dan Prediksi Penjualan pada Usaha Kedai Kopi

Aplikasi komputasi numerik modular berbasis **Python, NumPy, Matplotlib**, dan **Streamlit** (dilengkapi mode CLI interaktif berwarna sesuai panduan proyek **Komputasi Numerik**).

## Struktur Source Code

```text
proyek_numerik_kedai_kopi/
├── main.py                # Menu CLI interaktif berwarna, studi kasus Kedai Kopi, & pengujian QA
├── akar_spl.py            # Bisection, Newton-Raphson, Eliminasi Gauss + Partial Pivoting
├── kurva_visual.py        # Interpolasi Lagrange, Regresi Linear/Polinomial, & grafik 300 DPI
├── integrasi_galat.py     # Trapezoidal, Simpson 1/3, galat mutlak/relatif, R²/RMSE, residual SPL
├── app.py                 # Aplikasi Web Interaktif BrewMetrics (Login RBAC, 4 Langkah)
├── laporan_pdf.py         # Generator Laporan Eksekutif PDF 5 Halaman (PdfPages)
├── data_kedai_kopi.json   # Katalog default 6 produk kopi & parameter operasional
├── users_kedai_kopi.json  # Data akun & hak akses RBAC (hash SHA-256)
├── requirements.txt       # Daftar pustaka Python
└── .streamlit/config.toml # Konfigurasi tema terang aplikasi web
```

## Fitur Utama

- **6 Metode Komputasi Numerik Terhubung:** Regresi Linear & Kuadratik, Interpolasi Lagrange (dengan peringatan ekstrapolasi), Bisection, Newton-Raphson, Eliminasi Gauss + *Partial Pivoting*, serta Integrasi Trapezoidal & Simpson 1/3.
- **Kontrol Akses Berbasis Peran (RBAC):**
  - **Owner** (`admin`): Akses penuh Langkah 1–3, hapus permanen produk, dan **Kelola Akun Karyawan** (Langkah 4).
  - **Store Manager** (`manager`): Akses Langkah 1–3 (kelola data operasional, dashboard, verifikasi, & ekspor laporan).
  - **Staff Operasional** (`staff`): Akses Langkah 2 (*read-only* pantau rekomendasi harga & target produksi).
- **Dashboard & Ekspor:** Simulasi harga *real-time* pada kurva laba, 6 pemeriksaan keandalan & uji proteksi sistem, unduh **Laporan PDF (5 halaman)**, dan unduh **8 Grafik PNG 300 DPI (ZIP)**.

## Cara Menjalankan

1. Instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan **Aplikasi Web (BrewMetrics)**:
   ```bash
   streamlit run app.py
   ```
3. Atau jalankan **Mode Terminal CLI**:
   ```bash
   python main.py
   ```
4. Atau jalankan **Mode Otomatis Penuh** (semua metode + 6 uji QA + simpan 8 grafik):
   ```bash
   python main.py --auto
   ```
