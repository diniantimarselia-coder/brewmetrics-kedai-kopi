"""
main.py — Aplikasi Utama CLI Colorful Komputasi Numerik Kedai Kopi (Anggota 1)

Judul Proyek:
Implementasi Metode Numerik dalam Optimasi Harga Jual dan Prediksi Penjualan
pada Usaha Kedai Kopi

Mengintegrasikan seluruh modul sesuai panduan praktikum:
- akar_spl.py       : Bisection, Newton-Raphson, Eliminasi Gauss (Partial Pivoting)
- kurva_visual.py   : Interpolasi Lagrange, Regresi Polinomial/Linear, Plotting Matplotlib
- integrasi_galat.py: Integrasi Trapezoidal, Simpson 1/3, Analisis Galat & Pengujian

Cara menjalankan:
- Mode interaktif CLI : python main.py
- Mode otomatis penuh : python main.py --auto
- Dashboard Web UI    : streamlit run app.py
"""

import os
import sys
import numpy as np

from akar_spl import bisection, eliminasi_gauss, newton_raphson
from integrasi_galat import (
    hitung_galat,
    hitung_metrik_regresi,
    hitung_residual_spl,
    simpson_13,
    trapezoidal,
)
from kurva_visual import (
    interpolasi_lagrange,
    plot_akar_fungsi,
    plot_alokasi_menu,
    plot_area_integral,
    plot_galat_integral,
    plot_konvergensi,
    plot_kurva_data,
    plot_optimasi_laba,
    plot_perbandingan_regresi,
    regresi_polinomial,
)

# Aktifkan warna ANSI di terminal Windows
if os.name == "nt":
    os.system("")


class Warna:
    """Kode warna ANSI agar tampilan CLI interaktif lebih cerah dan mudah dibaca."""
    RESET = "\033[0m"
    TEBAL = "\033[1m"
    EMAS = "\033[93m"
    CYAN = "\033[96m"
    HIJAU = "\033[92m"
    MERAH = "\033[91m"
    MAGENTA = "\033[95m"
    BIRU = "\033[94m"
    ABU = "\033[90m"


# ==============================================================================
# KONFIGURASI & DATA STUDI KASUS: KEDAI KOPI NUSANTARA
# Menu Andalan: Kopi Susu Gula Aren
# Satuan harga & biaya: Ribu Rupiah (misal 20.0 = Rp20.000)
# ==============================================================================

FOLDER_GRAFIK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_grafik")

# Data historis harga jual (ribu Rp/gelas) vs permintaan harian (gelas/hari)
HARGA_HIST = np.array([14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0])
PENJUALAN_HIST = np.array([168.0, 155.0, 143.0, 124.0, 109.0, 87.0, 67.0, 43.0])

# Parameter operasional default menu Kopi Susu Gula Aren
HPP_DEFAULT = 8.5            # Biaya variabel (HPP) Rp8.500 / gelas
BIAYA_TETAP_DEFAULT = 450.0  # Biaya tetap harian (sewa, listrik, gaji) Rp450.000 / hari


def garis(karakter: str = "=", panjang: int = 78) -> str:
    return karakter * panjang


def judul_seksi(teks: str) -> None:
    print(f"\n{Warna.EMAS}{Warna.TEBAL}{garis()}{Warna.RESET}")
    print(f"{Warna.CYAN}{Warna.TEBAL}  {teks}{Warna.RESET}")
    print(f"{Warna.EMAS}{Warna.TEBAL}{garis()}{Warna.RESET}")


def format_rp(nilai_ribu: float) -> str:
    """Memformat nilai dalam ribuan Rupiah menjadi tampilan Rp Indonesia (titik, minus rapi)."""
    nominal = round(float(nilai_ribu) * 1000.0)
    tanda = "-" if nominal < 0 else ""
    return f"{tanda}Rp{abs(nominal):,}".replace(",", ".")


def input_float(pesan: str, default: float) -> float:
    """Membaca input float dari pengguna dengan nilai default jika kosong."""
    teks = input(f"{Warna.CYAN}{pesan} [default={default}]: {Warna.RESET}").strip()
    if not teks:
        return default
    try:
        return float(teks)
    except ValueError:
        print(f"  {Warna.MERAH}[!] Input tidak valid, menggunakan nilai default ({default}).{Warna.RESET}")
        return default


def input_int(pesan: str, default: int) -> int:
    """Membaca input integer dari pengguna dengan nilai default jika kosong."""
    teks = input(f"{Warna.CYAN}{pesan} [default={default}]: {Warna.RESET}").strip()
    if not teks:
        return default
    try:
        return int(teks)
    except ValueError:
        print(f"  {Warna.MERAH}[!] Input tidak valid, menggunakan nilai default ({default}).{Warna.RESET}")
        return default


# ==============================================================================
# 1. PREDIKSI PENJUALAN (REGRESI LINEAR & POLINOMIAL KUADRATIK)
# ==============================================================================

def modul_regresi_penjualan(harga_uji: list = None, interaktif: bool = False) -> dict:
    """Memodelkan kurva permintaan Q(p) dan memprediksi penjualan harian."""
    judul_seksi("1. PREDIKSI PENJUALAN HARIAN (REGRESI LINEAR & KUADRATIK)")

    res_lin = regresi_polinomial(HARGA_HIST, PENJUALAN_HIST, derajat=1)
    res_kuad = regresi_polinomial(HARGA_HIST, PENJUALAN_HIST, derajat=2)

    metrik_lin = hitung_metrik_regresi(PENJUALAN_HIST, res_lin["y_pred"])
    metrik_kuad = hitung_metrik_regresi(PENJUALAN_HIST, res_kuad["y_pred"])

    a1, a0 = res_lin["koefisien"]
    b2, b1, b0 = res_kuad["koefisien"]

    print(f"{Warna.TEBAL}Data Historis Kedai Kopi (Kopi Susu Gula Aren):{Warna.RESET}")
    print(f"  {'Harga (Rp)':>14} | {'Aktual (gelas)':>15} | {'Reg. Linear':>13} | {'Reg. Kuadratik':>15}")
    print("  " + "-" * 65)
    for p, q, ql, qk in zip(HARGA_HIST, PENJUALAN_HIST, res_lin["y_pred"], res_kuad["y_pred"]):
        print(f"  {format_rp(p):>14} | {q:>15.1f} | {ql:>13.2f} | {qk:>15.2f}")

    print(f"\n{Warna.TEBAL}Persamaan Model Permintaan Q(p) (p dalam ribu Rupiah):{Warna.RESET}")
    print(f"  • {Warna.BIRU}Regresi Linear{Warna.RESET}    : Q(p) = {a1:.4f}p + {a0:.4f}")
    print(f"    -> R² = {metrik_lin['r2']:.6f} | RMSE = {metrik_lin['rmse']:.4f} gelas | MAE = {metrik_lin['mae']:.4f}")
    print(f"  • {Warna.HIJAU}Regresi Kuadratik{Warna.RESET} : Q(p) = {b2:.4f}p² + ({b1:.4f})p + {b0:.4f}")
    print(f"    -> R² = {metrik_kuad['r2']:.6f} | RMSE = {metrik_kuad['rmse']:.4f} gelas | MAE = {metrik_kuad['mae']:.4f}")
    print(f"  {Warna.HIJAU}Kesimpulan Model: Regresi Kuadratik lebih akurat menangkap elastisitas harga kopi.{Warna.RESET}")

    if interaktif:
        p_in = input_float("\nMasukkan harga uji prediksi (ribu Rp, misal 21.5)", 21.5)
        harga_uji = [p_in]
    elif harga_uji is None:
        harga_uji = [19.0, 21.5, 25.0]

    print(f"\n{Warna.TEBAL}Hasil Prediksi Penjualan pada Harga Target:{Warna.RESET}")
    for p_target in harga_uji:
        q_lin_pred = float(res_lin["model"](p_target))
        q_kuad_pred = float(res_kuad["model"](p_target))
        print(
            f"  • Harga {Warna.EMAS}{format_rp(p_target):>9}{Warna.RESET} -> "
            f"Linear: {q_lin_pred:6.2f} gelas/hari | "
            f"Kuadratik: {Warna.HIJAU}{q_kuad_pred:6.2f} gelas/hari{Warna.RESET}"
        )

    x_grid = np.linspace(HARGA_HIST[0], HARGA_HIST[-1], 250)
    path_grafik = os.path.join(FOLDER_GRAFIK, "1_grafik_regresi_penjualan.png")
    titik_pred = (harga_uji[0], float(res_kuad["model"](harga_uji[0]))) if interaktif else None
    plot_perbandingan_regresi(
        HARGA_HIST,
        PENJUALAN_HIST,
        x_grid,
        res_lin["model"](x_grid),
        res_lin["r2"],
        res_kuad["model"](x_grid),
        res_kuad["r2"],
        "Perbandingan Regresi Linear vs Kuadratik: Permintaan Kopi Susu",
        path_grafik,
        titik_prediksi=titik_pred,
    )
    print(f"\n  {Warna.ABU}[Grafik disimpan] {path_grafik}{Warna.RESET}")
    return res_kuad


# ==============================================================================
# 2. ESTIMASI PERMINTAAN DI TITIK ANTARA (INTERPOLASI LAGRANGE)
# ==============================================================================

def modul_interpolasi_harga(res_kuad: dict = None, interaktif: bool = False) -> None:
    """Menaksir permintaan pada titik harga tak terukur menggunakan Interpolasi Lagrange."""
    judul_seksi("2. ESTIMASI PERMINTAAN PADA TITIK HARGA ANTARA (INTERPOLASI LAGRANGE)")

    if res_kuad is None:
        res_kuad = regresi_polinomial(HARGA_HIST, PENJUALAN_HIST, derajat=2)

    idx_simpul = [0, 2, 4, 6, 7]
    p_simpul = HARGA_HIST[idx_simpul]
    q_simpul = PENJUALAN_HIST[idx_simpul]

    if interaktif:
        p_eval = [input_float("Masukkan titik harga yang ingin diinterpolasi (ribu Rp, 14-28)", 19.5)]
    else:
        p_eval = [16.0, 19.5, 23.5, 25.0]

    print(f"Simpul Interpolasi (5 titik): p = {p_simpul.tolist()} (ribu Rp)")
    print(f"\n  {'Harga Uji':>12} | {'Lagrange (gelas)':>17} | {'Reg. Kuadratik':>15} | {'Selisih':>10}")
    print("  " + "-" * 62)

    q_est_list = []
    for p_val in p_eval:
        q_lag = interpolasi_lagrange(p_simpul, q_simpul, p_val)
        q_reg = float(res_kuad["model"](p_val))
        q_est_list.append(q_lag)
        print(f"  {format_rp(p_val):>12} | {q_lag:>17.2f} | {q_reg:>15.2f} | {abs(q_lag - q_reg):>10.2f}")

    p_validasi = np.array([16.0, 20.0, 24.0])
    q_aktual_val = np.array([155.0, 124.0, 87.0])
    q_lag_val = interpolasi_lagrange(p_simpul, q_simpul, p_validasi)
    print(f"\n{Warna.TEBAL}Verifikasi Interpolasi pada Titik Data Uji (Out-of-Node):{Warna.RESET}")
    for pv, qa, ql in zip(p_validasi, q_aktual_val, q_lag_val):
        g = hitung_galat(qa, ql)
        print(
            f"  • p = {format_rp(pv)} | Aktual = {qa:.1f} | Lagrange = {ql:.2f} | "
            f"Galat Mutlak = {g['galat_mutlak']:.2f} gelas ({g['galat_persen']:.2f}%)"
        )

    x_grid = np.linspace(p_simpul[0], p_simpul[-1], 250)
    y_interp = interpolasi_lagrange(p_simpul, q_simpul, x_grid)
    path_grafik = os.path.join(FOLDER_GRAFIK, "2_grafik_interpolasi_lagrange.png")
    plot_kurva_data(
        p_simpul,
        q_simpul,
        x_grid,
        y_interp,
        "Polinomial Interpolasi Lagrange (Derajat 4)",
        "Interpolasi Lagrange Permintaan Kopi Susu Gula Aren",
        path_grafik,
        xlabel="Harga Jual per Gelas (Ribu Rupiah)",
        ylabel="Jumlah Penjualan Harian (Gelas)",
        titik_estimasi=(p_eval, q_est_list),
        label_estimasi="Titik Estimasi Harga Uji",
    )
    print(f"\n  {Warna.ABU}[Grafik disimpan] {path_grafik}{Warna.RESET}")


# ==============================================================================
# 3. OPTIMASI HARGA JUAL MAKSIMUM LABA (BISECTION & NEWTON-RAPHSON)
# ==============================================================================

def modul_optimasi_harga(
    res_kuad: dict = None,
    hpp: float = HPP_DEFAULT,
    biaya_tetap: float = BIAYA_TETAP_DEFAULT,
    tol: float = 1e-6,
    interaktif: bool = False,
) -> dict:
    """Mencari harga jual optimal p* yang memaksimalkan laba harian melalui pi'(p) = 0."""
    judul_seksi("3. OPTIMASI HARGA JUAL MAKSIMUM LABA (BISECTION & NEWTON-RAPHSON)")

    if res_kuad is None:
        res_kuad = regresi_polinomial(HARGA_HIST, PENJUALAN_HIST, derajat=2)

    if interaktif:
        hpp = input_float("Masukkan HPP / biaya variabel per gelas (ribu Rp)", HPP_DEFAULT)
        biaya_tetap = input_float("Masukkan biaya tetap operasional harian (ribu Rp)", BIAYA_TETAP_DEFAULT)
        tol = input_float("Masukkan toleransi galat (misal 1e-6)", 1e-6)

    b2, b1, b0 = res_kuad["koefisien"]
    q_func = res_kuad["model"]

    f_laba = lambda p: (p - hpp) * (b2 * (p ** 2) + b1 * p + b0) - biaya_tetap
    A_q = 3.0 * b2
    B_q = 2.0 * (b1 - b2 * hpp)
    C_q = b0 - b1 * hpp
    f_marginal = lambda p: A_q * (p ** 2) + B_q * p + C_q
    df_marginal = lambda p: 2.0 * A_q * p + B_q

    diskriminan = B_q ** 2 - 4.0 * A_q * C_q
    if diskriminan < 0:
        raise ValueError("Tidak terdapat titik optimum real untuk parameter biaya tersebut.")
    akar1 = (-B_q + np.sqrt(diskriminan)) / (2.0 * A_q)
    akar2 = (-B_q - np.sqrt(diskriminan)) / (2.0 * A_q)
    p_eksak = akar1 if df_marginal(akar1) < 0 else akar2

    a_int, b_int = 12.0, 30.0
    x0 = 18.0
    res_bis = bisection(f_marginal, a_int, b_int, tol=tol)
    res_nr = newton_raphson(f_marginal, df_marginal, x0=x0, tol=tol)

    galat_bis = hitung_galat(p_eksak, res_bis["akar"])
    galat_nr = hitung_galat(p_eksak, res_nr["akar"])

    p_opt = res_nr["akar"]
    q_opt = float(q_func(p_opt))
    laba_opt = float(f_laba(p_opt))
    omzet_opt = p_opt * q_opt

    print(f"Parameter Biaya : HPP (c) = {format_rp(hpp)}/gelas | Biaya Tetap (F) = {format_rp(biaya_tetap)}/hari")
    print(f"Fungsi Target   : π'(p) = {A_q:.4f}p² + ({B_q:.4f})p + {C_q:.4f} = 0")
    print(f"Solusi Eksak    : p* = {p_eksak:.8f} ribu Rp ({Warna.EMAS}{format_rp(p_eksak)}{Warna.RESET})")

    print(f"\n{Warna.TEBAL}Perbandingan Kinerja Metode Pencarian Akar (tol = {tol:.0e}):{Warna.RESET}")
    print(f"  {'Metode':<16} | {'Akar p* (ribu Rp)':>17} | {'Iterasi':>8} | {'Galat Mutlak':>14} | {'Galat Relatif (%)':>17}")
    print("  " + "-" * 83)
    print(
        f"  {'Bisection':<16} | {res_bis['akar']:>17.8f} | {res_bis['iterasi']:>8d} | "
        f"{galat_bis['galat_mutlak']:>14.3e} | {galat_bis['galat_persen']:>16.6f}%"
    )
    print(
        f"  {Warna.HIJAU}{'Newton-Raphson':<16}{Warna.RESET} | {res_nr['akar']:>17.8f} | {res_nr['iterasi']:>8d} | "
        f"{galat_nr['galat_mutlak']:>14.3e} | {galat_nr['galat_persen']:>16.6f}%"
    )

    print(f"\n{Warna.HIJAU}{Warna.TEBAL}Rekomendasi Bisnis Kedai Kopi:{Warna.RESET}")
    print(f"  • Harga Jual Optimal    : {Warna.EMAS}{format_rp(p_opt)} / gelas{Warna.RESET} (dibulatkan praktis: {format_rp(round(p_opt))})")
    print(f"  • Estimasi Penjualan    : {q_opt:.1f} gelas / hari")
    print(f"  • Estimasi Omzet Harian : {format_rp(omzet_opt)} / hari")
    print(f"  • Laba Bersih Maksimum  : {Warna.HIJAU}{format_rp(laba_opt)} / hari{Warna.RESET} (≈ {format_rp(laba_opt * 30)} / bulan)")

    print(f"\n{Warna.TEBAL}Jejak Iterasi Newton-Raphson:{Warna.RESET}")
    print(f"  {'Iter':>4} | {'x_k':>12} | {'f(x_k)':>12} | {'f\'(x_k)':>12} | {'x_(k+1)':>12} | {'Galat Est.':>12}")
    print("  " + "-" * 74)
    for row in res_nr["riwayat"]:
        print(
            f"  {int(row[0]):>4d} | {row[1]:>12.6f} | {row[2]:>12.6f} | "
            f"{row[3]:>12.6f} | {row[4]:>12.6f} | {row[5]:>12.3e}"
        )

    path_akar = os.path.join(FOLDER_GRAFIK, "3a_grafik_akar_laba_marginal.png")
    plot_akar_fungsi(
        f_marginal,
        p_opt,
        (14.0, 28.0),
        "Pencarian Akar Laba Marginal π'(p) = 0 (Optimasi Harga Jual)",
        path_akar,
        xlabel="Harga Jual per Gelas (Ribu Rupiah)",
        ylabel="Laba Marginal π'(p)",
        label_fungsi="Laba Marginal π'(p)",
    )

    path_laba = os.path.join(FOLDER_GRAFIK, "3b_grafik_optimasi_laba.png")
    plot_optimasi_laba(
        f_laba,
        p_opt,
        laba_opt,
        (12.0, 30.0),
        "Kurva Laba Harian Kedai Kopi & Titik Harga Jual Optimal",
        path_laba,
    )

    path_konv = os.path.join(FOLDER_GRAFIK, "3c_grafik_konvergensi_akar.png")
    plot_konvergensi(
        res_bis["riwayat"],
        res_nr["riwayat"],
        p_eksak,
        "Perbandingan Kecepatan Konvergensi: Bisection vs Newton-Raphson",
        path_konv,
    )

    print(f"\n  {Warna.ABU}[Grafik disimpan] {path_akar}{Warna.RESET}")
    print(f"  {Warna.ABU}[Grafik disimpan] {path_laba}{Warna.RESET}")
    print(f"  {Warna.ABU}[Grafik disimpan] {path_konv}{Warna.RESET}")

    return {"p_opt": p_opt, "q_opt": q_opt, "laba_opt": laba_opt, "bis": res_bis, "nr": res_nr}


# ==============================================================================
# 4. ALOKASI PRODUKSI 3 MENU BERDASARKAN STOK BAHAN (ELIMINASI GAUSS)
# ==============================================================================

def modul_spl_alokasi_stok(interaktif: bool = False) -> None:
    """Menyelesaikan SPL Ax = b untuk alokasi jumlah gelas 3 menu utama kedai kopi."""
    judul_seksi("4. ALOKASI PRODUKSI HARIAN 3 MENU KOPI (ELIMINASI GAUSS + PARTIAL PIVOTING)")

    A = np.array(
        [
            [0.0, 150.0, 180.0],   # Susu Segar (ml/gelas) — pivot awal 0 -> uji partial pivoting!
            [18.0, 18.0, 15.0],    # Biji Kopi (gram/gelas)
            [5.0, 30.0, 25.0],     # Sirup & Gula Aren (ml/gelas)
        ],
        dtype=float,
    )

    if interaktif:
        print("Masukkan ketersediaan stok harian bahan baku (Enter untuk nilai default):")
        stok_susu = input_float("  Stok Susu Segar (ml)", 19500.0)
        stok_kopi = input_float("  Stok Biji Kopi (gram)", 2730.0)
        stok_sirup = input_float("  Stok Sirup/Gula Aren (ml)", 3550.0)
        b = np.array([stok_susu, stok_kopi, stok_sirup], dtype=float)
    else:
        b = np.array([19500.0, 2730.0, 3550.0], dtype=float)

    print("Sistem Persamaan Linear Bahan Baku Harian (Ax = b):")
    print(f"  [Susu Segar]   0*x1 + 150*x2 + 180*x3 = {b[0]:.1f} ml")
    print(f"  [Biji Kopi]   18*x1 +  18*x2 +  15*x3 = {b[1]:.1f} gram")
    print(f"  [Sirup/Gula]   5*x1 +  30*x2 +  25*x3 = {b[2]:.1f} ml")
    print(f"  {Warna.ABU}Catatan: A[0,0] = 0 -> Partial pivoting menukar baris agar bebas pembagian nol.{Warna.RESET}")

    sol_gauss = eliminasi_gauss(A, b)
    eval_spl = hitung_residual_spl(A, sol_gauss, b)

    nama_menu = ["Americano (x1)", "Kopi Susu Gula Aren (x2)", "Caramel Latte (x3)"]
    print(f"\n{Warna.TEBAL}Hasil Alokasi Produksi Optimal (Gelas/Hari):{Warna.RESET}")
    print(f"  {'Menu Kopi':<26} | {'Eliminasi Gauss':>16} | {'np.linalg.solve':>16}")
    print("  " + "-" * 65)
    for nama, xg, xn in zip(nama_menu, sol_gauss, eval_spl["solusi_numpy"]):
        print(f"  {nama:<26} | {Warna.HIJAU}{xg:>13.4f} gls{Warna.RESET} | {xn:>13.4f} gls")

    print(f"\n{Warna.TEBAL}Verifikasi Galat & Residual SPL:{Warna.RESET}")
    print(f"  • Galat Residual ||Ax - b||_2           : {Warna.HIJAU}{eval_spl['residual_norm']:.3e}{Warna.RESET}")
    print(f"  • Selisih Maksimum vs np.linalg.solve   : {Warna.HIJAU}{eval_spl['galat_vs_numpy']:.3e}{Warna.RESET}")

    path_spl = os.path.join(FOLDER_GRAFIK, "5_grafik_alokasi_menu_spl.png")
    plot_alokasi_menu(
        ["Americano", "Kopi Susu\nGula Aren", "Caramel Latte"],
        sol_gauss,
        "Alokasi Produksi Harian 3 Menu Kopi (Eliminasi Gauss)",
        path_spl,
    )
    print(f"\n  {Warna.ABU}[Grafik disimpan] {path_spl}{Warna.RESET}")


# ==============================================================================
# 5. ESTIMASI TOTAL PENDAPATAN BULANAN (INTEGRASI TRAPEZOIDAL & SIMPSON 1/3)
# ==============================================================================

def modul_integrasi_pendapatan(interaktif: bool = False) -> None:
    """Menghitung total akumulasi omzet kedai kopi selama periode [a, b] hari."""
    judul_seksi("5. ESTIMASI TOTAL AKUMULASI PENDAPATAN (TRAPEZOIDAL & SIMPSON 1/3)")

    f_omzet = lambda t: 2400.0 + 15.0 * t + 350.0 * np.sin((2.0 * np.pi * t) / 7.0)
    antiturunan = lambda t: (
        2400.0 * t
        + 7.5 * (t ** 2)
        - (350.0 * 7.0 / (2.0 * np.pi)) * np.cos((2.0 * np.pi * t) / 7.0)
    )

    if interaktif:
        a = input_float("Hari awal integrasi a", 0.0)
        b = input_float("Hari akhir integrasi b (misal 30 hari)", 30.0)
        n_utama = input_int("Jumlah pias genap n untuk evaluasi & visualisasi", 30)
        # Validasi langsung agar input n ganjil pada mode interaktif langsung memicu ValueError
        simpson_13(f_omzet, a, b, n_utama)
    else:
        a, b, n_utama = 0.0, 30.0, 30

    eksak_int = float(antiturunan(b) - antiturunan(a))

    print("Model Laju Pendapatan Harian (dalam ribu Rp/hari):")
    print("  R(t) = 2400 + 15t + 350 sin(2πt / 7)")
    print(f"Rentang Evaluasi : t ∈ [{a:.0f}, {b:.0f}] hari")
    print(f"Nilai Eksak      : {eksak_int:,.6f} ribu Rp ({Warna.EMAS}{format_rp(eksak_int)}{Warna.RESET})")

    daftar_n = sorted(set([10, 30, 60, 120, n_utama]))
    galat_trap_list = []
    galat_simp_list = []

    print(f"\n{Warna.TEBAL}Analisis Penurunan Galat terhadap Variasi Jumlah Pias (n):{Warna.RESET}")
    print(
        f"  {'n':>5} | {'h':>7} | {'Trapezoidal':>14} | {'Galat Trap.':>12} | "
        f"{'Simpson 1/3':>14} | {'Galat Simp.':>12}"
    )
    print("  " + "-" * 78)

    res_trap_plot = None
    for n in daftar_n:
        res_trap = trapezoidal(f_omzet, a, b, n)
        res_simp = simpson_13(f_omzet, a, b, n)
        g_trap = hitung_galat(eksak_int, res_trap["hasil"])
        g_simp = hitung_galat(eksak_int, res_simp["hasil"])

        galat_trap_list.append(g_trap["galat_mutlak"])
        galat_simp_list.append(g_simp["galat_mutlak"])

        if n == n_utama:
            res_trap_plot = res_trap

        print(
            f"  {n:>5d} | {res_trap['h']:>7.3f} | {res_trap['hasil']:>14.4f} | "
            f"{g_trap['galat_mutlak']:>12.3e} | {res_simp['hasil']:>14.4f} | "
            f"{Warna.HIJAU}{g_simp['galat_mutlak']:>12.3e}{Warna.RESET}"
        )

    res_terbaik = simpson_13(f_omzet, a, b, daftar_n[-1])
    galat_terbaik = hitung_galat(eksak_int, res_terbaik["hasil"])
    print(
        f"\n{Warna.HIJAU}Ringkasan Pendapatan {b - a:.0f} Hari (n={daftar_n[-1]}): "
        f"Simpson 1/3 = {format_rp(res_terbaik['hasil'])} "
        f"(galat relatif {galat_terbaik['galat_persen']:.8f}%){Warna.RESET}"
    )

    path_area = os.path.join(FOLDER_GRAFIK, "4a_grafik_integrasi_pendapatan.png")
    plot_area_integral(
        f_omzet,
        a,
        b,
        res_trap_plot["x"],
        res_trap_plot["y"],
        f"Integrasi Numerik Total Pendapatan Kedai Kopi ({int(b - a)} Hari, n={res_trap_plot['n']})",
        path_area,
        xlabel="Hari ke-t",
        ylabel="Laju Pendapatan Harian R(t) (Ribu Rupiah)",
        label_fungsi="Laju Pendapatan R(t)",
    )

    path_galat = os.path.join(FOLDER_GRAFIK, "4b_grafik_galat_integrasi.png")
    plot_galat_integral(
        daftar_n,
        galat_trap_list,
        galat_simp_list,
        "Perbandingan Penurunan Galat Integrasi: Trapezoidal vs Simpson 1/3",
        path_galat,
    )

    print(f"\n  {Warna.ABU}[Grafik disimpan] {path_area}{Warna.RESET}")
    print(f"  {Warna.ABU}[Grafik disimpan] {path_galat}{Warna.RESET}")


# ==============================================================================
# 6. PENGUJIAN KASUS BATAS (EDGE CASES) & VERIFIKASI QA (ANGGOTA 3)
# ==============================================================================

def jalankan_daftar_uji_qa() -> list:
    """Menjalankan 6 kasus uji (edge cases + eksak) dan mengembalikan daftar hasil terstruktur."""
    kasus_uji = [
        (
            "TC-01",
            "Bisection interval tanpa perubahan tanda (f(a)*f(b) > 0)",
            lambda: bisection(lambda x: x ** 2 + 1.0, 1.0, 5.0),
            ValueError,
        ),
        (
            "TC-02",
            "Newton-Raphson dengan turunan bernilai nol (f'(x0) = 0)",
            lambda: newton_raphson(lambda x: x ** 2 - 4.0, lambda x: 2.0 * x, x0=0.0),
            ZeroDivisionError,
        ),
        (
            "TC-03",
            "Eliminasi Gauss pada matriks singular (det(A) = 0)",
            lambda: eliminasi_gauss(
                [[2.0, 4.0, 6.0], [1.0, 2.0, 3.0], [0.0, 1.0, 1.0]],
                [10.0, 5.0, 2.0],
            ),
            np.linalg.LinAlgError,
        ),
        (
            "TC-04",
            "Integrasi Simpson 1/3 dengan jumlah pias n ganjil (n = 15)",
            lambda: simpson_13(lambda x: x ** 2, 0.0, 2.0, n=15),
            ValueError,
        ),
        (
            "TC-05",
            "Interpolasi Lagrange dengan titik simpul x duplikat",
            lambda: interpolasi_lagrange([18.0, 18.0, 22.0], [140.0, 142.0, 108.0], 20.0),
            ValueError,
        ),
        (
            "TC-06",
            "Verifikasi fungsi eksak f(x) = x^2 - 4 (akar eksak = 2.0)",
            lambda: bisection(lambda x: x ** 2 - 4.0, 0.0, 5.0, tol=1e-10),
            None,
        ),
    ]

    hasil_semua = []
    for kode, deskripsi, aksi, ekspektasi_error in kasus_uji:
        try:
            res = aksi()
            if ekspektasi_error is None:
                galat = hitung_galat(2.0, res["akar"])["galat_mutlak"]
                lulus = galat < 1e-9
                detail = f"Akar = {res['akar']:.10f} | Galat = {galat:.2e}"
            else:
                lulus = False
                detail = f"Seharusnya memunculkan {ekspektasi_error.__name__}, namun lolos."
        except Exception as err:
            if ekspektasi_error is not None and isinstance(err, ekspektasi_error):
                lulus = True
                detail = f"Tertangani ({type(err).__name__}): {err}"
            else:
                lulus = False
                detail = f"Error tidak terduga ({type(err).__name__}): {err}"
        hasil_semua.append(
            {"kode": kode, "deskripsi": deskripsi, "lulus": lulus, "detail": detail}
        )
    return hasil_semua


def modul_uji_edge_cases() -> None:
    """Menampilkan hasil pengujian kasus batas (edge cases) di terminal CLI."""
    judul_seksi("6. PENGUJIAN KASUS BATAS (EDGE CASES) & VERIFIKASI KEANDALAN MODUL")
    hasil_semua = jalankan_daftar_uji_qa()
    lulus_total = 0

    for item in hasil_semua:
        if item["lulus"]:
            lulus_total += 1
            badge = f"{Warna.HIJAU}{Warna.TEBAL}[LULUS]{Warna.RESET}"
        else:
            badge = f"{Warna.MERAH}{Warna.TEBAL}[GAGAL]{Warna.RESET}"
        print(f"  {badge} {item['kode']}: {item['deskripsi']}")
        print(f"          -> {Warna.ABU}{item['detail']}{Warna.RESET}")

    warna_ringkas = Warna.HIJAU if lulus_total == len(hasil_semua) else Warna.MERAH
    print(f"\n{warna_ringkas}{Warna.TEBAL}Ringkasan Pengujian QA: {lulus_total}/{len(hasil_semua)} kasus uji LULUS.{Warna.RESET}")


# ==============================================================================
# MODE LENGKAP & MENU UTAMA INTERAKTIF CLI
# ==============================================================================

def jalankan_semua_analisis() -> None:
    """Menjalankan seluruh rangkaian studi kasus kedai kopi dan pengujian QA sekaligus."""
    print(f"\n{Warna.MAGENTA}{Warna.TEBAL}{garis('#')}{Warna.RESET}")
    print(f"{Warna.EMAS}{Warna.TEBAL}  ☕ SISTEM KOMPUTASI NUMERIK — OPTIMASI HARGA & PREDIKSI PENJUALAN KEDAI KOPI{Warna.RESET}")
    print(f"{Warna.MAGENTA}{Warna.TEBAL}{garis('#')}{Warna.RESET}")
    res_kuad = modul_regresi_penjualan(interaktif=False)
    modul_interpolasi_harga(res_kuad=res_kuad, interaktif=False)
    modul_optimasi_harga(res_kuad=res_kuad, interaktif=False)
    modul_spl_alokasi_stok(interaktif=False)
    modul_integrasi_pendapatan(interaktif=False)
    modul_uji_edge_cases()
    print(f"\n{Warna.HIJAU}{Warna.TEBAL}{garis('#')}{Warna.RESET}")
    print(f"{Warna.HIJAU}{Warna.TEBAL}  SELESAI! Seluruh grafik resolusi tinggi tersimpan di:{Warna.RESET}")
    print(f"  {Warna.CYAN}{FOLDER_GRAFIK}{Warna.RESET}")
    print(f"{Warna.HIJAU}{Warna.TEBAL}{garis('#')}{Warna.RESET}")


def menu_interaktif() -> None:
    """Antarmuka menu CLI interaktif berwarna untuk memilih metode numerik dan studi kasus."""
    res_kuad = regresi_polinomial(HARGA_HIST, PENJUALAN_HIST, derajat=2)

    while True:
        print(f"\n{Warna.EMAS}{Warna.TEBAL}{garis()}{Warna.RESET}")
        print(f"{Warna.CYAN}{Warna.TEBAL}  ☕ APLIKASI METODE NUMERIK — USAHA KEDAI KOPI NUSANTARA{Warna.RESET}")
        print(f"{Warna.ABU}  Optimasi Harga Jual & Prediksi Penjualan (Python, NumPy, Matplotlib){Warna.RESET}")
        print(f"{Warna.EMAS}{Warna.TEBAL}{garis()}{Warna.RESET}")
        print(f"  {Warna.HIJAU}[1]{Warna.RESET} Jalankan SEMUA Analisis Studi Kasus + Uji QA (Otomatis)")
        print(f"  {Warna.CYAN}[2]{Warna.RESET} Prediksi Penjualan Harian          (Regresi Linear & Kuadratik)")
        print(f"  {Warna.CYAN}[3]{Warna.RESET} Estimasi Permintaan Titik Harga    (Interpolasi Lagrange)")
        print(f"  {Warna.CYAN}[4]{Warna.RESET} Optimasi Harga Jual Maksimum Laba  (Bisection & Newton-Raphson)")
        print(f"  {Warna.CYAN}[5]{Warna.RESET} Alokasi Produksi 3 Menu Kopi       (Eliminasi Gauss + Pivoting)")
        print(f"  {Warna.CYAN}[6]{Warna.RESET} Total Akumulasi Pendapatan Bulanan (Trapezoidal & Simpson 1/3)")
        print(f"  {Warna.MAGENTA}[7]{Warna.RESET} Pengujian Kasus Batas (Edge Cases) & Verifikasi Galat QA")
        print(f"  {Warna.MERAH}[0]{Warna.RESET} Keluar")
        print(f"{Warna.ABU}{garis('-')}{Warna.RESET}")

        pilihan = input(f"{Warna.EMAS}Pilih menu [0-7]: {Warna.RESET}").strip()

        try:
            if pilihan == "1":
                jalankan_semua_analisis()
            elif pilihan == "2":
                res_kuad = modul_regresi_penjualan(interaktif=True)
            elif pilihan == "3":
                modul_interpolasi_harga(res_kuad=res_kuad, interaktif=True)
            elif pilihan == "4":
                modul_optimasi_harga(res_kuad=res_kuad, interaktif=True)
            elif pilihan == "5":
                modul_spl_alokasi_stok(interaktif=True)
            elif pilihan == "6":
                modul_integrasi_pendapatan(interaktif=True)
            elif pilihan == "7":
                modul_uji_edge_cases()
            elif pilihan == "0":
                print(f"\n{Warna.HIJAU}Terima kasih telah menggunakan Aplikasi Metode Numerik Kedai Kopi!{Warna.RESET}")
                break
            else:
                print(f"\n  {Warna.MERAH}[!] Pilihan tidak valid. Silakan masukkan angka 0 sampai 7.{Warna.RESET}")
        except Exception as err:
            print(f"\n  {Warna.MERAH}{Warna.TEBAL}[ERROR TERTANGANI] ({type(err).__name__}): {err}{Warna.RESET}")


if __name__ == "__main__":
    if "--auto" in sys.argv:
        jalankan_semua_analisis()
    else:
        menu_interaktif()
