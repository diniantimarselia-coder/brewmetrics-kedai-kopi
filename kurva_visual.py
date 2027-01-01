"""
kurva_visual.py — Modul Interpolasi, Regresi, & Visualisasi Matplotlib (Anggota 2)

Menyediakan:
- Interpolasi Polinomial Lagrange
- Regresi Polinomial / Linear (NumPy) beserta evaluasi R^2 dan RMSE
- Fungsi visualisasi standar bergaya modern, cerah, smooth, dan eksklusif
  (mendukung pengembalian objek Figure untuk Streamlit dan penyimpanan PNG 300 dpi).
"""

import os
import matplotlib

matplotlib.use("Agg")  # Backend non-interaktif agar simpan grafik otomatis berjalan stabil
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


def _pastikan_folder(nama_file: str) -> None:
    """Membuat direktori tujuan gambar secara otomatis jika belum ada."""
    folder = os.path.dirname(nama_file)
    if folder:
        os.makedirs(folder, exist_ok=True)


def _format_rp_ribu(nilai_ribu: float) -> str:
    """Memformat nilai ribuan Rupiah menjadi format Indonesia (pemisah titik, minus rapi)."""
    nominal = round(float(nilai_ribu) * 1000.0)
    tanda = "-" if nominal < 0 else ""
    return f"{tanda}Rp{abs(nominal):,}".replace(",", ".")


def _gaya_eksklusif(fig, ax, judul: str, xlabel: str = "", ylabel: str = "") -> None:
    """Menerapkan gaya visual cerah, bersih, smooth, dan eksklusif pada axes Matplotlib."""
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFEFC")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#E2D9CE")
    ax.spines["bottom"].set_color("#E2D9CE")
    ax.tick_params(colors="#5C4F46", labelsize=9.5)
    ax.set_title(judul, fontsize=12, fontweight="bold", color="#2D2420", pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10, fontweight="bold", color="#4A3F38", labelpad=7)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold", color="#4A3F38", labelpad=7)
    ax.grid(True, color="#EFE8DF", linestyle="-", linewidth=0.9, alpha=0.9)


def _finalisasi_plot(fig, nama_file: str = None, tutup: bool = True):
    """Menyimpan figure jika nama_file diberikan, lalu menutup atau mengembalikannya."""
    fig.tight_layout()
    if nama_file:
        _pastikan_folder(nama_file)
        fig.savefig(nama_file, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    if tutup:
        plt.close(fig)
        return None
    return fig


def interpolasi_lagrange(x_data, y_data, x_eval):
    """Menghitung nilai interpolasi polinomial Lagrange pada titik x_eval (skalar atau array)."""
    x_data = np.asarray(x_data, dtype=float)
    y_data = np.asarray(y_data, dtype=float)

    if x_data.ndim != 1 or y_data.ndim != 1 or len(x_data) != len(y_data):
        raise ValueError("x_data dan y_data harus berupa vektor 1D dengan panjang sama.")
    if len(x_data) < 2:
        raise ValueError("Interpolasi Lagrange memerlukan minimal 2 titik data.")
    if len(np.unique(x_data)) != len(x_data):
        raise ValueError("Nilai x_data mengandung titik duplikat (pembagian nol pada basis Lagrange).")

    is_scalar = np.isscalar(x_eval)
    x_eval_arr = np.atleast_1d(np.asarray(x_eval, dtype=float))

    hasil = np.zeros_like(x_eval_arr, dtype=float)
    n = len(x_data)
    for i in range(n):
        basis = np.ones_like(x_eval_arr, dtype=float)
        for j in range(n):
            if i != j:
                basis *= (x_eval_arr - x_data[j]) / (x_data[i] - x_data[j])
        hasil += y_data[i] * basis

    return float(hasil[0]) if is_scalar else hasil


def regresi_polinomial(x_data, y_data, derajat: int = 1) -> dict:
    """Melakukan regresi polinomial berderajat tertentu menggunakan NumPy."""
    x_data = np.asarray(x_data, dtype=float)
    y_data = np.asarray(y_data, dtype=float)

    if x_data.ndim != 1 or y_data.ndim != 1 or len(x_data) != len(y_data):
        raise ValueError("x_data dan y_data harus berupa vektor 1D dengan panjang sama.")
    if not isinstance(derajat, (int, np.integer)) or derajat < 1:
        raise ValueError("Derajat polinomial harus bilangan bulat >= 1.")
    if derajat >= len(x_data):
        raise ValueError(
            f"Derajat polinomial ({derajat}) harus lebih kecil dari jumlah data ({len(x_data)})."
        )

    koef = np.polyfit(x_data, y_data, int(derajat))
    model = np.poly1d(koef)
    y_pred = model(x_data)

    residual = y_data - y_pred
    ss_res = float(np.sum(residual ** 2))
    ss_tot = float(np.sum((y_data - np.mean(y_data)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot != 0.0 else 1.0
    rmse = float(np.sqrt(np.mean(residual ** 2)))

    return {
        "koefisien": koef,
        "model": model,
        "r2": float(r2),
        "rmse": rmse,
        "y_pred": y_pred,
        "derajat": int(derajat),
    }


def plot_akar_fungsi(
    f,
    akar: float,
    rentang: tuple,
    judul: str,
    nama_file: str = None,
    xlabel: str = "x",
    ylabel: str = "f(x)",
    label_fungsi: str = "f(x)",
    return_fig: bool = False,
):
    """Memplot kurva fungsi f(x) dan menandai titik akar numerik."""
    x_grid = np.linspace(rentang[0], rentang[1], 400)
    y_grid = np.array([f(val) for val in x_grid], dtype=float)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(x_grid, y_grid, color="#C87D32", linewidth=2.6, label=label_fungsi)
    ax.axhline(0, color="#94A3B8", linewidth=1.1, linestyle="--")
    ax.axvline(akar, color="#E11D48", linewidth=1.1, linestyle=":")
    ax.scatter(
        [akar],
        [f(akar)],
        color="#E11D48",
        edgecolor="#FFFFFF",
        linewidth=1.5,
        s=105,
        zorder=5,
        label=f"Akar p* ≈ {akar:.4f} ({_format_rp_ribu(akar)})",
    )
    _gaya_eksklusif(fig, ax, judul, xlabel, ylabel)
    ax.legend(frameon=True, facecolor="#FFFDF9", edgecolor="#EBDCCB", fontsize=9)
    return _finalisasi_plot(fig, nama_file, tutup=not return_fig)


def plot_optimasi_laba(
    f_laba,
    p_opt: float,
    laba_opt: float,
    rentang: tuple,
    judul: str,
    nama_file: str = None,
    return_fig: bool = False,
    p_target: float = None,
):
    """Memplot kurva laba harian kedai kopi pi(p), titik optimal p*, dan opsional titik harga target."""
    lo, hi = float(rentang[0]), float(rentang[1])
    if p_target is not None:
        lo = max(1.0, min(lo, float(p_target) - 1.5))
        hi = max(hi, float(p_target) + 1.5)

    p_grid = np.linspace(lo, hi, 400)
    laba_grid = np.array([f_laba(p) for p in p_grid], dtype=float)

    rp_opt = _format_rp_ribu(p_opt)
    rp_laba = _format_rp_ribu(laba_opt)

    fig, ax = plt.subplots(figsize=(8, 4.7))
    ax.plot(p_grid, laba_grid, color="#10B981", linewidth=2.8, label="Laba Harian π(p)")
    ax.fill_between(
        p_grid,
        laba_grid,
        0,
        where=(laba_grid >= 0),
        color="#34D399",
        alpha=0.14,
        label="Zona Untung (π > 0)",
    )
    if np.any(laba_grid < 0):
        ax.fill_between(
            p_grid,
            laba_grid,
            0,
            where=(laba_grid < 0),
            color="#FB7185",
            alpha=0.15,
            label="Zona Rugi (π < 0)",
        )
    ax.axhline(0, color="#94A3B8", linewidth=1.0, linestyle="--", label="Titik Impas (BEP, π = 0)")
    ax.axvline(p_opt, color="#D97706", linewidth=1.2, linestyle=":")
    ax.scatter(
        [p_opt],
        [laba_opt],
        color="#D97706",
        edgecolor="#FFFFFF",
        linewidth=1.8,
        s=115,
        zorder=6,
        label=f"Optimal: {rp_opt} ({rp_laba}/hari)",
    )

    y_span = max(float(np.max(laba_grid) - np.min(laba_grid)), 100.0)
    x_span = max(hi - lo, 6.0)
    if p_target is not None and p_target >= p_opt:
        offset_x = -0.30 * x_span
    elif p_target is not None and p_target < p_opt:
        offset_x = 0.08 * x_span
    else:
        offset_x = 0.08 * x_span if p_opt < (lo + hi) * 0.65 else -0.30 * x_span
    ax.annotate(
        f"p* = {rp_opt}\nLaba = {rp_laba}",
        xy=(p_opt, laba_opt),
        xytext=(p_opt + offset_x, laba_opt - 0.22 * y_span),
        arrowprops={"arrowstyle": "->", "color": "#D97706", "lw": 1.6},
        fontsize=9.0,
        fontweight="bold",
        color="#451A03",
        bbox={"boxstyle": "round,pad=0.38", "fc": "#FFFBEB", "ec": "#F59E0B", "lw": 1.2},
    )

    if p_target is not None:
        laba_t = float(f_laba(p_target))
        selisih = laba_opt - laba_t
        rp_t = _format_rp_ribu(p_target)
        rp_lt = _format_rp_ribu(laba_t)
        rp_sel = _format_rp_ribu(abs(selisih))
        warna_t = "#E11D48" if laba_t < 0 else "#4F46E5"
        ax.axvline(p_target, color=warna_t, linewidth=1.0, linestyle="--", alpha=0.65)
        ax.scatter(
            [p_target],
            [laba_t],
            color=warna_t,
            edgecolor="#FFFFFF",
            linewidth=1.8,
            marker="D",
            s=95,
            zorder=7,
            label=f"Simulasi: {rp_t} ({rp_lt} | -{rp_sel} vs optimal)",
        )

    _gaya_eksklusif(
        fig,
        ax,
        judul,
        "Harga Jual per Gelas (Ribu Rupiah)",
        "Laba Harian (Ribu Rupiah)",
    )
    ax.legend(loc="lower center", frameon=True, facecolor="#FFFFFF", edgecolor="#EBDCCB", fontsize=8.3)
    return _finalisasi_plot(fig, nama_file, tutup=not return_fig)


def plot_konvergensi(
    riwayat_bis: np.ndarray,
    riwayat_nr: np.ndarray,
    nilai_eksak: float,
    judul: str,
    nama_file: str = None,
    return_fig: bool = False,
):
    """Membandingkan kecepatan penurunan galat mutlak Bisection vs Newton-Raphson (skala log)."""
    iter_bis = riwayat_bis[:, 0]
    err_bis = np.maximum(np.abs(riwayat_bis[:, 3] - nilai_eksak), 1e-16)

    iter_nr = riwayat_nr[:, 0]
    err_nr = np.maximum(np.abs(riwayat_nr[:, 4] - nilai_eksak), 1e-16)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.semilogy(
        iter_bis,
        err_bis,
        "o-",
        color="#3B82F6",
        linewidth=2.2,
        markersize=5,
        label=f"Bisection ({len(iter_bis)} iterasi — Linear)",
    )
    ax.semilogy(
        iter_nr,
        err_nr,
        "s-",
        color="#EC4899",
        linewidth=2.5,
        markersize=6,
        label=f"Newton-Raphson ({len(iter_nr)} iterasi — Kuadratik)",
    )
    _gaya_eksklusif(
        fig,
        ax,
        judul,
        "Iterasi ke-k",
        "Galat Mutlak |x_k - x_eksak| (Skala Log)",
    )
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, which="both", color="#EFE8DF", alpha=0.85)
    ax.legend(frameon=True, facecolor="#FFFDF9", edgecolor="#EBDCCB", fontsize=9)
    return _finalisasi_plot(fig, nama_file, tutup=not return_fig)


def plot_kurva_data(
    x_data,
    y_data,
    x_grid,
    y_grid,
    label_kurva: str,
    judul: str,
    nama_file: str = None,
    xlabel: str = "x",
    ylabel: str = "y",
    titik_estimasi: tuple = None,
    label_estimasi: str = "Titik Estimasi",
    return_fig: bool = False,
):
    """Memplot titik data eksperimen/historis bersama kurva interpolasi atau regresi."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(x_grid, y_grid, color="#8B5CF6", linewidth=2.6, label=label_kurva)
    ax.scatter(
        x_data,
        y_data,
        color="#334155",
        edgecolor="#FFFFFF",
        linewidth=1.4,
        s=75,
        zorder=5,
        label="Simpul Data Historis",
    )

    if titik_estimasi is not None:
        x_est, y_est = titik_estimasi
        ax.scatter(
            x_est,
            y_est,
            color="#F43F5E",
            edgecolor="#FFFFFF",
            linewidth=1.4,
            marker="D",
            s=95,
            zorder=6,
            label=label_estimasi,
        )

    _gaya_eksklusif(fig, ax, judul, xlabel, ylabel)
    ax.legend(frameon=True, facecolor="#FFFDF9", edgecolor="#EBDCCB", fontsize=9)
    return _finalisasi_plot(fig, nama_file, tutup=not return_fig)


def plot_perbandingan_regresi(
    x_data,
    y_data,
    x_grid,
    y_lin,
    r2_lin: float,
    y_kuad,
    r2_kuad: float,
    judul: str,
    nama_file: str = None,
    xlabel: str = "Harga Jual per Gelas (Ribu Rupiah)",
    ylabel: str = "Jumlah Penjualan Harian (Gelas)",
    titik_prediksi: tuple = None,
    return_fig: bool = False,
):
    """Memplot perbandingan Regresi Linear vs Regresi Kuadratik terhadap data historis."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(
        x_grid,
        y_lin,
        "--",
        color="#3B82F6",
        linewidth=2.2,
        label=f"Regresi Linear (R² = {r2_lin:.4f})",
    )
    ax.plot(
        x_grid,
        y_kuad,
        "-",
        color="#C87D32",
        linewidth=2.8,
        label=f"Regresi Kuadratik (R² = {r2_kuad:.4f})",
    )
    ax.scatter(
        x_data,
        y_data,
        color="#334155",
        edgecolor="#FFFFFF",
        linewidth=1.4,
        s=75,
        zorder=5,
        label="Data Historis Penjualan",
    )
    if titik_prediksi is not None:
        px, py = titik_prediksi
        ax.scatter(
            [px],
            [py],
            color="#F43F5E",
            edgecolor="#FFFFFF",
            linewidth=1.3,
            marker="*",
            s=230,
            zorder=6,
            label=f"Prediksi ({_format_rp_ribu(px)} → {py:.1f} gls)",
        )

    _gaya_eksklusif(fig, ax, judul, xlabel, ylabel)
    ax.legend(frameon=True, facecolor="#FFFDF9", edgecolor="#EBDCCB", fontsize=9)
    return _finalisasi_plot(fig, nama_file, tutup=not return_fig)


def plot_alokasi_menu(
    nama_menu: list,
    jumlah_gelas,
    judul: str,
    nama_file: str = None,
    return_fig: bool = False,
):
    """Memplot diagram batang warna pastel-eksklusif hasil alokasi produksi 3 menu kopi."""
    warna = ["#C87D32", "#E87A5D", "#14B8A6"]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    bars = ax.bar(
        nama_menu,
        jumlah_gelas,
        color=warna[: len(nama_menu)],
        width=0.48,
        edgecolor="#FFFFFF",
        linewidth=1.8,
        zorder=3,
    )
    for bar, val in zip(bars, jumlah_gelas):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(1.0, max(jumlah_gelas) * 0.025),
            f"{val:.1f} gelas",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#2D2420",
        )
    ax.set_ylim(0, max(10.0, float(np.max(jumlah_gelas)) * 1.18))
    _gaya_eksklusif(fig, ax, judul, "", "Jumlah Produksi Harian (Gelas)")
    ax.grid(axis="x", visible=False)
    return _finalisasi_plot(fig, nama_file, tutup=not return_fig)


def plot_area_integral(
    f,
    a: float,
    b: float,
    x_pias,
    y_pias,
    judul: str,
    nama_file: str = None,
    xlabel: str = "x",
    ylabel: str = "f(x)",
    label_fungsi: str = "f(x)",
    return_fig: bool = False,
):
    """Memvisualisasikan kurva fungsi dan area pias trapesium integrasi numerik."""
    x_halus = np.linspace(a, b, 400)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(x_halus, f(x_halus), color="#C87D32", linewidth=2.6, label=label_fungsi)
    ax.fill_between(
        x_pias,
        y_pias,
        color="#FCD34D",
        alpha=0.28,
        label=f"Area Pias (n = {len(x_pias) - 1})",
    )
    ax.plot(
        x_pias,
        y_pias,
        "o-",
        color="#EA580C",
        markersize=4.5,
        linewidth=1.1,
        label="Titik Pias",
    )
    _gaya_eksklusif(fig, ax, judul, xlabel, ylabel)
    ax.legend(frameon=True, facecolor="#FFFDF9", edgecolor="#EBDCCB", fontsize=9)
    return _finalisasi_plot(fig, nama_file, tutup=not return_fig)


def plot_galat_integral(
    daftar_n,
    galat_trap,
    galat_simp,
    judul: str,
    nama_file: str = None,
    return_fig: bool = False,
):
    """Memplot perbandingan penurunan galat mutlak Trapezoidal vs Simpson 1/3 terhadap variasi n."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.loglog(
        daftar_n,
        np.maximum(galat_trap, 1e-16),
        "o-",
        color="#3B82F6",
        linewidth=2.3,
        markersize=6.5,
        label="Aturan Trapezoidal O(h²)",
    )
    ax.loglog(
        daftar_n,
        np.maximum(galat_simp, 1e-16),
        "s-",
        color="#10B981",
        linewidth=2.5,
        markersize=6.5,
        label="Aturan Simpson 1/3 O(h⁴)",
    )
    _gaya_eksklusif(
        fig,
        ax,
        judul,
        "Jumlah Pias n (Skala Log)",
        "Galat Mutlak |I_eksak - I_numerik| (Skala Log)",
    )
    ax.set_xticks(daftar_n)
    ax.set_xticklabels([str(int(n)) for n in daftar_n])
    ax.grid(True, which="both", color="#EFE8DF", alpha=0.85)
    ax.legend(frameon=True, facecolor="#FFFDF9", edgecolor="#EBDCCB", fontsize=9)
    return _finalisasi_plot(fig, nama_file, tutup=not return_fig)
