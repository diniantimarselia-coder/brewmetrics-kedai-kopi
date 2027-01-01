"""
laporan_pdf.py — Modul Generator Laporan PDF Eksekutif Multi-Halaman (300 DPI)

Menghasilkan 1 file Laporan PDF siap cetak/kirim menggunakan matplotlib PdfPages
(tanpa dependensi eksternal tambahan), memuat:
- Halaman 1: Ringkasan Eksekutif, KPI, Rekomendasi Harga & Tabel Akurasi 6 Metode
- Halaman 2: Grafik Regresi Linear vs Kuadratik & Interpolasi Lagrange
- Halaman 3: Grafik Kurva Laba Optimal, Akar Laba Marginal & Konvergensi
- Halaman 4: Grafik Alokasi 3 Menu (SPL), Area Integrasi & Penurunan Galat
- Halaman 5: Verifikasi Akurasi, Pengujian Kasus Batas (Edge Cases) & Kesimpulan
"""

from datetime import datetime
import io
import textwrap
import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

from integrasi_galat import hitung_galat, simpson_13, trapezoidal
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
)
from main import format_rp


def _gambar_fig_ke_ax(fig_src, ax_dst) -> None:
    """Merender figure Matplotlib langsung dari buffer Agg (tanpa encode/decode PNG) agar super cepat."""
    fig_src.set_dpi(130)
    fig_src.canvas.draw()
    img = np.asarray(fig_src.canvas.buffer_rgba()).copy()
    plt.close(fig_src)
    ax_dst.imshow(img)
    ax_dst.axis("off")


def _header_halaman(fig, judul: str, subjudul: str, hal: int, total_hal: int = 5) -> None:
    """Menambahkan header dan footer konsisten bergaya BrewMetrics pada halaman PDF."""
    ax_bg = fig.add_axes([0, 0, 1, 1], zorder=-1)
    ax_bg.axis("off")
    ax_bg.set_xlim(0, 1)
    ax_bg.set_ylim(0, 1)

    # Pita atas warna Sunset Coral
    ax_bg.add_patch(
        FancyBboxPatch(
            (0.03, 0.905),
            0.94,
            0.068,
            boxstyle="round,pad=0.008,rounding_size=0.012",
            facecolor="#DC5F2E",
            edgecolor="none",
        )
    )
    ax_bg.text(
        0.052,
        0.948,
        judul,
        fontsize=13.5,
        fontweight="bold",
        color="#FFFFFF",
        va="center",
    )
    ax_bg.text(
        0.052,
        0.921,
        subjudul,
        fontsize=8.8,
        color="#FFEDD5",
        va="center",
    )
    ax_bg.text(
        0.952,
        0.938,
        f"Halaman {hal} / {total_hal}",
        fontsize=9,
        fontweight="bold",
        color="#FFFFFF",
        ha="right",
        va="center",
    )

    # Footer tipis
    ax_bg.plot([0.03, 0.97], [0.045, 0.045], color="#E5DDD3", linewidth=0.9)
    ax_bg.text(
        0.035,
        0.024,
        "BrewMetrics Analytics • Laporan Komputasi Numerik Optimasi Harga Jual & Prediksi Penjualan",
        fontsize=7.8,
        color="#78716C",
        va="center",
    )
    ax_bg.text(
        0.965,
        0.024,
        datetime.now().strftime("Dicetak: %d %b %Y, %H:%M"),
        fontsize=7.8,
        color="#78716C",
        ha="right",
        va="center",
    )


def buat_laporan_pdf(res: dict, cfg: dict, hasil_qa: list, nama_pembuat: str = "Owner") -> bytes:
    """Membuat dokumen Laporan PDF Eksekutif 5 halaman dan mengembalikannya sebagai bytes."""
    buf_pdf = io.BytesIO()
    nama_kedai = cfg.get("nama_kedai") or "Kedai Kopi Nusantara"
    nama_menu = cfg.get("nama_menu") or "Kopi Susu Gula Aren"

    with PdfPages(buf_pdf) as pdf:
        # ======================================================================
        # HALAMAN 1: RINGKASAN EKSEKUTIF, KPI & TABEL KINERJA 6 METODE
        # ======================================================================
        fig1 = plt.figure(figsize=(11.69, 8.27), facecolor="#FFFFFF")  # A4 Landscape
        _header_halaman(
            fig1,
            f"LAPORAN ANALISIS EKSEKUTIF — {nama_kedai.upper()}",
            f"Produk Dianalisis: {nama_menu}  |  Disusun oleh: {nama_pembuat}",
            1,
        )

        ax1 = fig1.add_axes([0.03, 0.06, 0.94, 0.82])
        ax1.axis("off")
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)

        # 4 Kartu KPI Utama
        kpi_items = [
            ("HARGA OPTIMAL (p*)", format_rp(res["p_opt"]), f"Saran katalog: {format_rp(round(res['p_opt']))}/gelas", "#FFF4DD", "#F59E0B"),
            ("LABA BERSIH MAKSIMUM", f"{format_rp(res['laba_opt'])}/hr", f"Periode {int(res['T'])} hari: {format_rp(res['laba_opt']*res['T'])}", "#E3FAF0", "#10B981"),
            (f"PREDIKSI DI {format_rp(res['p_target'])}", f"{res['q_target_kuad']:.1f} gelas/hr", f"Lagrange: {res['q_target_lag']:.1f} gls | R²={res['metrik_kuad']['r2']:.4f}", "#E8EFFF", "#3B82F6"),
            (f"PROYEKSI OMZET {int(res['T'])} HARI", format_rp(res["res_simp"]["hasil"]), f"Simpson 1/3 (n={res['n_pias']}) | Galat {res['g_simp']['galat_persen']:.5f}%", "#FFE8E5", "#F43F5E"),
        ]
        for idx, (lbl, val, sub, bg, ec) in enumerate(kpi_items):
            x0 = 0.01 + idx * 0.248
            ax1.add_patch(
                FancyBboxPatch(
                    (x0, 0.77),
                    0.232,
                    0.19,
                    boxstyle="round,pad=0.008,rounding_size=0.015",
                    facecolor=bg,
                    edgecolor=ec,
                    linewidth=1.5,
                )
            )
            ax1.text(x0 + 0.014, 0.925, lbl, fontsize=8.0, fontweight="bold", color="#57534E")
            ax1.text(x0 + 0.014, 0.855, val, fontsize=13.5, fontweight="bold", color="#1C1917")
            ax1.text(x0 + 0.014, 0.798, sub, fontsize=7.8, color="#57534E")

        # Box Ringkasan Parameter & Rekomendasi Bisnis
        ax1.add_patch(
            FancyBboxPatch(
                (0.01, 0.54),
                0.98,
                0.19,
                boxstyle="round,pad=0.008,rounding_size=0.015",
                facecolor="#FFF9F5",
                edgecolor="#FDBA74",
                linewidth=1.2,
            )
        )
        ax1.text(0.025, 0.695, "RINGKASAN REKOMENDASI MANAJEMEN", fontsize=9.8, fontweight="bold", color="#C2410C")
        teks_rek = (
            f"• Rekomendasi Penetapan Harga : {format_rp(round(res['p_opt']))}/gelas (titik optimum eksak {format_rp(res['p_opt'])}, "
            f"volume optimal {res['q_opt']:.1f} gelas/hari, omzet optimal {format_rp(res['omzet_opt'])}/hari).\n"
            f"• Struktur Biaya Operasional  : HPP = {format_rp(cfg['hpp_rp']/1000.0)}/gelas  |  Biaya Tetap = {format_rp(cfg['biaya_tetap_rp']/1000.0)}/hari  |  "
            f"Stok Harian = {cfg['stok_susu']:.0f} ml Susu, {cfg['stok_kopi']:.0f} g Kopi, {cfg['stok_sirup']:.0f} ml Sirup.\n"
            f"• Alokasi Produksi 3 Produk   : Americano = {res['sol_gauss'][0]:.1f} gelas  |  Kopi Susu Gula Aren = {res['sol_gauss'][1]:.1f} gelas  |  "
            f"Caramel Latte = {res['sol_gauss'][2]:.1f} gelas (Residual SPL = {res['eval_spl']['residual_norm']:.2e})."
        )
        ax1.text(0.025, 0.655, teks_rek, fontsize=8.8, color="#292524", va="top", linespacing=1.65)

        # Tabel Ringkasan Kinerja & Galat 6 Metode
        ax1.text(0.01, 0.49, "RINGKASAN KINERJA & ANALISIS GALAT 6 METODE KOMPUTASI NUMERIK", fontsize=9.8, fontweight="bold", color="#1C1917")
        kolom = ["Metode Numerik", "Fungsi Bisnis", "Keluaran Utama", "Indikator Akurasi / Galat"]
        isi_tabel = [
            ["Regresi Kuadratik", "Prediksi Permintaan Q(p)", f"{res['q_target_kuad']:.2f} gelas/hari", f"R² = {res['metrik_kuad']['r2']:.5f} | RMSE = {res['metrik_kuad']['rmse']:.2f} gls"],
            ["Interpolasi Lagrange", "Estimasi Titik Harga", f"{res['q_target_lag']:.2f} gelas/hari", f"Simpul = {len(res['p_simpul'])} titik" + (" (Ekstrapolasi)" if res["is_ekstrapolasi"] else " (Dalam Rentang)")],
            ["Bisection (Bagi Dua)", "Optimasi Harga π'(p)=0", format_rp(res["res_bis"]["akar"]) if res["optimasi_ok"] else "-", f"{res['res_bis']['iterasi']} iterasi | Galat {res['g_bis']['galat_mutlak']:.2e}" if res["optimasi_ok"] else "-"],
            ["Newton-Raphson", "Optimasi Harga Cepat", format_rp(res["res_nr"]["akar"]) if res["optimasi_ok"] else "-", f"{res['res_nr']['iterasi']} iterasi | Galat {res['g_nr']['galat_mutlak']:.2e}" if res["optimasi_ok"] else "-"],
            ["Eliminasi Gauss + Pivoting", "Alokasi 3 Menu (SPL)", f"{res['sol_gauss'][0]:.0f}/{res['sol_gauss'][1]:.0f}/{res['sol_gauss'][2]:.0f} gls", f"Residual ||Ax-b||₂ = {res['eval_spl']['residual_norm']:.2e}"],
            ["Trapezoidal & Simpson 1/3", f"Omzet {int(res['T'])} Hari", format_rp(res["res_simp"]["hasil"]), f"Trap: {res['g_trap']['galat_mutlak']:.2e} | Simp: {res['g_simp']['galat_mutlak']:.2e}"],
        ]
        tbl = ax1.table(
            cellText=isi_tabel,
            colLabels=kolom,
            cellLoc="left",
            colWidths=[0.22, 0.22, 0.20, 0.34],
            bbox=[0.01, 0.04, 0.98, 0.42],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8.3)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor("#E5DDD3")
            cell.PAD = 0.035
            if r == 0:
                cell.set_facecolor("#292524")
                cell.set_text_props(color="#FFFFFF", fontweight="bold")
            else:
                cell.set_facecolor("#FFFFFF" if r % 2 == 1 else "#FAF6F0")
                cell.set_text_props(color="#1C1917")

        pdf.savefig(fig1, dpi=140)
        plt.close(fig1)

        # ======================================================================
        # HALAMAN 2: PEMODELAN PERMINTAAN (REGRESI & INTERPOLASI LAGRANGE)
        # ======================================================================
        fig2 = plt.figure(figsize=(11.69, 8.27), facecolor="#FFFFFF")
        _header_halaman(
            fig2,
            f"ANALISIS PERMINTAAN & PREDIKSI PENJUALAN — {nama_menu.upper()}",
            "Komparasi Model Regresi Linear vs Kuadratik serta Estimasi Titik Harga dengan Interpolasi Lagrange",
            2,
        )
        xg = np.linspace(min(float(min(res["x_ribu"])), res["p_target"]), max(float(max(res["x_ribu"])), res["p_target"]), 250)
        f_reg = plot_perbandingan_regresi(
            res["x_ribu"], res["y_gelas"], xg,
            res["res_lin"]["model"](xg), res["res_lin"]["r2"],
            res["res_kuad"]["model"](xg), res["res_kuad"]["r2"],
            f"Regresi Linear vs Kuadratik — {nama_menu}",
            titik_prediksi=(res["p_target"], res["q_target_kuad"]),
            return_fig=True,
        )
        xgl = np.linspace(res["p_simpul"][0], res["p_simpul"][-1], 250)
        ygl = interpolasi_lagrange(res["p_simpul"], res["q_simpul"], xgl)
        f_lag = plot_kurva_data(
            res["p_simpul"], res["q_simpul"], xgl, ygl,
            f"Interpolasi Lagrange (Derajat {len(res['p_simpul']) - 1})",
            f"Interpolasi Lagrange — {nama_menu}",
            xlabel="Harga Jual per Gelas (Ribu Rp)",
            ylabel="Jumlah Penjualan Harian (Gelas)",
            titik_estimasi=None if res["is_ekstrapolasi"] else ([res["p_target"]], [res["q_target_lag"]]),
            label_estimasi=f"Target ({format_rp(res['p_target'])} → {res['q_target_lag']:.1f} gls)",
            return_fig=True,
        )

        ax2_l = fig2.add_axes([0.03, 0.28, 0.46, 0.56])
        ax2_r = fig2.add_axes([0.51, 0.28, 0.46, 0.56])
        _gambar_fig_ke_ax(f_reg, ax2_l)
        _gambar_fig_ke_ax(f_lag, ax2_r)

        b2, b1, b0 = res["res_kuad"]["koefisien"]
        a1, a0 = res["res_lin"]["koefisien"]
        ax2_note = fig2.add_axes([0.03, 0.08, 0.94, 0.16])
        ax2_note.axis("off")
        ax2_note.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor="#FAF6F0", edgecolor="#E5DDD3"))
        ax2_note.text(
            0.02, 0.82, "Catatan Model Permintaan:", fontsize=9.5, fontweight="bold", color="#1C1917", va="top"
        )
        ax2_note.text(
            0.02, 0.56,
            f"• Persamaan Regresi Kuadratik : Q(p) = {b2:.4f}p² + ({b1:.4f})p + {b0:.4f}  |  R² = {res['metrik_kuad']['r2']:.6f}  |  RMSE = {res['metrik_kuad']['rmse']:.4f} gelas\n"
            f"• Persamaan Regresi Linear    : Q(p) = {a1:.4f}p + {a0:.4f}  |  R² = {res['metrik_lin']['r2']:.6f}  |  RMSE = {res['metrik_lin']['rmse']:.4f} gelas\n"
            f"• Evaluasi Harga Target ({format_rp(res['p_target'])}) : Kuadratik = {res['q_target_kuad']:.2f} gelas/hari  |  Linear = {res['q_target_lin']:.2f} gelas/hari  |  Lagrange = {res['q_target_lag']:.2f} gelas/hari",
            fontsize=8.6, color="#44403C", va="top", linespacing=1.55,
        )
        pdf.savefig(fig2, dpi=140)
        plt.close(fig2)

        # ======================================================================
        # HALAMAN 3: OPTIMASI HARGA JUAL & KONVERGENSI AKAR
        # ======================================================================
        fig3 = plt.figure(figsize=(11.69, 8.27), facecolor="#FFFFFF")
        _header_halaman(
            fig3,
            f"OPTIMASI HARGA JUAL & KONVERGENSI AKAR — {nama_menu.upper()}",
            "Pencarian Titik Harga Laba Maksimum melalui Akar Laba Marginal π'(p) = 0 (Bisection vs Newton-Raphson)",
            3,
        )
        if res["optimasi_ok"]:
            rentang = (
                max(1.0, min(float(min(res["x_ribu"])) - 2.0, res["p_opt"] - 5.0)),
                max(float(max(res["x_ribu"])) + 2.0, res["p_opt"] + 5.0),
            )
            f_lb = plot_optimasi_laba(
                res["f_laba"], res["p_opt"], res["laba_opt"], rentang,
                f"Kurva Laba Harian & Harga Target — {nama_menu}",
                return_fig=True, p_target=res["p_target"],
            )
            rentang_ak = (
                max(1.0, min(float(min(res["x_ribu"])), res["p_opt"] - 3.0)),
                max(float(max(res["x_ribu"])), res["p_opt"] + 3.0),
            )
            f_ak = plot_akar_fungsi(
                res["f_marginal"], res["p_opt"],
                rentang_ak,
                "Akar Laba Marginal π'(p) = 0",
                xlabel="Harga Jual (Ribu Rp)", ylabel="Laba Marginal π'(p)",
                label_fungsi="π'(p)", return_fig=True,
            )
            f_kv = plot_konvergensi(
                res["res_bis"]["riwayat"], res["res_nr"]["riwayat"], res["p_eksak"],
                "Konvergensi Galat: Bisection vs Newton-Raphson",
                return_fig=True,
            )
            ax3_top = fig3.add_axes([0.16, 0.48, 0.68, 0.40])
            ax3_bl = fig3.add_axes([0.03, 0.08, 0.46, 0.37])
            ax3_br = fig3.add_axes([0.51, 0.08, 0.46, 0.37])
            _gambar_fig_ke_ax(f_lb, ax3_top)
            _gambar_fig_ke_ax(f_ak, ax3_bl)
            _gambar_fig_ke_ax(f_kv, ax3_br)
        pdf.savefig(fig3, dpi=140)
        plt.close(fig3)

        # ======================================================================
        # HALAMAN 4: KAPASITAS PRODUKSI (SPL) & PROYEKSI PENDAPATAN (INTEGRASI)
        # ======================================================================
        fig4 = plt.figure(figsize=(11.69, 8.27), facecolor="#FFFFFF")
        _header_halaman(
            fig4,
            f"KAPASITAS PRODUKSI (SPL) & PROYEKSI PENDAPATAN {int(res['T'])} HARI",
            "Eliminasi Gauss + Partial Pivoting untuk Alokasi 3 Menu serta Integrasi Trapezoidal vs Simpson 1/3",
            4,
        )
        daftar_n = sorted(set([10, 30, 60, 120, res["n_pias"]]))
        gt_arr, gs_arr = [], []
        for nv in daftar_n:
            rt = trapezoidal(res["f_omzet"], 0.0, res["T"], nv)
            rs = simpson_13(res["f_omzet"], 0.0, res["T"], nv)
            gt_arr.append(hitung_galat(res["eksak_int"], rt["hasil"])["galat_mutlak"])
            gs_arr.append(hitung_galat(res["eksak_int"], rs["hasil"])["galat_mutlak"])

        f_spl = plot_alokasi_menu(
            ["Americano", "Kopi Susu\nGula Aren", "Caramel Latte"],
            np.maximum(res["sol_gauss"], 0),
            "Alokasi Produksi Harian 3 Produk (Eliminasi Gauss)",
            return_fig=True,
        )
        f_area = plot_area_integral(
            res["f_omzet"], 0.0, res["T"], res["res_trap"]["x"], res["res_trap"]["y"],
            f"Area Pendapatan ({int(res['T'])} Hari, n={res['n_pias']})",
            xlabel="Hari ke-t", ylabel="Laju Omzet R(t) (Ribu Rp)",
            label_fungsi="Laju Pendapatan R(t)", return_fig=True,
        )
        f_err = plot_galat_integral(
            daftar_n, gt_arr, gs_arr,
            "Penurunan Galat: Trapezoidal O(h²) vs Simpson 1/3 O(h⁴)",
            return_fig=True,
        )

        ax4_top = fig4.add_axes([0.20, 0.49, 0.60, 0.39])
        ax4_bl = fig4.add_axes([0.03, 0.08, 0.46, 0.38])
        ax4_br = fig4.add_axes([0.51, 0.08, 0.46, 0.38])
        _gambar_fig_ke_ax(f_spl, ax4_top)
        _gambar_fig_ke_ax(f_area, ax4_bl)
        _gambar_fig_ke_ax(f_err, ax4_br)
        pdf.savefig(fig4, dpi=140)
        plt.close(fig4)

        # ======================================================================
        # HALAMAN 5: KEANDALAN SISTEM, PROTEKSI & KESIMPULAN EKSEKUTIF
        # ======================================================================
        fig5 = plt.figure(figsize=(11.69, 8.27), facecolor="#FFFFFF")
        _header_halaman(
            fig5,
            "KEANDALAN SISTEM, PROTEKSI & KESIMPULAN EKSEKUTIF",
            "Rekapitulasi Pemeriksaan Otomatis Keandalan Sistem & Ringkasan Hasil Analisis Numerik",
            5,
        )
        ax5 = fig5.add_axes([0.03, 0.07, 0.94, 0.80])
        ax5.axis("off")
        ax5.set_xlim(0, 1)
        ax5.set_ylim(0, 1)

        lulus_cnt = sum(1 for x in hasil_qa if x["lulus"])
        ax5.add_patch(
            FancyBboxPatch(
                (0.01, 0.87),
                0.98,
                0.095,
                boxstyle="round,pad=0.008,rounding_size=0.014",
                facecolor="#ECFDF5",
                edgecolor="#10B981",
                linewidth=1.5,
            )
        )
        ax5.text(
            0.03,
            0.917,
            f"STATUS PEMERIKSAAN OTOMATIS SISTEM:  {lulus_cnt}/{len(hasil_qa)} PEMERIKSAAN VALID",
            fontsize=10.8,
            fontweight="bold",
            color="#065F46",
            va="center",
        )

        peta_ringkas_qa = {
            "TC-01": (
                "Validasi Rentang Harga (Bisection)",
                "Proteksi Aktif — Menolak rentang tanpa perubahan tanda (f(a)*f(b) > 0) dengan aman.",
            ),
            "TC-02": (
                "Proteksi Pembagian Nol (Newton-Raphson)",
                "Proteksi Aktif — Mencegah pembagian nol ketika turunan fungsi f'(x) = 0.",
            ),
            "TC-03": (
                "Deteksi Matriks Singular (Eliminasi Gauss)",
                "Proteksi Aktif — Mendeteksi persamaan stok duplikat / matriks singular (det = 0).",
            ),
            "TC-04": (
                "Validasi Segmen Proyeksi (Simpson 1/3)",
                "Proteksi Aktif — Menolak jumlah pias ganjil (n = 15); wajib genap dan n >= 2.",
            ),
            "TC-05": (
                "Validasi Titik Harga Unik (Lagrange)",
                "Proteksi Aktif — Menolak titik simpul harga duplikat pada proses interpolasi.",
            ),
            "TC-06": (
                "Kalibrasi Presisi Eksak (f(x) = x^2 - 4)",
                None,
            ),
        }

        rows_qa = []
        for idx_qa, x in enumerate(hasil_qa, start=1):
            judul_r, ket_r = peta_ringkas_qa.get(x["kode"], (x["deskripsi"], x["detail"]))
            hasil_teks = ket_r if (ket_r and x["lulus"]) else x["detail"]
            rows_qa.append(
                [
                    f"{idx_qa}",
                    "VALID" if x["lulus"] else "PERLU CEK",
                    textwrap.fill(judul_r, width=38),
                    textwrap.fill(hasil_teks, width=58),
                ]
            )

        tbl5 = ax5.table(
            cellText=rows_qa,
            colLabels=["No", "Status", "Pemeriksaan Keandalan Sistem", "Hasil Verifikasi"],
            cellLoc="left",
            colWidths=[0.055, 0.095, 0.34, 0.49],
            bbox=[0.01, 0.32, 0.98, 0.51],
        )
        tbl5.auto_set_font_size(False)
        tbl5.set_fontsize(8.1)
        for (r, c), cell in tbl5.get_celld().items():
            cell.set_edgecolor("#E5DDD3")
            cell.PAD = 0.025 if c >= 2 else 0.04
            if r == 0:
                cell.set_facecolor("#292524")
                cell.set_text_props(
                    color="#FFFFFF",
                    fontweight="bold",
                    ha="center" if c in (0, 1) else "left",
                )
            else:
                cell.set_facecolor("#FFFFFF" if r % 2 == 1 else "#FAF6F0")
                if c == 0:
                    cell.set_text_props(color="#57534E", fontweight="bold", ha="center")
                elif c == 1:
                    cell.set_text_props(color="#047857", fontweight="bold", ha="center")
                elif c == 2:
                    cell.set_text_props(color="#1C1917", fontweight="bold", ha="left")
                else:
                    cell.set_text_props(color="#44403C", ha="left")

        ax5.add_patch(
            FancyBboxPatch(
                (0.01, 0.03),
                0.98,
                0.25,
                boxstyle="round,pad=0.008,rounding_size=0.015",
                facecolor="#FFF9F5",
                edgecolor="#FDBA74",
                linewidth=1.2,
            )
        )
        ax5.text(0.028, 0.248, "KESIMPULAN ANALISIS KOMPUTASI NUMERIK", fontsize=9.6, fontweight="bold", color="#C2410C")
        poin_k = [
            f"1. Regresi Kuadratik memberikan akurasi sangat tinggi (R² = {res['metrik_kuad']['r2']:.5f}, RMSE = {res['metrik_kuad']['rmse']:.2f} gelas) untuk memodelkan permintaan produk {nama_menu} dibanding model linear.",
            f"2. Optimasi laba marginal π'(p) = 0 menghasilkan harga jual optimal {format_rp(res['p_opt'])}/gelas; Newton-Raphson ({res['res_nr']['iterasi'] if res['optimasi_ok'] else '-'} iterasi) jauh lebih cepat dibanding Bisection ({res['res_bis']['iterasi'] if res['optimasi_ok'] else '-'} iterasi).",
            f"3. Eliminasi Gauss dengan Partial Pivoting menyelesaikan alokasi produksi 3 menu secara stabil terhadap pivot nol dengan norm residual {res['eval_spl']['residual_norm']:.2e}.",
            f"4. Integrasi Simpson 1/3 (n = {res['n_pias']}) memproyeksikan total pendapatan {int(res['T'])} hari sebesar {format_rp(res['res_simp']['hasil'])} dengan orde galat O(h⁴) yang jauh lebih presisi dibanding Trapezoidal O(h²).",
        ]
        kesimpulan = "\n".join(textwrap.fill(p, width=116, subsequent_indent="   ") for p in poin_k)
        ax5.text(0.028, 0.218, kesimpulan, fontsize=8.1, color="#292524", va="top", linespacing=1.42)
        pdf.savefig(fig5, dpi=140)
        plt.close(fig5)

    buf_pdf.seek(0)
    return buf_pdf.getvalue()
