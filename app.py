"""
app.py — BrewMetrics Executive Web Application (3-Step Guided Flow + RBAC + Multi-Menu CRUD)
Judul: Implementasi Metode Numerik dalam Optimasi Harga Jual dan Prediksi Penjualan
       pada Usaha Kedai Kopi

Menyatukan seluruh 4 modul praktikum ke dalam 1 rangkaian alur terpadu:
  Login RBAC -> Langkah 1: Manajemen Menu & Data (CRUD + Simpan Permanen JSON)
             -> Langkah 2: Dashboard Hasil & Analitik (6 Metode Numerik)
             -> Langkah 3: Validasi QA & Ekspor Laporan (300 DPI)
"""

import copy
import hashlib
import io
import json
import os
import time
import zipfile
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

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
from laporan_pdf import buat_laporan_pdf
from main import (
    BIAYA_TETAP_DEFAULT,
    FOLDER_GRAFIK,
    HARGA_HIST,
    HPP_DEFAULT,
    PENJUALAN_HIST,
    format_rp,
    jalankan_daftar_uji_qa,
)

# ==============================================================================
# PENYIMPANAN PERMANEN LOKAL (DATABASE JSON MULTI-MENU)
# ==============================================================================

FILE_DATABASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_kedai_kopi.json")
FILE_USERS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "users_kedai_kopi.json")


def buat_database_default() -> dict:
    """Membuat katalog awal 6 varian produk kedai kopi realistis untuk analisis multi-produk."""
    return {
        "nama_kedai": "Kedai Kopi Nusantara",
        "menu_aktif": "Kopi Susu Gula Aren",
        "stok_susu": 19500.0,
        "stok_kopi": 2730.0,
        "stok_sirup": 3550.0,
        "periode_hari": 30,
        "n_pias": 30,
        "tol": 1e-6,
        "menus": {
            "Kopi Susu Gula Aren": {
                "hpp_rp": int(HPP_DEFAULT * 1000),
                "biaya_tetap_rp": int(BIAYA_TETAP_DEFAULT * 1000),
                "harga_target_rp": 21500,
                "x0_rp": 18000,
                "data": [
                    {"Harga Jual (Rp)": int(p * 1000), "Penjualan Harian (Gelas)": float(q)}
                    for p, q in zip(HARGA_HIST, PENJUALAN_HIST)
                ],
            },
            "Americano": {
                "hpp_rp": 5500,
                "biaya_tetap_rp": 350000,
                "harga_target_rp": 17000,
                "x0_rp": 16000,
                "data": [
                    {"Harga Jual (Rp)": 11000, "Penjualan Harian (Gelas)": 152.0},
                    {"Harga Jual (Rp)": 13000, "Penjualan Harian (Gelas)": 141.0},
                    {"Harga Jual (Rp)": 15000, "Penjualan Harian (Gelas)": 129.0},
                    {"Harga Jual (Rp)": 17000, "Penjualan Harian (Gelas)": 115.0},
                    {"Harga Jual (Rp)": 19000, "Penjualan Harian (Gelas)": 99.0},
                    {"Harga Jual (Rp)": 21000, "Penjualan Harian (Gelas)": 81.0},
                    {"Harga Jual (Rp)": 23000, "Penjualan Harian (Gelas)": 61.0},
                    {"Harga Jual (Rp)": 25000, "Penjualan Harian (Gelas)": 39.0},
                ],
            },
            "Caramel Latte": {
                "hpp_rp": 11000,
                "biaya_tetap_rp": 480000,
                "harga_target_rp": 26000,
                "x0_rp": 24000,
                "data": [
                    {"Harga Jual (Rp)": 18000, "Penjualan Harian (Gelas)": 135.0},
                    {"Harga Jual (Rp)": 20000, "Penjualan Harian (Gelas)": 124.0},
                    {"Harga Jual (Rp)": 22000, "Penjualan Harian (Gelas)": 112.0},
                    {"Harga Jual (Rp)": 24000, "Penjualan Harian (Gelas)": 98.0},
                    {"Harga Jual (Rp)": 26000, "Penjualan Harian (Gelas)": 83.0},
                    {"Harga Jual (Rp)": 28000, "Penjualan Harian (Gelas)": 66.0},
                    {"Harga Jual (Rp)": 30000, "Penjualan Harian (Gelas)": 48.0},
                    {"Harga Jual (Rp)": 32000, "Penjualan Harian (Gelas)": 29.0},
                ],
            },
            "Matcha Latte": {
                "hpp_rp": 10500,
                "biaya_tetap_rp": 440000,
                "harga_target_rp": 25000,
                "x0_rp": 23000,
                "data": [
                    {"Harga Jual (Rp)": 17000, "Penjualan Harian (Gelas)": 128.0},
                    {"Harga Jual (Rp)": 19000, "Penjualan Harian (Gelas)": 118.0},
                    {"Harga Jual (Rp)": 21000, "Penjualan Harian (Gelas)": 106.0},
                    {"Harga Jual (Rp)": 23000, "Penjualan Harian (Gelas)": 93.0},
                    {"Harga Jual (Rp)": 25000, "Penjualan Harian (Gelas)": 78.0},
                    {"Harga Jual (Rp)": 27000, "Penjualan Harian (Gelas)": 61.0},
                    {"Harga Jual (Rp)": 29000, "Penjualan Harian (Gelas)": 43.0},
                    {"Harga Jual (Rp)": 31000, "Penjualan Harian (Gelas)": 24.0},
                ],
            },
            "Cappuccino": {
                "hpp_rp": 9000,
                "biaya_tetap_rp": 420000,
                "harga_target_rp": 23000,
                "x0_rp": 21000,
                "data": [
                    {"Harga Jual (Rp)": 15000, "Penjualan Harian (Gelas)": 146.0},
                    {"Harga Jual (Rp)": 17000, "Penjualan Harian (Gelas)": 135.0},
                    {"Harga Jual (Rp)": 19000, "Penjualan Harian (Gelas)": 123.0},
                    {"Harga Jual (Rp)": 21000, "Penjualan Harian (Gelas)": 109.0},
                    {"Harga Jual (Rp)": 23000, "Penjualan Harian (Gelas)": 94.0},
                    {"Harga Jual (Rp)": 25000, "Penjualan Harian (Gelas)": 76.0},
                    {"Harga Jual (Rp)": 27000, "Penjualan Harian (Gelas)": 57.0},
                    {"Harga Jual (Rp)": 29000, "Penjualan Harian (Gelas)": 36.0},
                ],
            },
            "Cold Brew Vanilla": {
                "hpp_rp": 10000,
                "biaya_tetap_rp": 430000,
                "harga_target_rp": 24500,
                "x0_rp": 22000,
                "data": [
                    {"Harga Jual (Rp)": 16000, "Penjualan Harian (Gelas)": 132.0},
                    {"Harga Jual (Rp)": 18000, "Penjualan Harian (Gelas)": 122.0},
                    {"Harga Jual (Rp)": 20000, "Penjualan Harian (Gelas)": 110.0},
                    {"Harga Jual (Rp)": 22000, "Penjualan Harian (Gelas)": 97.0},
                    {"Harga Jual (Rp)": 24000, "Penjualan Harian (Gelas)": 82.0},
                    {"Harga Jual (Rp)": 26000, "Penjualan Harian (Gelas)": 65.0},
                    {"Harga Jual (Rp)": 28000, "Penjualan Harian (Gelas)": 47.0},
                    {"Harga Jual (Rp)": 30000, "Penjualan Harian (Gelas)": 28.0},
                ],
            },
        },
    }


def muat_database() -> dict:
    """Memuat katalog menu & pengaturan dari file JSON lokal; membuat default jika belum ada."""
    if os.path.exists(FILE_DATABASE):
        try:
            with open(FILE_DATABASE, "r", encoding="utf-8") as f:
                db = json.load(f)
            if isinstance(db, dict) and isinstance(db.get("menus"), dict) and len(db["menus"]) >= 1:
                if db.get("menu_aktif") not in db["menus"]:
                    db["menu_aktif"] = next(iter(db["menus"].keys()))
                return db
        except Exception:
            pass
    db_def = buat_database_default()
    simpan_database(db_def)
    return db_def


def simpan_database(db: dict) -> None:
    """Menyimpan katalog menu & pengaturan secara permanen ke file JSON lokal."""
    with open(FILE_DATABASE, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2, ensure_ascii=False)


def df_dari_records(records: list) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if "Harga Jual (Rp)" not in df.columns or "Penjualan Harian (Gelas)" not in df.columns:
        df = pd.DataFrame(buat_database_default()["menus"]["Kopi Susu Gula Aren"]["data"])
    df["Harga Jual (Rp)"] = pd.to_numeric(df["Harga Jual (Rp)"], errors="coerce")
    df["Penjualan Harian (Gelas)"] = pd.to_numeric(df["Penjualan Harian (Gelas)"], errors="coerce")
    return df.dropna().sort_values("Harga Jual (Rp)").reset_index(drop=True)


def records_dari_df(df: pd.DataFrame) -> list:
    df_c = df.copy()
    df_c["Harga Jual (Rp)"] = pd.to_numeric(df_c["Harga Jual (Rp)"], errors="coerce")
    df_c["Penjualan Harian (Gelas)"] = pd.to_numeric(df_c["Penjualan Harian (Gelas)"], errors="coerce")
    df_c = df_c.dropna().sort_values("Harga Jual (Rp)")
    return [
        {"Harga Jual (Rp)": int(r["Harga Jual (Rp)"]), "Penjualan Harian (Gelas)": float(r["Penjualan Harian (Gelas)"])}
        for _, r in df_c.iterrows()
    ]


# ==============================================================================
# KONFIGURASI HALAMAN & PALET "BOLD YET SOFT" MODERN COMMERCIAL SAAS
# ==============================================================================

st.set_page_config(
    page_title="BrewMetrics — Optimasi Harga & Prediksi Penjualan Kedai Kopi",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }
        #MainMenu, footer, header[data-testid="stHeader"],
        div[data-testid="InputInstructions"] {
            display: none !important;
            visibility: hidden;
            height: 0px;
        }
        .stApp {
            background:
                radial-gradient(circle at 8% 6%, rgba(251, 146, 60, 0.12) 0%, transparent 36%),
                radial-gradient(circle at 92% 10%, rgba(16, 185, 129, 0.10) 0%, transparent 34%),
                radial-gradient(circle at 50% 100%, rgba(99, 102, 241, 0.07) 0%, transparent 40%),
                #FAF8F5;
            color: #1C1917;
        }
        .block-container {
            max-width: 1180px !important;
            padding-top: 1.35rem !important;
            padding-bottom: 3rem !important;
        }

        /* Navbar atas modern */
        .topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: rgba(255, 255, 255, 0.92);
            backdrop-filter: blur(10px);
            border: 1px solid #EFE4D8;
            border-radius: 18px;
            padding: 0.95rem 1.55rem;
            margin-bottom: 0.7rem;
            box-shadow: 0 8px 26px rgba(220, 95, 46, 0.06);
        }
        .brand-wrap {
            display: flex;
            align-items: center;
            gap: 13px;
        }
        .brand-icon {
            width: 44px;
            height: 44px;
            border-radius: 13px;
            background: linear-gradient(135deg, #F97316 0%, #DC5F2E 55%, #C2410C 100%);
            color: #FFFFFF;
            font-size: 1.3rem;
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 6px 16px rgba(220, 95, 46, 0.30);
        }
        .brand-title {
            font-size: 1.08rem;
            font-weight: 800;
            color: #1C1917;
            letter-spacing: -0.3px;
            line-height: 1.2;
        }
        .brand-sub {
            font-size: 0.78rem;
            color: #6B625B;
            font-weight: 500;
            margin-top: 2px;
        }
        .user-chip {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 0.36rem 0.95rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 800;
        }
        .chip-owner {
            background: linear-gradient(135deg, #FEF3C7 0%, #FDE68A 100%);
            color: #92400E;
            border: 1px solid #F59E0B;
        }
        .chip-manager {
            background: linear-gradient(135deg, #DBEAFE 0%, #BFDBFE 100%);
            color: #1E40AF;
            border: 1px solid #60A5FA;
        }
        .chip-staff {
            background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
            color: #065F46;
            border: 1px solid #34D399;
        }

        /* Kartu konten putih cerah */
        .lux-card {
            background: rgba(255, 255, 255, 0.95);
            border: 1px solid #EFE4D8;
            border-left: 5px solid #EA580C;
            border-radius: 18px;
            padding: 1.25rem 1.55rem;
            box-shadow: 0 6px 22px rgba(28, 25, 23, 0.04);
            margin-bottom: 1rem;
        }
        .lux-title {
            font-size: 1.08rem;
            font-weight: 800;
            color: #1C1917;
            margin: 0 0 0.22rem 0;
        }
        .lux-desc {
            font-size: 0.86rem;
            color: #6B625B;
            margin: 0;
            line-height: 1.55;
        }

        /* Kartu KPI berani tapi soft */
        .kpi-box {
            border-radius: 18px;
            padding: 1.2rem 1.35rem;
            box-shadow: 0 8px 22px rgba(28, 25, 23, 0.05);
            height: 100%;
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }
        .kpi-box:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 28px rgba(28, 25, 23, 0.08);
        }
        .kpi-amber {
            background: linear-gradient(145deg, #FFFFFF 0%, #FFF4DD 100%);
            border: 1px solid #FCD38D;
            border-top: 4px solid #F59E0B;
        }
        .kpi-mint {
            background: linear-gradient(145deg, #FFFFFF 0%, #E3FAF0 100%);
            border: 1px solid #86EFAC;
            border-top: 4px solid #10B981;
        }
        .kpi-indigo {
            background: linear-gradient(145deg, #FFFFFF 0%, #E8EFFF 100%);
            border: 1px solid #A5C4FF;
            border-top: 4px solid #3B82F6;
        }
        .kpi-coral {
            background: linear-gradient(145deg, #FFFFFF 0%, #FFE8E5 100%);
            border: 1px solid #FDA4AF;
            border-top: 4px solid #F43F5E;
        }
        .kpi-tag {
            display: inline-block;
            font-size: 0.69rem;
            font-weight: 800;
            letter-spacing: 0.7px;
            text-transform: uppercase;
            padding: 0.22rem 0.6rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
        }
        .tag-amber  { background: #FEF3C7; color: #B45309; }
        .tag-mint   { background: #D1FAE5; color: #047857; }
        .tag-indigo { background: #DBEAFE; color: #1D4ED8; }
        .tag-coral  { background: #FFE4E6; color: #BE123C; }
        .kpi-num {
            font-size: 1.62rem;
            font-weight: 800;
            color: #1C1917;
            letter-spacing: -0.5px;
            line-height: 1.2;
        }
        .kpi-foot {
            font-size: 0.8rem;
            color: #57534E;
            margin-top: 0.35rem;
            font-weight: 500;
        }

        /* Kartu Spotlight Rekomendasi Eksekutif */
        .spotlight {
            background: linear-gradient(145deg, #FFF8F3 0%, #FFEBDD 55%, #FFE0CC 100%);
            border: 1.5px solid #F7BC97;
            border-radius: 20px;
            padding: 1.55rem 1.7rem;
            height: 100%;
            box-shadow: 0 10px 28px rgba(234, 88, 12, 0.08);
        }
        .spotlight-label {
            display: inline-block;
            background: linear-gradient(90deg, #F97316 0%, #EA580C 100%);
            color: #FFFFFF;
            font-size: 0.7rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.9px;
            padding: 0.26rem 0.78rem;
            border-radius: 999px;
            margin-bottom: 0.7rem;
        }
        .spotlight h3 {
            margin: 0 0 0.55rem 0;
            font-size: 1.38rem;
            font-weight: 800;
            color: #1C1917;
            line-height: 1.28;
        }
        .spotlight p {
            font-size: 0.88rem;
            color: #57453A;
            line-height: 1.6;
            margin-bottom: 0.9rem;
        }
        .bullet-row {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 18px;
            padding: 0.68rem 0;
            border-bottom: 1px solid rgba(220, 95, 46, 0.16);
            font-size: 0.85rem;
            line-height: 1.45;
        }
        .bullet-row:last-child { border-bottom: none; }
        .bullet-k { color: #6B5344; font-weight: 500; }
        .bullet-v { color: #1C1917; font-weight: 800; text-align: right; white-space: nowrap; }

        /* Tombol Primary & Secondary */
        .stButton > button[kind="primary"],
        .stDownloadButton > button[kind="primary"] {
            background: linear-gradient(135deg, #F97316 0%, #DC5F2E 55%, #C2410C 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 13px !important;
            font-weight: 700 !important;
            padding: 0.65rem 1.2rem !important;
            box-shadow: 0 8px 20px rgba(220, 95, 46, 0.26) !important;
            transition: all 0.2s ease !important;
        }
        .stButton > button[kind="primary"]:hover,
        .stDownloadButton > button[kind="primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 10px 24px rgba(220, 95, 46, 0.34) !important;
        }
        .stButton > button[kind="secondary"],
        .stDownloadButton > button[kind="secondary"] {
            background: rgba(255, 255, 255, 0.94) !important;
            color: #3F3A36 !important;
            border: 1px solid #E5D9CC !important;
            border-radius: 13px !important;
            font-weight: 600 !important;
            padding: 0.6rem 1.05rem !important;
        }
        .stButton > button[kind="secondary"]:hover,
        .stDownloadButton > button[kind="secondary"]:hover {
            background: #FFF7F0 !important;
            border-color: #FDBA74 !important;
            color: #C2410C !important;
        }

        /* Halaman Login Split-Screen Unique & Colorful */
        .login-stage { margin-top: 1.2rem; }
        .login-showcase {
            position: relative;
            overflow: hidden;
            border-radius: 26px;
            padding: 2.3rem 2.2rem;
            min-height: 495px;
            background:
                radial-gradient(circle at 12% 18%, rgba(251, 146, 60, 0.34) 0%, transparent 46%),
                radial-gradient(circle at 88% 15%, rgba(52, 211, 153, 0.28) 0%, transparent 45%),
                radial-gradient(circle at 82% 88%, rgba(167, 139, 250, 0.30) 0%, transparent 48%),
                radial-gradient(circle at 18% 85%, rgba(251, 113, 133, 0.24) 0%, transparent 45%),
                linear-gradient(145deg, #FFF7ED 0%, #FDF2F8 50%, #ECFDF5 100%);
            border: 1.5px solid rgba(255, 255, 255, 0.9);
            box-shadow: 0 20px 48px rgba(220, 95, 46, 0.11);
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        .showcase-pill {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            background: rgba(255, 255, 255, 0.85);
            backdrop-filter: blur(8px);
            border: 1px solid rgba(249, 115, 22, 0.25);
            color: #C2410C;
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 1px;
            text-transform: uppercase;
            padding: 0.34rem 0.9rem;
            border-radius: 999px;
            width: fit-content;
            box-shadow: 0 4px 12px rgba(249, 115, 22, 0.08);
        }
        .showcase-title {
            font-size: 2.05rem;
            font-weight: 800;
            color: #1C1917;
            line-height: 1.18;
            letter-spacing: -0.6px;
            margin: 1rem 0 0.65rem 0;
        }
        .showcase-title span {
            background: linear-gradient(90deg, #EA580C 0%, #D97706 45%, #059669 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .showcase-desc {
            font-size: 0.9rem;
            color: #57534E;
            line-height: 1.6;
            max-width: 92%;
            margin-bottom: 1.2rem;
        }
        .showcase-art {
            background: rgba(255, 255, 255, 0.68);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.9);
            border-radius: 18px;
            padding: 1rem 1.2rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 8px 20px rgba(28, 25, 23, 0.04);
        }
        .feature-pills { display: flex; flex-wrap: wrap; gap: 8px; }
        .f-pill {
            background: rgba(255, 255, 255, 0.86);
            border: 1px solid rgba(255, 255, 255, 0.95);
            border-radius: 12px;
            padding: 0.45rem 0.8rem;
            font-size: 0.77rem;
            font-weight: 700;
            color: #292524;
            box-shadow: 0 4px 10px rgba(28, 25, 23, 0.04);
        }
        .f-dot-orange { color: #EA580C; margin-right: 5px; }
        .f-dot-mint   { color: #059669; margin-right: 5px; }
        .f-dot-violet { color: #7C3AED; margin-right: 5px; }

        .login-card-top {
            height: 6px;
            border-radius: 999px;
            background: linear-gradient(90deg, #F97316 0%, #F59E0B 28%, #10B981 55%, #3B82F6 78%, #8B5CF6 100%);
            margin-bottom: 1.2rem;
        }
        .login-brand-row { display: flex; align-items: center; gap: 12px; margin-bottom: 1.1rem; }
        .login-mini-icon {
            width: 44px;
            height: 44px;
            border-radius: 13px;
            background: linear-gradient(135deg, #F97316 0%, #EA580C 55%, #C2410C 100%);
            color: #FFFFFF;
            font-size: 1.35rem;
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 8px 18px rgba(234, 88, 12, 0.28);
        }
        .login-heading { font-size: 1.38rem; font-weight: 800; color: #1C1917; margin: 0; line-height: 1.2; }
        .login-subtext { font-size: 0.82rem; color: #78716C; margin: 0.15rem 0 0 0; }

        /* Kartu QA */
        .qa-row {
            display: flex;
            align-items: flex-start;
            gap: 12px;
            background: rgba(255, 255, 255, 0.96);
            border: 1px solid #EFE4D8;
            border-radius: 14px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
            box-shadow: 0 3px 10px rgba(28, 25, 23, 0.03);
        }
        .qa-pill-ok {
            background: linear-gradient(135deg, #10B981 0%, #059669 100%);
            color: #FFFFFF;
            font-size: 0.7rem;
            font-weight: 800;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            white-space: nowrap;
        }
        .qa-pill-err {
            background: linear-gradient(135deg, #F43F5E 0%, #BE123C 100%);
            color: #FFFFFF;
            font-size: 0.7rem;
            font-weight: 800;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            white-space: nowrap;
        }
        /* Styling modal dialog popup agar benar-benar mungil (280px), cute, & terpusat */
        div[role="dialog"],
        div[aria-modal="true"],
        div[data-testid="stDialog"] [role="dialog"] {
            width: 280px !important;
            max-width: 280px !important;
            min-width: 0px !important;
            border-radius: 22px !important;
            background: linear-gradient(160deg, #FFFFFF 0%, #FFF8F2 100%) !important;
            border: 1.5px solid #F3DEC8 !important;
            box-shadow: 0 20px 50px rgba(220, 95, 46, 0.16) !important;
            padding: 0.45rem 0.65rem 0.75rem 0.65rem !important;
            margin: auto !important;
        }
        div[role="dialog"] > div {
            padding: 0.2rem 0.35rem !important;
            gap: 0.4rem !important;
        }
        div[role="dialog"] header,
        div[role="dialog"] button[aria-label="Close"] {
            display: none !important;
        }
        .cute-pop-wrap {
            text-align: center;
            padding: 0.2rem 0.2rem 0.1rem 0.2rem;
        }
        .cute-pop-icon {
            width: 44px;
            height: 44px;
            border-radius: 50%;
            background: linear-gradient(135deg, #FFF1E6 0%, #FFE0CC 100%);
            border: 1.5px solid #FDBA74;
            font-size: 1.25rem;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 0.5rem;
            box-shadow: 0 6px 14px rgba(249, 115, 22, 0.14);
        }
        .cute-pop-title {
            font-size: 0.98rem;
            font-weight: 800;
            color: #1C1917;
            margin: 0 0 0.28rem 0;
        }
        .cute-pop-msg {
            font-size: 0.8rem;
            color: #6B625B;
            line-height: 1.45;
            margin: 0 0 0.65rem 0;
        }
        /* Strip Ringkasan Live Eksklusif di Langkah 1 */
        .live-strip {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 14px;
            background: linear-gradient(135deg, #FFFFFF 0%, #FFFBF5 60%, #FFF3E4 100%);
            border: 1px solid #F0DEC8;
            border-left: 4px solid #10B981;
            border-radius: 15px;
            padding: 0.85rem 1.25rem;
            margin: 0.5rem 0 0.25rem 0;
            box-shadow: 0 4px 16px rgba(28, 25, 23, 0.04);
        }
        .live-group {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 18px;
        }
        .live-status {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            background: #ECFDF5;
            color: #047857;
            border: 1px solid #A7F3D0;
            border-radius: 999px;
            padding: 0.25rem 0.75rem;
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.5px;
            text-transform: uppercase;
        }
        .live-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #10B981;
            display: inline-block;
        }
        .live-stat {
            display: flex;
            flex-direction: column;
            border-left: 1px solid #ECE2D6;
            padding-left: 14px;
        }
        .live-k {
            font-size: 0.68rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            color: #78716C;
        }
        .live-v {
            font-size: 0.88rem;
            font-weight: 800;
            color: #1C1917;
            margin-top: 1px;
        }
        .live-opt-pill {
            background: linear-gradient(135deg, #FEF3C7 0%, #FDE68A 100%);
            border: 1px solid #F59E0B;
            border-radius: 12px;
            padding: 0.42rem 0.95rem;
            text-align: right;
        }
        .live-opt-k {
            font-size: 0.66rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.6px;
            color: #92400E;
        }
        .live-opt-v {
            font-size: 1.05rem;
            font-weight: 800;
            color: #451A03;
            line-height: 1.2;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def tombol_unduh_grafik(fig, nama_file: str, label: str = "Unduh Grafik (PNG 300 DPI)"):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    buf.seek(0)
    st.download_button(
        label=label,
        data=buf,
        file_name=nama_file,
        mime="image/png",
        width="stretch",
    )


# ==============================================================================
# KONFIGURASI RBAC & MANAJEMEN AKUN KARYAWAN PERMANEN (JSON)
# ==============================================================================

def _hash_pw(teks: str) -> str:
    return hashlib.sha256(teks.encode("utf-8")).hexdigest()


ROLE_CONFIG = {
    "Owner": {
        "badge_class": "chip-owner",
        "badge_icon": "👑",
        "allowed_steps": [1, 2, 3, 4],
        "default_step": 1,
        "can_delete_product": True,
        "can_reset_catalog": True,
        "can_manage_users": True,
    },
    "Manager": {
        "badge_class": "chip-manager",
        "badge_icon": "📋",
        "allowed_steps": [1, 2, 3],
        "default_step": 1,
        "can_delete_product": False,
        "can_reset_catalog": False,
        "can_manage_users": False,
    },
    "Staff": {
        "badge_class": "chip-staff",
        "badge_icon": "☕",
        "allowed_steps": [2],
        "default_step": 2,
        "can_delete_product": False,
        "can_reset_catalog": False,
        "can_manage_users": False,
    },
}


def buat_users_default() -> dict:
    return {
        "admin": {
            "password_hash": _hash_pw("admin123"),
            "nama": "Owner",
            "role": "Owner",
            "aktif": True,
        },
        "manager": {
            "password_hash": _hash_pw("manager123"),
            "nama": "Store Manager",
            "role": "Manager",
            "aktif": True,
        },
        "staff": {
            "password_hash": _hash_pw("staff123"),
            "nama": "Staff Operasional",
            "role": "Staff",
            "aktif": True,
        },
    }


def simpan_users(users_dict: dict) -> None:
    with open(FILE_USERS, "w", encoding="utf-8") as f:
        json.dump(users_dict, f, indent=2, ensure_ascii=False)


def muat_users() -> dict:
    if os.path.exists(FILE_USERS):
        try:
            with open(FILE_USERS, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and len(data) >= 1:
                return data
        except Exception:
            pass
    default_u = buat_users_default()
    simpan_users(default_u)
    return default_u


MAX_LOGIN_ATTEMPTS = 3
LOCKOUT_SECONDS = 30

if "users_db" not in st.session_state:
    st.session_state.users_db = muat_users()

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "current_user" not in st.session_state:
    st.session_state.current_user = None
if "login_attempts" not in st.session_state:
    st.session_state.login_attempts = 0
if "lockout_until" not in st.session_state:
    st.session_state.lockout_until = 0.0
if "step" not in st.session_state:
    st.session_state.step = 1
if "db" not in st.session_state:
    st.session_state.db = muat_database()
if "editor_ver" not in st.session_state:
    st.session_state.editor_ver = 0
if "mode_input_baru" not in st.session_state:
    st.session_state.mode_input_baru = False
if "slider_ver" not in st.session_state:
    st.session_state.slider_ver = 0


def _muat_menu_ke_state(nama_menu: str) -> None:
    """Memuat seluruh parameter & tabel historis milik suatu menu ke state widget aktif."""
    db = st.session_state.db
    if nama_menu not in db["menus"]:
        nama_menu = next(iter(db["menus"].keys()))
    db["menu_aktif"] = nama_menu
    info = db["menus"][nama_menu]

    df_menu = df_dari_records(info["data"])
    st.session_state.df_base = df_menu.copy()
    st.session_state.df_active = df_menu.copy()
    st.session_state.editor_ver += 1
    st.session_state.slider_ver += 1
    st.session_state.mode_input_baru = False

    x0_default = int(info.get("x0_rp", int(df_menu["Harga Jual (Rp)"].median())))

    st.session_state.cfg = {
        "nama_kedai": str(db["nama_kedai"]),
        "nama_menu": str(nama_menu),
        "hpp_rp": int(info["hpp_rp"]),
        "biaya_tetap_rp": int(info["biaya_tetap_rp"]),
        "harga_target_rp": int(info["harga_target_rp"]),
        "stok_susu": float(db["stok_susu"]),
        "stok_kopi": float(db["stok_kopi"]),
        "stok_sirup": float(db["stok_sirup"]),
        "periode_hari": int(db["periode_hari"]),
        "n_pias": int(db["n_pias"]),
        "tol": float(db["tol"]),
        "x0_rp": x0_default,
    }

    # Sinkronkan state widget input & dropdown katalog agar tidak balik ke menu lama
    c = st.session_state.cfg
    st.session_state.select_katalog_step1 = nama_menu
    st.session_state.select_katalog_step2 = nama_menu
    st.session_state.w_kedai = c["nama_kedai"]
    st.session_state.w_menu = c["nama_menu"]
    st.session_state.w_hpp = c["hpp_rp"]
    st.session_state.w_tetap = c["biaya_tetap_rp"]
    st.session_state.w_target = c["harga_target_rp"]
    st.session_state.w_hari = c["periode_hari"]
    st.session_state.w_susu = c["stok_susu"]
    st.session_state.w_kopi = c["stok_kopi"]
    st.session_state.w_sirup = c["stok_sirup"]
    st.session_state.w_tol = c["tol"]
    st.session_state.w_x0 = c["x0_rp"]
    st.session_state.w_n = c["n_pias"]


def _simpan_state_aktif_ke_db(nama_baru: str = None) -> str:
    """Menyimpan seluruh perubahan menu aktif & pengaturan kedai ke file JSON permanen."""
    db = st.session_state.db
    c = st.session_state.cfg
    nama_lama = db["menu_aktif"]
    nama_final = (nama_baru or c["nama_menu"]).strip() or nama_lama

    df_valid = st.session_state.df_active.copy()
    df_valid["Harga Jual (Rp)"] = pd.to_numeric(df_valid["Harga Jual (Rp)"], errors="coerce")
    df_valid["Penjualan Harian (Gelas)"] = pd.to_numeric(df_valid["Penjualan Harian (Gelas)"], errors="coerce")
    df_valid = df_valid.dropna().drop_duplicates(subset=["Harga Jual (Rp)"]).sort_values("Harga Jual (Rp)")

    # Jika rename biasa (bukan dari Bersihkan Layar), pindahkan key; jika dari Bersihkan Layar, simpan sebagai produk baru
    if (
        not st.session_state.get("mode_input_baru", False)
        and nama_final != nama_lama
        and nama_lama in db["menus"]
        and nama_final not in db["menus"]
    ):
        db["menus"].pop(nama_lama)
    st.session_state.mode_input_baru = False
    st.session_state.slider_ver += 1

    db["nama_kedai"] = c["nama_kedai"]
    db["menu_aktif"] = nama_final
    db["stok_susu"] = float(c["stok_susu"])
    db["stok_kopi"] = float(c["stok_kopi"])
    db["stok_sirup"] = float(c["stok_sirup"])
    db["periode_hari"] = int(c["periode_hari"])
    db["n_pias"] = int(c["n_pias"])
    db["tol"] = float(c["tol"])
    db["menus"][nama_final] = {
        "hpp_rp": int(c["hpp_rp"]),
        "biaya_tetap_rp": int(c["biaya_tetap_rp"]),
        "harga_target_rp": int(c["harga_target_rp"]),
        "x0_rp": int(c["x0_rp"]),
        "data": records_dari_df(df_valid),
    }

    c["nama_menu"] = nama_final
    st.session_state.df_base = df_valid.reset_index(drop=True)
    st.session_state.df_active = st.session_state.df_base.copy()
    simpan_database(db)
    return nama_final


if "cfg" not in st.session_state or "w_hpp" not in st.session_state:
    _muat_menu_ke_state(st.session_state.db["menu_aktif"])
elif st.session_state.get("pending_clear"):
    st.session_state.pop("pending_clear", None)
    df_kosong = pd.DataFrame(columns=["Harga Jual (Rp)", "Penjualan Harian (Gelas)"])
    df_kosong["Harga Jual (Rp)"] = df_kosong["Harga Jual (Rp)"].astype(float)
    df_kosong["Penjualan Harian (Gelas)"] = df_kosong["Penjualan Harian (Gelas)"].astype(float)
    st.session_state.df_base = df_kosong.copy()
    st.session_state.df_active = df_kosong.copy()
    st.session_state.editor_ver += 1
    st.session_state.slider_ver += 1
    st.session_state.mode_input_baru = True
    st.session_state.w_kedai = ""
    st.session_state.w_menu = ""
    st.session_state.w_hpp = 0
    st.session_state.w_tetap = 0
    st.session_state.w_target = 0
    st.session_state.w_susu = 0.0
    st.session_state.w_kopi = 0.0
    st.session_state.w_sirup = 0.0
    st.session_state.cfg.update(
        {
            "nama_kedai": "",
            "nama_menu": "",
            "hpp_rp": 0,
            "biaya_tetap_rp": 0,
            "harga_target_rp": 0,
            "stok_susu": 0.0,
            "stok_kopi": 0.0,
            "stok_sirup": 0.0,
        }
    )
elif st.session_state.get("pending_menu"):
    _muat_menu_ke_state(st.session_state.pop("pending_menu"))


def jalankan_mesin_numerik() -> dict:
    """Menjalankan seluruh rangkaian 6 metode numerik secara terpadu dari state aktif."""
    cfg = st.session_state.cfg
    df_raw = st.session_state.df_active.copy()
    df_raw["Harga Jual (Rp)"] = pd.to_numeric(df_raw["Harga Jual (Rp)"], errors="coerce")
    df_raw["Penjualan Harian (Gelas)"] = pd.to_numeric(df_raw["Penjualan Harian (Gelas)"], errors="coerce")
    df = df_raw.dropna().drop_duplicates(subset=["Harga Jual (Rp)"]).sort_values("Harga Jual (Rp)")
    if len(df) < 4:
        df = df_dari_records(buat_database_default()["menus"]["Kopi Susu Gula Aren"]["data"])
    x_ribu = df["Harga Jual (Rp)"].to_numpy(dtype=float) / 1000.0
    y_gelas = df["Penjualan Harian (Gelas)"].to_numpy(dtype=float)

    hpp = cfg["hpp_rp"] / 1000.0
    biaya_tetap = cfg["biaya_tetap_rp"] / 1000.0
    p_target = cfg["harga_target_rp"] / 1000.0
    tol = cfg["tol"]
    x0_val = cfg["x0_rp"] / 1000.0

    # 1. Regresi Linear & Kuadratik
    res_lin = regresi_polinomial(x_ribu, y_gelas, derajat=1)
    res_kuad = regresi_polinomial(x_ribu, y_gelas, derajat=2)
    metrik_lin = hitung_metrik_regresi(y_gelas, res_lin["y_pred"])
    metrik_kuad = hitung_metrik_regresi(y_gelas, res_kuad["y_pred"])

    # 2. Interpolasi Lagrange + Deteksi Ekstrapolasi
    idx_simpul = np.linspace(0, len(x_ribu) - 1, min(5, len(x_ribu)), dtype=int)
    p_simpul = x_ribu[idx_simpul]
    q_simpul = y_gelas[idx_simpul]
    q_target_lag = interpolasi_lagrange(p_simpul, q_simpul, p_target)
    is_ekstrapolasi = bool(p_target < float(np.min(p_simpul)) or p_target > float(np.max(p_simpul)))

    # 3. Optimasi Harga (Bisection & Newton-Raphson) — fleksibel untuk data kuadratik maupun linear murni
    b2, b1, b0 = res_kuad["koefisien"]
    f_laba = lambda p: (p - hpp) * (b2 * (p ** 2) + b1 * p + b0) - biaya_tetap
    A_q = 3.0 * b2
    B_q = 2.0 * (b1 - b2 * hpp)
    C_q = b0 - b1 * hpp
    f_marginal = lambda p: A_q * (p ** 2) + B_q * p + C_q
    df_marginal = lambda p: 2.0 * A_q * p + B_q

    optimasi_ok, err_opt = True, ""
    res_bis = res_nr = g_bis = g_nr = None
    p_eksak = p_target
    try:
        if abs(A_q) < 1e-10:
            # Kasus permintaan linear murni (b2 ≈ 0) -> pi'(p) = B_q*p + C_q = 0 (maksimum jika B_q < 0)
            if B_q >= -1e-12:
                raise ValueError("Kurva permintaan harus menurun terhadap harga agar memiliki puncak laba.")
            p_eksak = -C_q / B_q
            delta = max(4.0, 0.35 * max(float(max(x_ribu) - min(x_ribu)), 6.0))
            a_br = max(0.5, p_eksak - 0.73 * delta)
            b_br = p_eksak + 1.27 * delta
            x0_use = x0_val if x0_val > 0 else max(1.0, p_eksak - 0.4 * delta)
        else:
            disk = B_q ** 2 - 4.0 * A_q * C_q
            if disk < 0:
                raise ValueError("Dataset aktif tidak memiliki titik puncak laba real.")
            r1 = (-B_q + np.sqrt(disk)) / (2.0 * A_q)
            r2 = (-B_q - np.sqrt(disk)) / (2.0 * A_q)
            if df_marginal(r1) < 0:
                p_eksak, p_lain = r1, r2
            elif df_marginal(r2) < 0:
                p_eksak, p_lain = r2, r1
            else:
                raise ValueError("Tidak ditemukan titik maksimum lokal (π''(p*) < 0) pada dataset aktif.")

            # Pastikan interval Bisection asimetris dan hanya mengapit akar maksimum (tidak ikut akar minimum)
            jarak_akar = abs(p_eksak - p_lain)
            delta = min(6.0, 0.42 * jarak_akar) if jarak_akar > 1e-6 else 4.0
            a_br = max(0.5, p_eksak - 0.73 * delta)
            b_br = p_eksak + 1.27 * delta
            if f_marginal(a_br) * f_marginal(b_br) >= 0:
                a_br = max(0.5, p_eksak - 0.22 * delta)
                b_br = p_eksak + 0.38 * delta

            # Pastikan tebakan awal Newton-Raphson berada di sisi benar titik infleksi agar konvergen ke p_eksak
            p_infleksi = -B_q / (2.0 * A_q)
            if x0_val <= 0 or (p_eksak > p_infleksi and x0_val <= p_infleksi) or (p_eksak < p_infleksi and x0_val >= p_infleksi):
                x0_use = p_eksak - 0.35 * delta if (p_eksak - 0.35 * delta) > 0 else p_eksak + 0.35 * delta
            else:
                x0_use = x0_val

        res_bis = bisection(f_marginal, a_br, b_br, tol=tol)
        res_nr = newton_raphson(f_marginal, df_marginal, x0=x0_use, tol=tol)
        g_bis = hitung_galat(p_eksak, res_bis["akar"])
        g_nr = hitung_galat(p_eksak, res_nr["akar"])

        p_opt = res_nr["akar"]
        q_opt = float(res_kuad["model"](p_opt))
        laba_opt = float(f_laba(p_opt))
        omzet_opt = p_opt * q_opt
    except Exception as e:
        optimasi_ok, err_opt = False, str(e)
        p_opt, q_opt, laba_opt, omzet_opt = p_target, max(float(res_kuad["model"](p_target)), 1.0), 0.0, 2400.0

    # 4. Eliminasi Gauss + Partial Pivoting
    A_spl = np.array([[0.0, 150.0, 180.0], [18.0, 18.0, 15.0], [5.0, 30.0, 25.0]], dtype=float)
    b_spl = np.array([cfg["stok_susu"], cfg["stok_kopi"], cfg["stok_sirup"]], dtype=float)
    sol_gauss = eliminasi_gauss(A_spl, b_spl)
    eval_spl = hitung_residual_spl(A_spl, sol_gauss, b_spl)

    # 5. Integrasi Numerik (Trapezoidal & Simpson 1/3)
    R0 = max(omzet_opt, 500.0)
    f_omzet = lambda t: R0 + 15.0 * t + 350.0 * np.sin((2.0 * np.pi * t) / 7.0)
    antiturunan = lambda t: R0 * t + 7.5 * (t ** 2) - (350.0 * 7.0 / (2.0 * np.pi)) * np.cos((2.0 * np.pi * t) / 7.0)
    T = float(cfg["periode_hari"])
    n_p = int(cfg["n_pias"])
    eksak_int = float(antiturunan(T) - antiturunan(0.0))
    res_trap = trapezoidal(f_omzet, 0.0, T, n_p)
    res_simp = simpson_13(f_omzet, 0.0, T, n_p)

    return {
        "x_ribu": x_ribu,
        "y_gelas": y_gelas,
        "hpp": hpp,
        "p_target": p_target,
        "res_lin": res_lin,
        "res_kuad": res_kuad,
        "metrik_lin": metrik_lin,
        "metrik_kuad": metrik_kuad,
        "q_target_lin": float(res_lin["model"](p_target)),
        "q_target_kuad": float(res_kuad["model"](p_target)),
        "p_simpul": p_simpul,
        "q_simpul": q_simpul,
        "q_target_lag": q_target_lag,
        "is_ekstrapolasi": is_ekstrapolasi,
        "optimasi_ok": optimasi_ok,
        "err_opt": err_opt,
        "f_laba": f_laba,
        "f_marginal": f_marginal,
        "p_eksak": p_eksak,
        "res_bis": res_bis,
        "res_nr": res_nr,
        "g_bis": g_bis,
        "g_nr": g_nr,
        "p_opt": p_opt,
        "q_opt": q_opt,
        "laba_opt": laba_opt,
        "omzet_opt": omzet_opt,
        "sol_gauss": sol_gauss,
        "eval_spl": eval_spl,
        "R0": R0,
        "T": T,
        "n_pias": n_p,
        "f_omzet": f_omzet,
        "eksak_int": eksak_int,
        "res_trap": res_trap,
        "res_simp": res_simp,
        "g_trap": hitung_galat(eksak_int, res_trap["hasil"]),
        "g_simp": hitung_galat(eksak_int, res_simp["hasil"]),
    }


def ekspor_semua_grafik_aktif(res: dict, cfg: dict) -> list:
    """Mengekspor seluruh 8 grafik PNG (300 DPI) berdasarkan menu & data aktif."""
    os.makedirs(FOLDER_GRAFIK, exist_ok=True)
    tersimpan = []

    xg = np.linspace(float(min(res["x_ribu"])), float(max(res["x_ribu"])), 250)
    p1 = os.path.join(FOLDER_GRAFIK, "1_grafik_regresi_penjualan.png")
    plot_perbandingan_regresi(
        res["x_ribu"], res["y_gelas"], xg,
        res["res_lin"]["model"](xg), res["res_lin"]["r2"],
        res["res_kuad"]["model"](xg), res["res_kuad"]["r2"],
        f"Regresi Linear vs Kuadratik — {cfg['nama_menu']}",
        nama_file=p1,
        titik_prediksi=(res["p_target"], res["q_target_kuad"]),
    )
    tersimpan.append(p1)

    xgl = np.linspace(res["p_simpul"][0], res["p_simpul"][-1], 250)
    ygl = interpolasi_lagrange(res["p_simpul"], res["q_simpul"], xgl)
    p2 = os.path.join(FOLDER_GRAFIK, "2_grafik_interpolasi_lagrange.png")
    plot_kurva_data(
        res["p_simpul"], res["q_simpul"], xgl, ygl,
        f"Polinomial Interpolasi Lagrange (Derajat {len(res['p_simpul']) - 1})",
        f"Interpolasi Lagrange Permintaan — {cfg['nama_menu']}",
        nama_file=p2,
        xlabel="Harga Jual per Gelas (Ribu Rupiah)",
        ylabel="Jumlah Penjualan Harian (Gelas)",
        titik_estimasi=None if res["is_ekstrapolasi"] else ([res["p_target"]], [res["q_target_lag"]]),
        label_estimasi=f"Target ({format_rp(res['p_target'])} → {res['q_target_lag']:.1f} gls)",
    )
    tersimpan.append(p2)

    if res["optimasi_ok"]:
        p3a = os.path.join(FOLDER_GRAFIK, "3a_grafik_akar_laba_marginal.png")
        rentang_ak = (
            max(1.0, min(float(min(res["x_ribu"])), res["p_opt"] - 3.0)),
            max(float(max(res["x_ribu"])), res["p_opt"] + 3.0),
        )
        plot_akar_fungsi(
            res["f_marginal"], res["p_opt"],
            rentang_ak,
            f"Pencarian Akar Laba Marginal π'(p) = 0 — {cfg['nama_menu']}",
            nama_file=p3a,
            xlabel="Harga Jual per Gelas (Ribu Rupiah)",
            ylabel="Laba Marginal π'(p)",
            label_fungsi="Laba Marginal π'(p)",
        )
        tersimpan.append(p3a)

        rentang = (
            max(1.0, min(float(min(res["x_ribu"])) - 2.0, res["p_opt"] - 5.0)),
            max(float(max(res["x_ribu"])) + 2.0, res["p_opt"] + 5.0),
        )
        p3b = os.path.join(FOLDER_GRAFIK, "3b_grafik_optimasi_laba.png")
        plot_optimasi_laba(
            res["f_laba"], res["p_opt"], res["laba_opt"], rentang,
            f"Kurva Laba Harian & Harga Optimal — {cfg['nama_menu']}",
            nama_file=p3b,
            p_target=res["p_target"],
        )
        tersimpan.append(p3b)

        p3c = os.path.join(FOLDER_GRAFIK, "3c_grafik_konvergensi_akar.png")
        plot_konvergensi(
            res["res_bis"]["riwayat"], res["res_nr"]["riwayat"], res["p_eksak"],
            "Perbandingan Kecepatan Konvergensi: Bisection vs Newton-Raphson",
            nama_file=p3c,
        )
        tersimpan.append(p3c)

    daftar_n = sorted(set([10, 30, 60, 120, res["n_pias"]]))
    gt_arr, gs_arr = [], []
    for nv in daftar_n:
        rt = trapezoidal(res["f_omzet"], 0.0, res["T"], nv)
        rs = simpson_13(res["f_omzet"], 0.0, res["T"], nv)
        gt_arr.append(hitung_galat(res["eksak_int"], rt["hasil"])["galat_mutlak"])
        gs_arr.append(hitung_galat(res["eksak_int"], rs["hasil"])["galat_mutlak"])

    p4a = os.path.join(FOLDER_GRAFIK, "4a_grafik_integrasi_pendapatan.png")
    plot_area_integral(
        res["f_omzet"], 0.0, res["T"], res["res_trap"]["x"], res["res_trap"]["y"],
        f"Integrasi Area Pendapatan {cfg['nama_kedai']} ({int(res['T'])} Hari, n={res['n_pias']})",
        nama_file=p4a,
        xlabel="Hari ke-t",
        ylabel="Laju Pendapatan Harian R(t) (Ribu Rupiah)",
        label_fungsi="Laju Pendapatan R(t)",
    )
    tersimpan.append(p4a)

    p4b = os.path.join(FOLDER_GRAFIK, "4b_grafik_galat_integrasi.png")
    plot_galat_integral(
        daftar_n, gt_arr, gs_arr,
        "Perbandingan Penurunan Galat: Trapezoidal O(h²) vs Simpson 1/3 O(h⁴)",
        nama_file=p4b,
    )
    tersimpan.append(p4b)

    p5 = os.path.join(FOLDER_GRAFIK, "5_grafik_alokasi_menu_spl.png")
    plot_alokasi_menu(
        ["Americano", "Kopi Susu\nGula Aren", "Caramel Latte"],
        np.maximum(res["sol_gauss"], 0),
        f"Alokasi Produksi Harian 3 Produk — {cfg['nama_kedai']}",
        nama_file=p5,
    )
    tersimpan.append(p5)
    return tersimpan


# ==============================================================================
# GERBANG LOGIN SPLIT-SCREEN UNIQUE & COLORFUL
# ==============================================================================

@st.dialog(" ", width="small")
def _popup_login(judul_popup: str, pesan_popup: str, ikon: str = "⚠️"):
    st.markdown(
        f"""
        <div class="cute-pop-wrap">
            <div class="cute-pop-icon">{ikon}</div>
            <div class="cute-pop-title">{judul_popup}</div>
            <div class="cute-pop-msg">{pesan_popup}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Oke, Coba Lagi", type="primary", width="stretch"):
        st.rerun()


def tampilkan_halaman_login():
    st.markdown("<div class='login-stage'></div>", unsafe_allow_html=True)
    col_art, col_form = st.columns([1.25, 1.0], gap="large")

    with col_art:
        st.markdown(
            """
            <div class="login-showcase">
                <div>
                    <div class="showcase-pill">☕ BrewMetrics • Pricing & Sales Suite</div>
                    <div class="showcase-title">Smart Pricing.<br><span>Better Coffee Margin.</span></div>
                    <div class="showcase-desc">
                        Platform optimasi harga jual, prediksi permintaan harian, alokasi kapasitas menu,
                        dan proyeksi omzet kedai kopi berbasis enam metode komputasi numerik tervalidasi.
                    </div>
                </div>
                <div class="showcase-art">
                    <svg viewBox="0 0 420 128" width="100%" height="118" xmlns="http://www.w3.org/2000/svg">
                        <defs>
                            <linearGradient id="curveGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                                <stop offset="0%" stop-color="#F97316"/>
                                <stop offset="50%" stop-color="#10B981"/>
                                <stop offset="100%" stop-color="#6366F1"/>
                            </linearGradient>
                            <linearGradient id="fillGrad" x1="0%" y1="0%" x2="0%" y2="100%">
                                <stop offset="0%" stop-color="#10B981" stop-opacity="0.22"/>
                                <stop offset="100%" stop-color="#10B981" stop-opacity="0.01"/>
                            </linearGradient>
                        </defs>
                        <line x1="20" y1="108" x2="400" y2="108" stroke="#E5DDD3" stroke-width="1.5" stroke-dasharray="4 4"/>
                        <line x1="20" y1="68" x2="400" y2="68" stroke="#EFE8DF" stroke-width="1"/>
                        <path d="M 28 102 Q 115 26, 215 24 T 392 94 L 392 108 L 28 108 Z" fill="url(#fillGrad)"/>
                        <path d="M 28 102 Q 115 26, 215 24 T 392 94" fill="none" stroke="url(#curveGrad)" stroke-width="4" stroke-linecap="round"/>
                        <line x1="215" y1="24" x2="215" y2="108" stroke="#EA580C" stroke-width="1.5" stroke-dasharray="4 4"/>
                        <circle cx="215" cy="24" r="8" fill="#EA580C" stroke="#FFFFFF" stroke-width="3"/>
                        <circle cx="110" cy="52" r="5" fill="#F59E0B" stroke="#FFFFFF" stroke-width="2"/>
                        <circle cx="318" cy="58" r="5" fill="#6366F1" stroke="#FFFFFF" stroke-width="2"/>
                        <rect x="230" y="10" width="128" height="32" rx="9" fill="#FFFFFF" stroke="#FDBA74" stroke-width="1.3"/>
                        <text x="242" y="25" font-family="Plus Jakarta Sans, sans-serif" font-size="9.5" font-weight="700" fill="#9A3412">OPTIMAL MARGIN p*</text>
                        <text x="242" y="37" font-family="Plus Jakarta Sans, sans-serif" font-size="10.5" font-weight="800" fill="#1C1917">Laba Maksimum ↑</text>
                    </svg>
                </div>
                <div class="feature-pills">
                    <div class="f-pill"><span class="f-dot-orange">●</span>Optimasi Harga (Bisection &amp; NR)</div>
                    <div class="f-pill"><span class="f-dot-mint">●</span>Prediksi (Regresi &amp; Lagrange)</div>
                    <div class="f-pill"><span class="f-dot-violet">●</span>SPL Gauss &amp; Integrasi Simpson</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_form:
        st.markdown("<div style='height: 18px'></div>", unsafe_allow_html=True)
        sisa_kunci = int(np.ceil(st.session_state.lockout_until - time.time()))
        terkunci = sisa_kunci > 0
        if not terkunci and st.session_state.lockout_until > 0:
            st.session_state.lockout_until = 0.0
            st.session_state.login_attempts = 0

        with st.container(border=True):
            st.markdown(
                """
                <div class="login-card-top"></div>
                <div class="login-brand-row">
                    <div class="login-mini-icon">☕</div>
                    <div>
                        <div class="login-heading">Selamat Datang</div>
                        <div class="login-subtext">Silakan masuk ke akun Anda</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.form("form_login_user"):
                in_user = st.text_input("Username", placeholder="Masukkan username Anda", disabled=terkunci)
                in_pass = st.text_input("Password", type="password", placeholder="Masukkan password Anda", disabled=terkunci)
                st.markdown("<div style='height: 8px'></div>", unsafe_allow_html=True)
                btn_login = st.form_submit_button(
                    "Masuk ke BrewMetrics  →", type="primary", width="stretch", disabled=terkunci
                )

                if btn_login and not terkunci:
                    st.session_state.users_db = muat_users()
                    uname = in_user.strip().lower()
                    akun = st.session_state.users_db.get(uname)
                    if akun and akun["password_hash"] == _hash_pw(in_pass):
                        if not akun.get("aktif", True):
                            _popup_login(
                                "Akun Tidak Aktif",
                                "Akun Anda saat ini sedang dinonaktifkan. Silakan hubungi Owner untuk informasi lebih lanjut.",
                                "🔒",
                            )
                        else:
                            role_name = akun.get("role", "Staff")
                            rcfg = ROLE_CONFIG.get(role_name, ROLE_CONFIG["Staff"])
                            st.session_state.logged_in = True
                            st.session_state.login_attempts = 0
                            st.session_state.lockout_until = 0.0
                            st.session_state.current_user = {
                                "username": uname,
                                "nama": akun["nama"],
                                "role": role_name,
                                "badge_class": rcfg["badge_class"],
                                "badge_icon": rcfg["badge_icon"],
                                "allowed_steps": rcfg["allowed_steps"],
                                "default_step": rcfg["default_step"],
                                "can_delete_product": rcfg["can_delete_product"],
                                "can_reset_catalog": rcfg["can_reset_catalog"],
                                "can_manage_users": rcfg["can_manage_users"],
                            }
                            st.session_state.step = rcfg["default_step"]
                            st.toast(f"Selamat datang, {akun['nama']}!", icon="☕")
                            st.rerun()
                    else:
                        st.session_state.login_attempts += 1
                        sisa_coba = MAX_LOGIN_ATTEMPTS - st.session_state.login_attempts
                        if sisa_coba <= 0:
                            st.session_state.lockout_until = time.time() + LOCKOUT_SECONDS
                            _popup_login(
                                "Akses Dibatasi Sementara",
                                f"Terlalu banyak percobaan login yang gagal. Silakan tunggu {LOCKOUT_SECONDS} detik sebelum mencoba kembali.",
                                "🔒",
                            )
                        else:
                            _popup_login(
                                "Login Gagal",
                                "Silakan periksa kembali dan coba lagi.",
                                "⚠️",
                            )

            if terkunci and not btn_login:
                _popup_login(
                    "Akses Dibatasi Sementara",
                    f"Akses login sedang dibatasi sementara. Silakan coba kembali dalam {sisa_kunci} detik.",
                    "🔒",
                )


if not st.session_state.logged_in:
    tampilkan_halaman_login()
    st.stop()


# ==============================================================================
# NAVBAR ATAS, GUARD RBAC & STEPPER 3 LANGKAH
# ==============================================================================

cfg = st.session_state.cfg
usr = st.session_state.current_user or {
    "username": "staff",
    "nama": "Staff",
    "role": "Staff",
    "badge_class": "chip-staff",
    "badge_icon": "☕",
    "allowed_steps": [2],
    "default_step": 2,
    "can_delete_product": False,
    "can_reset_catalog": False,
    "izin_ringkas": "Akses Operasional",
}
allowed_steps = usr["allowed_steps"]
can_delete_product = usr.get("can_delete_product", False)
can_reset_catalog = usr.get("can_reset_catalog", False)
can_manage_users = usr.get("can_manage_users", False)

if st.session_state.step not in allowed_steps:
    st.session_state.step = usr["default_step"]

badge_cls = usr.get("badge_class", "chip-staff")
badge_ico = usr.get("badge_icon", "👤")
label_chip = usr["role"] if usr["nama"] == usr["role"] else f"{usr['nama']}"

if can_manage_users:
    nav_l, nav_u, nav_r = st.columns([4.4, 1.1, 0.85])
else:
    nav_l, nav_r = st.columns([5.2, 1.0])
    nav_u = None

with nav_l:
    st.markdown(
        f"""
        <div class="topbar">
            <div class="brand-wrap">
                <div class="brand-icon">☕</div>
                <div>
                    <div class="brand-title">{cfg['nama_kedai'] or 'Kedai Kopi'} — Pricing & Sales Intelligence</div>
                    <div class="brand-sub">Optimasi Harga Jual &amp; Prediksi Penjualan</div>
                </div>
            </div>
            <div class="user-chip {badge_cls}">{badge_ico} {label_chip}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
if nav_u is not None:
    with nav_u:
        st.markdown("<div style='height: 14px'></div>", unsafe_allow_html=True)
        if st.button(
            "👥 Kelola Akun",
            type="primary" if st.session_state.step == 4 else "secondary",
            width="stretch",
        ):
            st.session_state.step = 4
            st.rerun()
with nav_r:
    st.markdown("<div style='height: 14px'></div>", unsafe_allow_html=True)
    if st.button("Keluar", type="secondary", width="stretch"):
        st.session_state.logged_in = False
        st.session_state.current_user = None
        st.rerun()

s1, s2, s3 = st.columns(3)
with s1:
    bisa_1 = 1 in allowed_steps
    if st.button(
        "1. Katalog Produk & Data" if bisa_1 else "🔒 1. Katalog & Data (Owner / Manager)",
        type="primary" if st.session_state.step == 1 else "secondary",
        disabled=not bisa_1,
        help=None if bisa_1 else "Hak akses dibatasi: hanya Owner dan Manager yang dapat mengubah data operasional.",
        width="stretch",
    ):
        st.session_state.step = 1
        st.rerun()
with s2:
    bisa_2 = 2 in allowed_steps
    if st.button(
        "2. Dashboard Hasil & Analitik" if bisa_2 else "🔒 2. Dashboard Hasil",
        type="primary" if st.session_state.step == 2 else "secondary",
        disabled=not bisa_2,
        width="stretch",
    ):
        st.session_state.step = 2
        st.rerun()
with s3:
    bisa_3 = 3 in allowed_steps
    if st.button(
        "3. Laporan & Verifikasi" if bisa_3 else "🔒 3. Laporan & Verifikasi (Owner / Manager)",
        type="primary" if st.session_state.step == 3 else "secondary",
        disabled=not bisa_3,
        help=None if bisa_3 else "Hak akses dibatasi: hanya Owner dan Manager yang dapat mengakses verifikasi & ekspor laporan.",
        width="stretch",
    ):
        st.session_state.step = 3
        st.rerun()

st.markdown("<div style='height: 10px'></div>", unsafe_allow_html=True)


# ==============================================================================
# LANGKAH 1: MANAJEMEN KATALOG MULTI-MENU & DATA USAHA (CRUD + SIMPAN JSON)
# ==============================================================================

if st.session_state.step == 1:
    st.markdown(
        """
        <div class="lux-card">
            <div class="lux-title">Langkah 1 — Katalog Produk & Parameter Operasional</div>
            <div class="lux-desc">Kelola katalog produk, perbarui data penjualan historis, serta sesuaikan struktur biaya operasional sebelum memproses analisis.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    daftar_menu = list(st.session_state.db["menus"].keys())

    with st.container(border=True):
        m_col1, m_col2, m_col3, m_col4 = st.columns([2.1, 1.05, 0.95, 0.95])
        with m_col1:
            pilihan_menu = st.selectbox(
                "Pilih Produk dari Katalog",
                options=daftar_menu,
                key="select_katalog_step1",
            )
            if pilihan_menu != st.session_state.db["menu_aktif"]:
                st.session_state.db["menu_aktif"] = pilihan_menu
                simpan_database(st.session_state.db)
                st.session_state.pending_menu = pilihan_menu
                st.rerun()

        with m_col2:
            st.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
            with st.popover("➕ Tambah Produk", width="stretch"):
                st.markdown("**Tambah Varian Produk Baru**")
                nm_baru = st.text_input("Nama Produk Baru", placeholder="Contoh: Es Kopi Pandan", key="pop_nm_baru")
                hpp_baru = st.number_input("HPP Awal (Rp)", 1000, 100000, 9500, 500, key="pop_hpp_baru")
                tetap_baru = st.number_input("Biaya Tetap/Hari (Rp)", 10000, 10000000, 400000, 25000, key="pop_tetap_baru")
                if st.button("Simpan Produk Baru", type="primary", width="stretch", key="btn_simpan_menu_baru"):
                    nm_clean = nm_baru.strip()
                    if not nm_clean:
                        st.error("Nama produk tidak boleh kosong.")
                    elif nm_clean in st.session_state.db["menus"]:
                        st.error(f"Produk '{nm_clean}' sudah tersedia di katalog.")
                    else:
                        p_start = max(12000, int(hpp_baru * 1.6 // 1000) * 1000)
                        data_template = [
                            {"Harga Jual (Rp)": p_start + i * 2000, "Penjualan Harian (Gelas)": float(max(25, 145 - i * 16 - i * i))}
                            for i in range(7)
                        ]
                        st.session_state.db["menus"][nm_clean] = {
                            "hpp_rp": int(hpp_baru),
                            "biaya_tetap_rp": int(tetap_baru),
                            "harga_target_rp": p_start + 6000,
                            "x0_rp": p_start + 4000,
                            "data": data_template,
                        }
                        st.session_state.db["menu_aktif"] = nm_clean
                        simpan_database(st.session_state.db)
                        st.session_state.pending_menu = nm_clean
                        st.rerun()

        with m_col3:
            st.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
            if st.button("💾 Simpan", type="secondary", width="stretch", help="Simpan perubahan data produk"):
                df_c = st.session_state.df_active.copy()
                df_c["Harga Jual (Rp)"] = pd.to_numeric(df_c["Harga Jual (Rp)"], errors="coerce")
                df_c["Penjualan Harian (Gelas)"] = pd.to_numeric(df_c["Penjualan Harian (Gelas)"], errors="coerce")
                df_v = df_c.dropna().drop_duplicates(subset=["Harga Jual (Rp)"])
                if len(df_v) < 4:
                    st.error("Gagal simpan: minimal harus ada 4 baris data harga unik.")
                else:
                    nama_tersimpan = _simpan_state_aktif_ke_db()
                    st.session_state.pending_menu = nama_tersimpan
                    st.toast(f"Data '{nama_tersimpan}' tersimpan permanen!", icon="✅")
                    st.rerun()

        with m_col4:
            st.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
            with st.popover("🗑️ Hapus", width="stretch"):
                st.markdown("**Opsi Penghapusan**")

                # 1. Hapus 1 baris tertentu dari data historis
                df_h = st.session_state.df_active.copy()
                df_h["Harga Jual (Rp)"] = pd.to_numeric(df_h["Harga Jual (Rp)"], errors="coerce")
                df_h["Penjualan Harian (Gelas)"] = pd.to_numeric(df_h["Penjualan Harian (Gelas)"], errors="coerce")
                df_h_val = df_h.dropna().reset_index(drop=True)

                if len(df_h_val) > 0:
                    opsi_h = [
                        f"Rp{int(r['Harga Jual (Rp)']):,} ({r['Penjualan Harian (Gelas)']:.0f} gls)".replace(",", ".")
                        for _, r in df_h_val.iterrows()
                    ]
                    idx_h = st.selectbox(
                        "Hapus 1 baris data historis:",
                        options=list(range(len(opsi_h))),
                        format_func=lambda i: opsi_h[i],
                        key="pop_pilih_baris_hapus",
                    )
                    if st.button("Hapus Baris Terpilih", type="secondary", width="stretch", key="btn_pop_hapus_baris"):
                        df_sisa = df_h_val.drop(index=idx_h).reset_index(drop=True)
                        st.session_state.df_base = df_sisa.copy()
                        st.session_state.df_active = df_sisa.copy()
                        st.session_state.editor_ver += 1
                        if len(df_sisa) >= 4:
                            _simpan_state_aktif_ke_db()
                        st.toast("1 baris data historis dihapus.", icon="✂️")
                        st.rerun()
                else:
                    st.caption("Tabel data historis sudah kosong.")

                st.divider()

                # 2. Bersihkan seluruh layar (profil + tabel data historis)
                st.caption("Kosongkan profil & seluruh data historis untuk mulai input dari awal:")
                if st.button("Bersihkan Layar & Profil", type="secondary", width="stretch", key="btn_pop_clear_layar"):
                    st.session_state.pending_clear = True
                    st.rerun()

                st.divider()

                # 3. Hapus produk permanen dari katalog (Khusus Owner)
                nama_target_hapus = st.session_state.db["menu_aktif"]
                if not can_delete_product:
                    st.caption("🔒 Hapus produk permanen hanya tersedia untuk Owner.")
                elif len(daftar_menu) <= 1:
                    st.caption("Minimal harus tersisa 1 produk di katalog.")
                else:
                    st.caption(f"Hapus permanen **{nama_target_hapus}** dari katalog:")
                    if st.button("Hapus Produk Permanen", type="primary", width="stretch", key="btn_konfirmasi_hapus_produk"):
                        st.session_state.db["menus"].pop(nama_target_hapus, None)
                        pengganti = next(iter(st.session_state.db["menus"].keys()))
                        st.session_state.db["menu_aktif"] = pengganti
                        simpan_database(st.session_state.db)
                        st.session_state.pending_menu = pengganti
                        st.toast(f"'{nama_target_hapus}' dihapus dari katalog.", icon="🗑️")
                        st.rerun()

    # Area Input Data Historis + Parameter Biaya & Stok
    with st.container(border=True):
        col_left, col_right = st.columns([1.15, 1.0], gap="large")

        with col_left:
            judul_tbl = cfg["nama_menu"] if cfg["nama_menu"] else "Input Baru"
            st.markdown(f"##### Rekap Penjualan Historis (3 Bulan Terakhir) — {judul_tbl}")
            st.caption("Rata-rata penjualan harian (gelas/hari) per tingkat harga. Klik sel untuk mengubah atau menambah data.")
            df_edit = st.data_editor(
                st.session_state.df_base,
                num_rows="dynamic",
                width="stretch",
                height=340,
                key=f"editor_data_usaha_{st.session_state.editor_ver}",
            )
            st.session_state.df_active = df_edit.copy()

        with col_right:
            st.markdown("##### Profil Produk & Struktur Biaya")
            r1a, r1b = st.columns(2)
            in_kedai = r1a.text_input("Nama Unit Usaha", placeholder="Contoh: Kedai Kopi Nusantara", key="w_kedai")
            in_menu = r1b.text_input("Nama Produk Aktif", placeholder="Contoh: Kopi Susu Gula Aren", key="w_menu")

            r2a, r2b = st.columns(2)
            in_hpp = r2a.number_input("HPP / Gelas (Rp)", min_value=0, max_value=100000, step=500, key="w_hpp")
            in_tetap = r2b.number_input("Biaya Tetap / Hari (Rp)", min_value=0, max_value=10000000, step=25000, key="w_tetap")

            st.markdown("##### Skenario Prediksi & Kapasitas Stok")
            r3a, r3b = st.columns(2)
            in_target = r3a.number_input("Harga Target Prediksi (Rp)", min_value=0, max_value=150000, step=500, key="w_target")
            in_hari = r3b.number_input("Periode Proyeksi (Hari)", min_value=7, max_value=90, step=1, key="w_hari")

            r4a, r4b, r4c = st.columns(3)
            in_susu = r4a.number_input("Susu (ml)", min_value=0.0, max_value=100000.0, step=300.0, key="w_susu")
            in_kopi = r4b.number_input("Kopi (g)", min_value=0.0, max_value=50000.0, step=30.0, key="w_kopi")
            in_sirup = r4c.number_input("Sirup (ml)", min_value=0.0, max_value=50000.0, step=50.0, key="w_sirup")

        with st.expander("Pengaturan Lanjutan (Presisi Numerik & Resolusi Pias Integrasi)"):
            a1, a2, a3 = st.columns(3)
            in_tol = a1.select_slider(
                "Toleransi Konvergensi (tol)",
                options=[1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10],
                format_func=lambda v: f"{v:.0e}",
                key="w_tol",
            )
            in_x0 = a2.number_input("Inisialisasi Newton-Raphson (Rp)", min_value=0, max_value=100000, step=500, key="w_x0")
            in_n = a3.number_input("Jumlah Pias Genap (n)", min_value=2, max_value=200, step=2, key="w_n")

        # Sinkronisasi live ke cfg dari state widget tetap
        st.session_state.cfg.update(
            {
                "nama_kedai": in_kedai.strip(),
                "nama_menu": in_menu.strip(),
                "hpp_rp": int(in_hpp),
                "biaya_tetap_rp": int(in_tetap),
                "harga_target_rp": int(in_target),
                "stok_susu": float(in_susu),
                "stok_kopi": float(in_kopi),
                "stok_sirup": float(in_sirup),
                "periode_hari": int(in_hari),
                "n_pias": int(in_n) if int(in_n) % 2 == 0 else int(in_n) + 1,
                "tol": in_tol,
                "x0_rp": int(in_x0),
            }
        )

        # Validasi cepat & pratinjau live
        df_cek = st.session_state.df_active.copy()
        df_cek["Harga Jual (Rp)"] = pd.to_numeric(df_cek["Harga Jual (Rp)"], errors="coerce")
        df_cek["Penjualan Harian (Gelas)"] = pd.to_numeric(df_cek["Penjualan Harian (Gelas)"], errors="coerce")
        df_valid = df_cek.dropna()
        data_ok = (
            bool(in_menu.strip())
            and int(in_hpp) > 0
            and len(df_valid) >= 4
            and len(df_valid["Harga Jual (Rp)"].unique()) >= 4
            and int(in_n) % 2 == 0
        )

        if len(df_valid) == 0 and not in_menu.strip():
            st.info("Layar bersih. Silakan isi profil produk, biaya, dan minimal 4 baris data historis (atau pilih produk lain di katalog atas).")
        elif not in_menu.strip():
            st.warning("Silakan isi Nama Produk Aktif terlebih dahulu.")
        elif int(in_hpp) <= 0:
            st.warning("Silakan isi nilai HPP / Gelas (Rp) lebih dari 0.")
        elif len(df_valid) < 4:
            st.warning(f"Baru terisi {len(df_valid)} baris data historis — minimal diperlukan 4 baris agar regresi & interpolasi valid.")
        elif len(df_valid["Harga Jual (Rp)"].unique()) < 4:
            st.error("Terdapat nilai Harga Jual (Rp) duplikat — pastikan minimal 4 harga berbeda.")
        elif int(in_n) % 2 != 0:
            st.error("Jumlah pias n pada integrasi Simpson 1/3 wajib bilangan genap.")
        else:
            tot_gelas_v = float(df_valid["Penjualan Harian (Gelas)"].sum())
            prev_res = jalankan_mesin_numerik()
            teks_p_opt = format_rp(prev_res["p_opt"]) if prev_res["optimasi_ok"] else "-"
            teks_laba = format_rp(prev_res["laba_opt"]) if prev_res["optimasi_ok"] else "-"
            teks_omzet = format_rp(prev_res["res_simp"]["hasil"])
            sg = prev_res["sol_gauss"]
            teks_spl = f"{sg[0]:.0f} / {sg[1]:.0f} / {sg[2]:.0f} gls"
            st.markdown(
                f"""
                <div class="live-strip">
                    <div class="live-group">
                        <div class="live-status"><span class="live-dot"></span>{len(df_valid)} Baris • {tot_gelas_v:.0f} Gls</div>
                        <div class="live-stat">
                            <span class="live-k">Laba Maks / Hari</span>
                            <span class="live-v">{teks_laba}</span>
                        </div>
                        <div class="live-stat">
                            <span class="live-k">Omzet ({int(prev_res['T'])} Hari)</span>
                            <span class="live-v">{teks_omzet}</span>
                        </div>
                        <div class="live-stat">
                            <span class="live-k">Alokasi 3 Menu</span>
                            <span class="live-v">{teks_spl}</span>
                        </div>
                    </div>
                    <div class="live-opt-pill">
                        <div class="live-opt-k">Harga Optimal (p*)</div>
                        <div class="live-opt-v">{teks_p_opt}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 6px'></div>", unsafe_allow_html=True)
        if st.button(
            "Simpan & Lihat Rekomendasi Bisnis  →",
            type="primary",
            width="stretch",
            disabled=not data_ok,
        ):
            nama_tersimpan = _simpan_state_aktif_ke_db()
            st.session_state.pending_menu = nama_tersimpan
            st.session_state.step = 2
            st.rerun()

    with st.expander("Impor / Ekspor CSV & Reset Katalog Default"):
        u1, u2, u3 = st.columns([2.0, 1.0, 1.0])
        with u1:
            f_csv = st.file_uploader("Unggah file CSV ke menu aktif (Kolom: Harga Jual (Rp), Penjualan Harian (Gelas))", type=["csv"])
            if f_csv is not None:
                try:
                    raw = pd.read_csv(f_csv)
                    parsed = pd.DataFrame(
                        {
                            "Harga Jual (Rp)": pd.to_numeric(raw.iloc[:, 0], errors="coerce"),
                            "Penjualan Harian (Gelas)": pd.to_numeric(raw.iloc[:, 1], errors="coerce"),
                        }
                    ).dropna()
                    if len(parsed) >= 4:
                        st.session_state.df_base = parsed.sort_values("Harga Jual (Rp)").reset_index(drop=True)
                        st.session_state.df_active = st.session_state.df_base.copy()
                        _simpan_state_aktif_ke_db()
                        st.session_state.editor_ver += 1
                        st.success(f"Dataset CSV termuat & tersimpan ({len(parsed)} baris).")
                        st.rerun()
                    else:
                        st.warning("CSV minimal harus memiliki 4 baris angka valid.")
                except Exception as err:
                    st.error(f"Gagal membaca CSV: {err}")
        with u2:
            st.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
            st.download_button(
                "Unduh Data Menu (CSV)",
                data=st.session_state.df_active.to_csv(index=False).encode("utf-8"),
                file_name=f"data_{cfg['nama_menu'].lower().replace(' ', '_')}.csv",
                mime="text/csv",
                width="stretch",
            )
        with u3:
            st.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
            if st.button(
                "Reset Katalog Default" if can_reset_catalog else "🔒 Reset (Khusus Owner)",
                width="stretch",
                disabled=not can_reset_catalog,
                help="Kembalikan seluruh 6 produk bawaan" if can_reset_catalog else "Hanya Owner yang dapat mereset katalog.",
            ):
                st.session_state.db = buat_database_default()
                simpan_database(st.session_state.db)
                st.session_state.pending_menu = "Kopi Susu Gula Aren"
                st.rerun()


# ==============================================================================
# LANGKAH 2: DASHBOARD HASIL & ANALITIK (MULTI-MENU READY)
# ==============================================================================

elif st.session_state.step == 2:
    # Pemilih menu cepat di Langkah 2 (agar Owner & QA juga bisa pantau semua menu secara read-only!)
    daftar_menu_s2 = list(st.session_state.db["menus"].keys())
    if len(daftar_menu_s2) > 1:
        sw1, sw2 = st.columns([2.4, 1.0])
        with sw1:
            st.caption("Pilih produk di sebelah kanan untuk membandingkan harga optimal, proyeksi penjualan, dan grafik analitik.")
        with sw2:
            pilih_s2 = st.selectbox(
                "Ganti Menu Analisis",
                options=daftar_menu_s2,
                label_visibility="collapsed",
                key="select_katalog_step2",
            )
            if pilih_s2 != st.session_state.db["menu_aktif"]:
                st.session_state.db["menu_aktif"] = pilih_s2
                st.session_state.pending_menu = pilih_s2
                st.rerun()

    cfg = st.session_state.cfg
    res = jalankan_mesin_numerik()

    # 4 Kartu KPI Utama
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-box kpi-amber">
                <div class="kpi-tag tag-amber">Harga Optimal (p*)</div>
                <div class="kpi-num">{format_rp(res['p_opt'])}</div>
                <div class="kpi-foot">Rekomendasi katalog: {format_rp(round(res['p_opt']))}/gelas</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-box kpi-mint">
                <div class="kpi-tag tag-mint">Laba Bersih Maksimum</div>
                <div class="kpi-num">{format_rp(res['laba_opt'])}</div>
                <div class="kpi-foot">Per hari • ≈ {format_rp(res['laba_opt'] * res['T'])} / {int(res['T'])} hari</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-box kpi-indigo">
                <div class="kpi-tag tag-indigo">Prediksi di {format_rp(res['p_target'])}</div>
                <div class="kpi-num">{res['q_target_kuad']:.1f} gelas</div>
                <div class="kpi-foot">Lagrange: {res['q_target_lag']:.1f} gls • R² = {res['metrik_kuad']['r2']:.4f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-box kpi-coral">
                <div class="kpi-tag tag-coral">Proyeksi Omzet {int(res['T'])} Hari</div>
                <div class="kpi-num">{format_rp(res['res_simp']['hasil'])}</div>
                <div class="kpi-foot">Simpson 1/3 (n={res['n_pias']}) • Galat {res['g_simp']['galat_persen']:.5f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 14px'></div>", unsafe_allow_html=True)

    # Hero Spotlight + Grafik Utama Laba Optimal (dengan Simulasi Posisi Harga Real-Time)
    sp1, sp2 = st.columns([1.12, 1.48], gap="large")
    raw_min = min(float(min(res["x_ribu"])) - 4.0, res["p_opt"] - 5.0, res["p_target"] - 2.0)
    raw_max = max(float(max(res["x_ribu"])) + 5.0, res["p_opt"] + 5.0, res["p_target"] + 2.0)
    p_sim_min = max(1000, int(raw_min * 1000 // 500) * 500)
    p_sim_max = max(p_sim_min + 2000, int(np.ceil(raw_max * 1000 / 500.0)) * 500)
    p_sim_def = int(round(min(max(cfg["harga_target_rp"], p_sim_min), p_sim_max) / 500.0) * 500)

    with sp2:
        with st.container(border=True):
            if res["optimasi_ok"]:
                p_sim_rp = st.slider(
                    "Simulasi Posisi Harga Jual pada Kurva (Rp)",
                    min_value=p_sim_min,
                    max_value=p_sim_max,
                    value=p_sim_def,
                    step=500,
                    key=f"slider_sim_{cfg['nama_menu']}_{st.session_state.slider_ver}",
                )
                p_sim = p_sim_rp / 1000.0
                laba_sim = float(res["f_laba"](p_sim))
                selisih_sim = res["laba_opt"] - laba_sim

                rentang = (
                    max(1.0, min(float(min(res["x_ribu"])) - 2.0, res["p_opt"] - 5.0)),
                    max(float(max(res["x_ribu"])) + 2.0, res["p_opt"] + 5.0),
                )
                fig_hero = plot_optimasi_laba(
                    res["f_laba"],
                    res["p_opt"],
                    res["laba_opt"],
                    rentang,
                    f"Kurva Laba Harian & Simulasi Harga — {cfg['nama_menu']}",
                    return_fig=True,
                    p_target=p_sim,
                )
                st.pyplot(fig_hero, width="stretch")
                plt.close(fig_hero)

                if laba_sim < 0:
                    st.error(
                        f"Zona Rugi: Pada harga {format_rp(p_sim)}, estimasi laba menjadi {format_rp(laba_sim)}/hari "
                        f"(melewati titik impas BEP, selisih -{format_rp(selisih_sim)} dari titik optimal)."
                    )
                elif abs(p_sim - res["p_opt"]) <= 0.5:
                    st.success(
                        f"Titik Optimal: Harga {format_rp(p_sim)} berada di puncak margin dengan laba "
                        f"{format_rp(laba_sim)}/hari."
                    )
                elif p_sim < res["p_opt"]:
                    st.info(
                        f"Di Bawah Optimal (Terlalu Murah): Laba {format_rp(laba_sim)}/hari "
                        f"(potensi laba hilang {format_rp(selisih_sim)}/hari dibanding harga optimal {format_rp(res['p_opt'])})."
                    )
                else:
                    st.warning(
                        f"Di Atas Optimal (Terlalu Mahal): Volume penjualan turun sehingga laba menjadi {format_rp(laba_sim)}/hari "
                        f"(potensi laba hilang {format_rp(selisih_sim)}/hari dibanding harga optimal {format_rp(res['p_opt'])})."
                    )
            else:
                p_sim, laba_sim, selisih_sim = res["p_target"], 0.0, 0.0
                st.error(res["err_opt"])

    with sp1:
        st.markdown(
            f"""
            <div class="spotlight">
                <div class="spotlight-label">Executive Recommendation • {cfg['nama_menu']}</div>
                <h3>Tetapkan Harga {format_rp(round(res['p_opt']))} untuk Margin Optimal</h3>
                <p>Berdasarkan pemodelan kurva permintaan kuadratik dan optimasi laba marginal π'(p) = 0,
                titik keseimbangan paling menguntungkan tercapai pada <b>{format_rp(res['p_opt'])}/gelas</b>.</p>
                <div class="bullet-row"><span class="bullet-k">Volume Optimal</span><span class="bullet-v">{res['q_opt']:.1f} gelas/hari</span></div>
                <div class="bullet-row"><span class="bullet-k">Omzet Harian</span><span class="bullet-v">{format_rp(res['omzet_opt'])}/hari</span></div>
                <div class="bullet-row"><span class="bullet-k">Laba Simulasi ({format_rp(p_sim)})</span><span class="bullet-v">{format_rp(laba_sim)}/hari</span></div>
                <div class="bullet-row"><span class="bullet-k">Selisih vs Optimal</span><span class="bullet-v">-{format_rp(abs(selisih_sim))}/hari</span></div>
                <div class="bullet-row"><span class="bullet-k">Alokasi 3 Menu</span><span class="bullet-v">{res['sol_gauss'][0]:.0f} / {res['sol_gauss'][1]:.0f} / {res['sol_gauss'][2]:.0f} gls</span></div>
                <div class="bullet-row"><span class="bullet-k">Konvergensi Akar</span><span class="bullet-v">{res['res_nr']['iterasi'] if res['optimasi_ok'] else '-'} iter (NR) • {res['res_bis']['iterasi'] if res['optimasi_ok'] else '-'} (Bis)</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 10px'></div>", unsafe_allow_html=True)

    # Switcher 4 Pilar Analitik
    st.markdown("#### Eksplorasi Rincian Metode Numerik")
    pilar = st.segmented_control(
        "Pilih Fokus Analisis",
        options=[
            "Permintaan & Prediksi",
            "Optimasi Harga & Konvergensi",
            "Kapasitas 3 Menu (SPL)",
            "Proyeksi Pendapatan (Integrasi)",
        ],
        default="Permintaan & Prediksi",
        label_visibility="collapsed",
    )

    with st.container(border=True):
        if pilar == "Permintaan & Prediksi" or pilar is None:
            b2, b1, b0 = res["res_kuad"]["koefisien"]
            tanda_b1 = "+" if b1 >= 0 else "−"
            tanda_b0 = "+" if b0 >= 0 else "−"
            persamaan_str = f"Q(p) = {b2:.4f}p² {tanda_b1} {abs(b1):.4f}p {tanda_b0} {abs(b0):.2f}"
            st.markdown(
                f"""
                <div class="live-strip" style="margin-top:0; margin-bottom:0.9rem; border-left-color:#3B82F6;">
                    <div class="live-group">
                        <div class="live-stat" style="border-left:none; padding-left:0;">
                            <span class="live-k">Model Kuadratik ({cfg['nama_menu']})</span>
                            <span class="live-v">{persamaan_str}</span>
                        </div>
                        <div class="live-stat">
                            <span class="live-k">Akurasi Model</span>
                            <span class="live-v">R² = {res['metrik_kuad']['r2']:.4f} &nbsp;•&nbsp; RMSE = {res['metrik_kuad']['rmse']:.2f} gls</span>
                        </div>
                        <div class="live-stat">
                            <span class="live-k">Prediksi di {format_rp(res['p_target'])}</span>
                            <span class="live-v">Kuadratik {res['q_target_kuad']:.1f} gls &nbsp;•&nbsp; Linear {res['q_target_lin']:.1f} gls</span>
                        </div>
                    </div>
                    <div class="live-opt-pill" style="background:linear-gradient(135deg,#EEF2FF 0%,#E0E7FF 100%); border-color:#818CF8;">
                        <div class="live-opt-k" style="color:#3730A3;">Estimasi Lagrange</div>
                        <div class="live-opt-v" style="color:#1E1B4B;">{res['q_target_lag']:.1f} gelas/hari</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if res["is_ekstrapolasi"]:
                st.warning(
                    f"Peringatan Ekstrapolasi: Harga target {format_rp(res['p_target'])} berada di luar rentang "
                    f"simpul historis ({format_rp(float(np.min(res['p_simpul'])))} – {format_rp(float(np.max(res['p_simpul'])))}). "
                    f"Estimasi Interpolasi Lagrange di luar rentang data berisiko mengalami osilasi polinomial."
                )

            c1, c2 = st.columns(2)
            xg = np.linspace(
                min(float(min(res["x_ribu"])), res["p_target"]),
                max(float(max(res["x_ribu"])), res["p_target"]),
                250,
            )
            with c1:
                f1 = plot_perbandingan_regresi(
                    res["x_ribu"], res["y_gelas"], xg,
                    res["res_lin"]["model"](xg), res["res_lin"]["r2"],
                    res["res_kuad"]["model"](xg), res["res_kuad"]["r2"],
                    f"Regresi Linear vs Kuadratik — {cfg['nama_menu']}",
                    titik_prediksi=(res["p_target"], res["q_target_kuad"]),
                    return_fig=True,
                )
                st.pyplot(f1, width="stretch")
                tombol_unduh_grafik(f1, "1_grafik_regresi_penjualan.png", "Unduh Grafik Regresi")
                plt.close(f1)
            with c2:
                xgl = np.linspace(res["p_simpul"][0], res["p_simpul"][-1], 250)
                ygl = interpolasi_lagrange(res["p_simpul"], res["q_simpul"], xgl)
                f2 = plot_kurva_data(
                    res["p_simpul"], res["q_simpul"], xgl, ygl,
                    f"Interpolasi Lagrange (Derajat {len(res['p_simpul']) - 1})",
                    f"Interpolasi Lagrange — {cfg['nama_menu']}",
                    xlabel="Harga Jual per Gelas (Ribu Rp)",
                    ylabel="Penjualan Harian (Gelas)",
                    titik_estimasi=None if res["is_ekstrapolasi"] else ([res["p_target"]], [res["q_target_lag"]]),
                    label_estimasi=f"Target ({res['q_target_lag']:.1f} gls)",
                    return_fig=True,
                )
                st.pyplot(f2, width="stretch")
                tombol_unduh_grafik(f2, "2_grafik_interpolasi_lagrange.png", "Unduh Grafik Interpolasi")
                plt.close(f2)

        elif pilar == "Optimasi Harga & Konvergensi":
            if res["optimasi_ok"]:
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Metode": ["Bisection", "Newton-Raphson"],
                            "Akar Optimal (Rp)": [format_rp(res["res_bis"]["akar"]), format_rp(res["res_nr"]["akar"])],
                            "Iterasi": [res["res_bis"]["iterasi"], res["res_nr"]["iterasi"]],
                            "Galat Mutlak": [f"{res['g_bis']['galat_mutlak']:.3e}", f"{res['g_nr']['galat_mutlak']:.3e}"],
                            "Galat Relatif": [f"{res['g_bis']['galat_persen']:.6f}%", f"{res['g_nr']['galat_persen']:.6f}%"],
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )
                c1, c2 = st.columns(2)
                with c1:
                    rentang_ak_s2 = (
                        max(1.0, min(float(min(res["x_ribu"])), res["p_opt"] - 3.0)),
                        max(float(max(res["x_ribu"])), res["p_opt"] + 3.0),
                    )
                    f3a = plot_akar_fungsi(
                        res["f_marginal"], res["p_opt"],
                        rentang_ak_s2,
                        f"Akar Laba Marginal π'(p) = 0 — {cfg['nama_menu']}",
                        xlabel="Harga Jual (Ribu Rp)",
                        ylabel="Laba Marginal π'(p)",
                        label_fungsi="π'(p)",
                        return_fig=True,
                    )
                    st.pyplot(f3a, width="stretch")
                    tombol_unduh_grafik(f3a, "3a_grafik_akar_laba_marginal.png", "Unduh Grafik Akar π'(p)")
                    plt.close(f3a)
                with c2:
                    f3c = plot_konvergensi(
                        res["res_bis"]["riwayat"], res["res_nr"]["riwayat"], res["p_eksak"],
                        "Kecepatan Konvergensi: Bisection vs Newton-Raphson",
                        return_fig=True,
                    )
                    st.pyplot(f3c, width="stretch")
                    tombol_unduh_grafik(f3c, "3c_grafik_konvergensi_akar.png", "Unduh Grafik Konvergensi")
                    plt.close(f3c)

                with st.expander("Lihat Tabel Jejak Iterasi Newton-Raphson"):
                    df_it = pd.DataFrame(
                        res["res_nr"]["riwayat"],
                        columns=["Iterasi", "x_k", "f(x_k)", "f'(x_k)", "x_(k+1)", "Galat Perkiraan"],
                    )
                    df_it["Iterasi"] = df_it["Iterasi"].astype(int)
                    st.dataframe(df_it, width="stretch", hide_index=True)
            else:
                st.error(res["err_opt"])

        elif pilar == "Kapasitas 3 Menu (SPL)":
            c1, c2 = st.columns([1.0, 1.3], gap="large")
            with c1:
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Produk / SKU": ["Americano (x1)", "Kopi Susu Gula Aren (x2)", "Caramel Latte (x3)"],
                            "Eliminasi Gauss": np.round(res["sol_gauss"], 2),
                            "Referensi NumPy": np.round(res["eval_spl"]["solusi_numpy"], 2),
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )
                m1, m2 = st.columns(2)
                m1.metric("Residual ||Ax - b||₂", f"{res['eval_spl']['residual_norm']:.2e}")
                m2.metric("Selisih vs NumPy", f"{res['eval_spl']['galat_vs_numpy']:.2e}")
                st.caption("Partial Pivoting otomatis menukar baris pivot nol (`A[0,0]=0`) untuk stabilitas matriks.")
            with c2:
                f5 = plot_alokasi_menu(
                    ["Americano", "Kopi Susu\nGula Aren", "Caramel Latte"],
                    np.maximum(res["sol_gauss"], 0),
                    "Alokasi Produksi Harian 3 Produk (Eliminasi Gauss)",
                    return_fig=True,
                )
                st.pyplot(f5, width="stretch")
                tombol_unduh_grafik(f5, "5_grafik_alokasi_menu_spl.png", "Unduh Grafik Alokasi Menu")
                plt.close(f5)

        elif pilar == "Proyeksi Pendapatan (Integrasi)":
            daftar_n = sorted(set([10, 30, 60, 120, res["n_pias"]]))
            rows_i, gt_arr, gs_arr = [], [], []
            for nv in daftar_n:
                rt = trapezoidal(res["f_omzet"], 0.0, res["T"], nv)
                rs = simpson_13(res["f_omzet"], 0.0, res["T"], nv)
                gt = hitung_galat(res["eksak_int"], rt["hasil"])
                gs = hitung_galat(res["eksak_int"], rs["hasil"])
                gt_arr.append(gt["galat_mutlak"])
                gs_arr.append(gs["galat_mutlak"])
                rows_i.append(
                    {
                        "Pias (n)": nv,
                        "Langkah (h)": round(rt["h"], 3),
                        "Trapezoidal": format_rp(rt["hasil"]),
                        "Galat Trap.": f"{gt['galat_mutlak']:.2e}",
                        "Simpson 1/3": format_rp(rs["hasil"]),
                        "Galat Simp.": f"{gs['galat_mutlak']:.2e}",
                    }
                )
            st.dataframe(pd.DataFrame(rows_i), width="stretch", hide_index=True)

            c1, c2 = st.columns(2)
            with c1:
                f4a = plot_area_integral(
                    res["f_omzet"], 0.0, res["T"], res["res_trap"]["x"], res["res_trap"]["y"],
                    f"Area Pendapatan ({int(res['T'])} Hari, n={res['n_pias']})",
                    xlabel="Hari ke-t", ylabel="Laju Omzet R(t) (Ribu Rp)",
                    label_fungsi="Laju Pendapatan R(t)", return_fig=True,
                )
                st.pyplot(f4a, width="stretch")
                tombol_unduh_grafik(f4a, "4a_grafik_integrasi_pendapatan.png", "Unduh Grafik Area Integral")
                plt.close(f4a)
            with c2:
                f4b = plot_galat_integral(
                    daftar_n, gt_arr, gs_arr,
                    "Penurunan Galat: Trapezoidal O(h²) vs Simpson 1/3 O(h⁴)",
                    return_fig=True,
                )
                st.pyplot(f4b, width="stretch")
                tombol_unduh_grafik(f4b, "4b_grafik_galat_integrasi.png", "Unduh Grafik Galat Integral")
                plt.close(f4b)

    st.markdown("<div style='height: 10px'></div>", unsafe_allow_html=True)
    nav1, _, nav2 = st.columns([1.05, 1.9, 1.25])
    with nav1:
        bisa_edit = 1 in allowed_steps
        if st.button(
            "← Katalog Produk & Data" if bisa_edit else "🔒 Kelola Data (Owner / Manager)",
            type="secondary",
            disabled=not bisa_edit,
            width="stretch",
        ):
            st.session_state.step = 1
            st.rerun()
    with nav2:
        bisa_qa = 3 in allowed_steps
        if st.button(
            "Lanjut ke Laporan & Verifikasi  →" if bisa_qa else "🔒 Laporan & Verifikasi (Owner / Manager)",
            type="primary" if bisa_qa else "secondary",
            disabled=not bisa_qa,
            width="stretch",
        ):
            st.session_state.step = 3
            st.rerun()


# ==============================================================================
# LANGKAH 3: VERIFIKASI AKURASI, PENGUJIAN KASUS BATAS & EKSPOR LAPORAN
# ==============================================================================

elif st.session_state.step == 3:
    res = jalankan_mesin_numerik()
    hasil_qa = jalankan_daftar_uji_qa()
    lulus_qa = sum(1 for x in hasil_qa if x["lulus"])

    st.markdown(
        f"""
        <div class="lux-card">
            <div class="lux-title">Langkah 3 — Ringkasan Akurasi &amp; Laporan Eksekutif</div>
            <div class="lux-desc">Seluruh perhitungan telah melalui pemeriksaan akurasi dan proteksi sistem otomatis
            (<b>{lulus_qa}/{len(hasil_qa)} Pemeriksaan Valid</b>). Unduh laporan PDF atau paket grafik resolusi tinggi
            untuk produk aktif <b>{cfg['nama_menu']}</b> di bawah ini.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("##### Ringkasan Hasil & Tingkat Akurasi")
    df_sum = pd.DataFrame(
        {
            "Modul & Metode": [
                "Regresi Kuadratik",
                "Interpolasi Lagrange",
                "Bisection (Akar)",
                "Newton-Raphson (Akar)",
                "Eliminasi Gauss + Pivoting",
                "Integrasi Simpson 1/3",
            ],
            "Keluaran Utama": [
                f"Prediksi {res['q_target_kuad']:.1f} gelas/hari",
                f"Estimasi {res['q_target_lag']:.1f} gelas/hari" + (" (Ekstrapolasi)" if res["is_ekstrapolasi"] else ""),
                format_rp(res["res_bis"]["akar"]) if res["optimasi_ok"] else "-",
                format_rp(res["res_nr"]["akar"]) if res["optimasi_ok"] else "-",
                f"{res['sol_gauss'][0]:.0f} / {res['sol_gauss'][1]:.0f} / {res['sol_gauss'][2]:.0f} gelas",
                format_rp(res["res_simp"]["hasil"]),
            ],
            "Indikator Akurasi / Galat": [
                f"R² = {res['metrik_kuad']['r2']:.5f} | RMSE = {res['metrik_kuad']['rmse']:.2f}",
                f"Simpul = {len(res['p_simpul'])} titik",
                f"{res['res_bis']['iterasi']} iterasi | Galat {res['g_bis']['galat_mutlak']:.2e}" if res["optimasi_ok"] else "-",
                f"{res['res_nr']['iterasi']} iterasi | Galat {res['g_nr']['galat_mutlak']:.2e}" if res["optimasi_ok"] else "-",
                f"Residual ||Ax-b||₂ = {res['eval_spl']['residual_norm']:.2e}",
                f"Galat Relatif = {res['g_simp']['galat_persen']:.6f}% (n={res['n_pias']})",
            ],
        }
    )
    st.dataframe(df_sum, width="stretch", hide_index=True)

    st.markdown("<div style='height: 6px'></div>", unsafe_allow_html=True)
    st.markdown("##### Status Keandalan & Proteksi Sistem")

    label_keandalan = {
        "TC-01": (
            "Validasi Rentang Harga (Bisection)",
            "Menolak rentang harga tanpa titik optimum secara aman.",
        ),
        "TC-02": (
            "Proteksi Pembagian Nol (Newton-Raphson)",
            "Mencegah error kalkulasi saat turunan fungsi bernilai nol.",
        ),
        "TC-03": (
            "Deteksi Kapasitas Duplikat (Eliminasi Gauss)",
            "Mendeteksi persamaan bahan baku yang tidak unik (singular).",
        ),
        "TC-04": (
            "Validasi Segmen Proyeksi (Simpson 1/3)",
            "Memastikan jumlah pias integrasi selalu bernilai genap.",
        ),
        "TC-05": (
            "Validasi Titik Harga Unik (Lagrange)",
            "Menolak data harga historis ganda pada proses interpolasi.",
        ),
        "TC-06": (
            "Kalibrasi Presisi Eksak (Toleransi 10⁻¹⁰)",
            None,
        ),
    }

    q1, q2 = st.columns(2)
    for idx, item in enumerate(hasil_qa):
        col = q1 if idx % 2 == 0 else q2
        pill = '<span class="qa-pill-ok">VALID</span>' if item["lulus"] else '<span class="qa-pill-err">PERLU CEK</span>'
        judul_ui, ket_ui = label_keandalan.get(item["kode"], (item["deskripsi"], item["detail"]))
        detail_tampil = ket_ui if (ket_ui and item["lulus"]) else item["detail"]
        with col:
            st.markdown(
                f"""
                <div class="qa-row">
                    {pill}
                    <div>
                        <div style="font-weight:700; font-size:0.86rem; color:#1C1917;">{judul_ui}</div>
                        <div style="font-size:0.8rem; color:#6B625B; margin-top:2px;">{detail_tampil}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    @st.fragment
    def _panel_uji_proteksi():
        with st.expander("🛡️ Uji Coba Proteksi Sistem"):
            st.caption(
                "Pilih salah satu metode di bawah untuk menguji langsung bagaimana sistem menangani "
                "input tidak wajar secara aman tanpa mengganggu jalannya aplikasi."
            )
            e1, e2, e3, e4 = st.columns(4)
            hasil_uji = st.session_state.get("_hasil_uji_proteksi")

            with e1:
                if st.button("Uji Bisection", width="stretch", key="btn_uji_bis"):
                    try:
                        bisection(lambda x: x ** 2 + 1.0, 1.0, 5.0)
                    except Exception as err:
                        hasil_uji = (
                            "Validasi Rentang Harga — Bisection",
                            "Rentang harga tanpa perubahan tanda berhasil ditolak dengan aman.",
                            str(err),
                        )
            with e2:
                if st.button("Uji Newton-Raphson", width="stretch", key="btn_uji_nr"):
                    try:
                        newton_raphson(lambda x: x ** 2 - 4.0, lambda x: 2.0 * x, x0=0.0)
                    except Exception as err:
                        hasil_uji = (
                            "Proteksi Pembagian Nol — Newton-Raphson",
                            "Pembagian nol saat turunan bernilai nol berhasil dicegah secara otomatis.",
                            str(err),
                        )
            with e3:
                if st.button("Uji Eliminasi Gauss", width="stretch", key="btn_uji_spl"):
                    try:
                        eliminasi_gauss([[2, 4, 6], [1, 2, 3], [0, 1, 1]], [10, 5, 2])
                    except Exception as err:
                        hasil_uji = (
                            "Deteksi Matriks Singular — Eliminasi Gauss",
                            "Persamaan bahan baku yang duplikat/singular berhasil terdeteksi sebelum gagal hitung.",
                            str(err),
                        )
            with e4:
                if st.button("Uji Simpson 1/3", width="stretch", key="btn_uji_simp"):
                    try:
                        simpson_13(lambda x: x ** 2, 0.0, 2.0, n=15)
                    except Exception as err:
                        hasil_uji = (
                            "Validasi Pias Ganjil — Simpson 1/3",
                            "Jumlah pias ganjil (n = 15) otomatis ditolak agar presisi integrasi tetap terjaga.",
                            str(err),
                        )

            if hasil_uji:
                st.session_state["_hasil_uji_proteksi"] = hasil_uji
                judul_h, ringkas_h, detail_h = hasil_uji
                st.markdown(
                    f"""
                    <div style="
                        margin-top: 0.75rem;
                        background: linear-gradient(135deg, #ECFDF5 0%, #F0FDF4 100%);
                        border: 1px solid #86EFAC;
                        border-left: 5px solid #10B981;
                        border-radius: 14px;
                        padding: 0.9rem 1.15rem;
                        display: flex;
                        align-items: center;
                        justify-content: space-between;
                        gap: 16px;
                        flex-wrap: wrap;
                    ">
                        <div style="flex: 1 1 320px;">
                            <div style="display:flex; align-items:center; gap:8px; margin-bottom:4px;">
                                <span style="background:#059669; color:#FFFFFF; font-size:0.7rem; font-weight:800; padding:0.18rem 0.6rem; border-radius:999px;">✔ PROTEKSI AKTIF</span>
                                <span style="font-weight:800; font-size:0.88rem; color:#064E3B;">{judul_h}</span>
                            </div>
                            <div style="font-size:0.83rem; color:#065F46; line-height:1.45;">{ringkas_h}</div>
                            <div style="font-size:0.77rem; color:#047857; margin-top:4px; font-style:italic;">Detail sistem: {detail_h}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    _panel_uji_proteksi()

    st.markdown("<div style='height: 14px'></div>", unsafe_allow_html=True)
    st.markdown("##### Unduh Laporan & Paket Grafik")

    _pdf_sig = hashlib.sha256(
        json.dumps({"cfg": cfg, "pembuat": usr["nama"]}, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    _cfg_snap = copy.deepcopy(cfg)
    _pembuat_snap = usr["nama"]
    if "_pdf_mem_cache" not in st.session_state:
        st.session_state["_pdf_mem_cache"] = {}
    if "_zip_mem_cache" not in st.session_state:
        st.session_state["_zip_mem_cache"] = {}
    _cache_ref = st.session_state["_pdf_mem_cache"]
    _zip_cache_ref = st.session_state["_zip_mem_cache"]

    def _buat_pdf_saat_diklik() -> bytes:
        if _pdf_sig not in _cache_ref:
            _cache_ref.clear()
            _cache_ref[_pdf_sig] = buat_laporan_pdf(res, _cfg_snap, hasil_qa, nama_pembuat=_pembuat_snap)
        return _cache_ref[_pdf_sig]

    def _buat_zip_grafik_saat_diklik() -> bytes:
        if _pdf_sig not in _zip_cache_ref:
            daftar_file = ekspor_semua_grafik_aktif(res, _cfg_snap)
            buf_zip = io.BytesIO()
            with zipfile.ZipFile(buf_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for path_png in daftar_file:
                    if os.path.exists(path_png):
                        zf.write(path_png, arcname=os.path.basename(path_png))
            _zip_cache_ref.clear()
            _zip_cache_ref[_pdf_sig] = buf_zip.getvalue()
        return _zip_cache_ref[_pdf_sig]

    slug_produk = (cfg["nama_menu"] or "Produk").lower().replace(" ", "_")
    b1, b2, b3 = st.columns([0.95, 1.25, 1.25])
    with b1:
        if st.button("← Kembali ke Dashboard", type="secondary", width="stretch"):
            st.session_state.step = 2
            st.rerun()
    with b2:
        st.download_button(
            "📄 Laporan PDF",
            data=_buat_pdf_saat_diklik,
            file_name=f"Laporan_BrewMetrics_{slug_produk}.pdf",
            mime="application/pdf",
            type="primary",
            on_click="ignore",
            width="stretch",
        )
    with b3:
        st.download_button(
            "🖼️ Unduh 8 Grafik (ZIP)",
            data=_buat_zip_grafik_saat_diklik,
            file_name=f"Grafik_BrewMetrics_{slug_produk}.zip",
            mime="application/zip",
            type="secondary",
            on_click="ignore",
            width="stretch",
        )


# ==============================================================================
# LANGKAH 4: MANAJEMEN AKUN & KARYAWAN (KHUSUS OWNER)
# ==============================================================================

elif st.session_state.step == 4 and can_manage_users:
    st.session_state.users_db = muat_users()
    users_map = st.session_state.users_db

    st.markdown(
        """
        <div class="lux-card">
            <div class="lux-title">Manajemen Akun &amp; Akses Karyawan</div>
            <div class="lux-desc">Tambahkan akun karyawan baru, atur peran, reset kata sandi, atau nonaktifkan serta hapus akses akun yang sudah tidak aktif.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Tabel Daftar Akun Terdaftar
    rows_u = []
    for uname, info in users_map.items():
        rows_u.append(
            {
                "Username": uname,
                "Nama Lengkap": info.get("nama", "-"),
                "Peran": info.get("role", "Staff"),
                "Status": "Aktif" if info.get("aktif", True) else "Nonaktif (Ditangguhkan)",
            }
        )
    st.dataframe(pd.DataFrame(rows_u), width="stretch", hide_index=True)

    st.markdown("<div style='height: 8px'></div>", unsafe_allow_html=True)
    u_left, u_right = st.columns(2, gap="large")

    # Form Tambah Karyawan Baru
    with u_left:
        with st.container(border=True):
            st.markdown("##### ➕ Tambah Karyawan Baru")
            with st.form("form_tambah_karyawan", clear_on_submit=True):
                k_nama = st.text_input("Nama Lengkap", placeholder="Contoh: Budi Santoso")
                k_user = st.text_input("Username Login", placeholder="Contoh: budi (huruf kecil, tanpa spasi)")
                k_pass = st.text_input("Password Awal", type="password", placeholder="Minimal 6 karakter")
                k_role = st.selectbox("Peran / Hak Akses", options=["Staff", "Manager", "Owner"])
                btn_add_u = st.form_submit_button("Simpan Akun Karyawan", type="primary", width="stretch")

                if btn_add_u:
                    un = k_user.strip().lower().replace(" ", "")
                    if not k_nama.strip() or not un:
                        st.error("Nama lengkap dan username wajib diisi.")
                    elif len(k_pass) < 6:
                        st.error("Password awal minimal 6 karakter.")
                    elif un in users_map:
                        st.error(f"Username '{un}' sudah digunakan.")
                    else:
                        users_map[un] = {
                            "password_hash": _hash_pw(k_pass),
                            "nama": k_nama.strip(),
                            "role": k_role,
                            "aktif": True,
                        }
                        simpan_users(users_map)
                        st.success(f"Akun '{un}' ({k_role}) berhasil ditambahkan dan langsung aktif.")
                        st.rerun()

    # Form Kelola Karyawan Eksisting (Resign / Reset Password / Nonaktifkan)
    with u_right:
        with st.container(border=True):
            st.markdown("##### ⚙️ Kelola Akun Karyawan")
            opsi_lain = [u for u in users_map.keys() if u != usr["username"]]
            if not opsi_lain:
                st.info("Belum ada akun karyawan lain selain akun Owner yang sedang aktif.")
            else:
                target_u = st.selectbox(
                    "Pilih Akun Karyawan",
                    options=opsi_lain,
                    format_func=lambda u: f"{users_map[u]['nama']} (@{u} — {users_map[u]['role']})",
                    key="select_kelola_user",
                )
                info_t = users_map[target_u]
                sedang_aktif = info_t.get("aktif", True)

                # Ubah Peran & Status Aktif/Nonaktif
                c_st1, c_st2 = st.columns(2)
                with c_st1:
                    role_baru = st.selectbox(
                        "Ubah Peran",
                        options=["Staff", "Manager", "Owner"],
                        index=["Staff", "Manager", "Owner"].index(info_t.get("role", "Staff")),
                        key="select_ubah_role_user",
                    )
                    if st.button("Simpan Peran", width="stretch", key="btn_simpan_role"):
                        users_map[target_u]["role"] = role_baru
                        simpan_users(users_map)
                        st.toast(f"Peran @{target_u} diubah menjadi {role_baru}.", icon="✅")
                        st.rerun()

                with c_st2:
                    st.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
                    lbl_toggle = "⏸️ Nonaktifkan Akun" if sedang_aktif else "▶️ Aktifkan Kembali"
                    if st.button(lbl_toggle, width="stretch", key="btn_toggle_aktif"):
                        users_map[target_u]["aktif"] = not sedang_aktif
                        simpan_users(users_map)
                        st.toast(
                            f"Akun @{target_u} {'dinonaktifkan' if sedang_aktif else 'diaktifkan kembali'}.",
                            icon="🔒" if sedang_aktif else "✅",
                        )
                        st.rerun()

                st.divider()

                # Reset Password
                pw_col1, pw_col2 = st.columns([1.6, 1.0])
                pw_baru = pw_col1.text_input("Reset Password Baru", type="password", placeholder="Min. 6 karakter", key="in_reset_pw")
                with pw_col2:
                    st.markdown("<div style='height: 28px'></div>", unsafe_allow_html=True)
                    if st.button("Reset Password", width="stretch", key="btn_reset_pw"):
                        if len(pw_baru) < 6:
                            st.error("Minimal 6 karakter.")
                        else:
                            users_map[target_u]["password_hash"] = _hash_pw(pw_baru)
                            simpan_users(users_map)
                            st.success(f"Password @{target_u} berhasil diperbarui.")

                st.divider()

                # Hapus Akun Permanen
                with st.popover("🗑️ Hapus Akun", width="stretch"):
                    st.warning(f"Cabut akses dan hapus permanen akun **{info_t['nama']}**?")
                    if st.button("Ya, Hapus Akun Permanen", type="primary", width="stretch", key="btn_hapus_akun_ok"):
                        users_map.pop(target_u, None)
                        simpan_users(users_map)
                        st.toast(f"Akun @{target_u} berhasil dihapus.", icon="🗑️")
                        st.rerun()

    st.markdown("<div style='height: 10px'></div>", unsafe_allow_html=True)
    if st.button("← Kembali ke Katalog & Dashboard", type="secondary"):
        st.session_state.step = 1
        st.rerun()
