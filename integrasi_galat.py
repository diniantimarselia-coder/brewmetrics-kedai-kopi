"""
integrasi_galat.py — Modul Integrasi Numerik & Perhitungan Galat (Anggota 3)

Menyediakan:
- Perhitungan galat mutlak, galat relatif, dan galat persen terhadap nilai eksak
- Metrik evaluasi regresi (R^2, RMSE, MAE)
- Metrik evaluasi residual sistem persamaan linear (||Ax - b||_2 vs np.linalg.solve)
- Integrasi numerik aturan Trapezoidal dan Simpson 1/3
"""

import numpy as np


def hitung_galat(nilai_eksak: float, nilai_numerik: float) -> dict:
    """Menghitung galat mutlak, galat relatif, dan galat persen terhadap nilai eksak."""
    galat_mutlak = abs(float(nilai_eksak) - float(nilai_numerik))
    galat_relatif = (
        galat_mutlak / abs(float(nilai_eksak))
        if float(nilai_eksak) != 0.0
        else np.nan
    )
    galat_persen = (
        float(galat_relatif * 100.0) if not np.isnan(galat_relatif) else np.nan
    )
    return {
        "galat_mutlak": float(galat_mutlak),
        "galat_relatif": float(galat_relatif),
        "galat_persen": galat_persen,
    }


def hitung_metrik_regresi(y_asli, y_pred) -> dict:
    """Menghitung koefisien determinasi (R^2), RMSE, dan MAE untuk model regresi."""
    y_asli = np.asarray(y_asli, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_asli.shape != y_pred.shape:
        raise ValueError("Dimensi y_asli dan y_pred harus sama.")

    residual = y_asli - y_pred
    ss_res = float(np.sum(residual ** 2))
    ss_tot = float(np.sum((y_asli - np.mean(y_asli)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot != 0.0 else 1.0
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    mae = float(np.mean(np.abs(residual)))
    return {
        "r2": float(r2),
        "rmse": rmse,
        "mae": mae,
    }


def hitung_residual_spl(A, x_solusi, b) -> dict:
    """Menghitung residual ||Ax - b||_2 dan membandingkan solusi dengan np.linalg.solve."""
    A_arr = np.asarray(A, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    x_arr = np.asarray(x_solusi, dtype=float)

    residual_vec = np.dot(A_arr, x_arr) - b_arr
    residual_norm = float(np.linalg.norm(residual_vec))
    solusi_numpy = np.linalg.solve(A_arr, b_arr)
    galat_vs_numpy = float(np.max(np.abs(x_arr - solusi_numpy)))

    return {
        "residual_norm": residual_norm,
        "solusi_numpy": solusi_numpy,
        "galat_vs_numpy": galat_vs_numpy,
    }


def trapezoidal(f, a: float, b: float, n: int) -> dict:
    """Integrasi numerik aturan Trapezoidal pada interval [a, b] dengan n pias."""
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("Jumlah pias n minimal 1 (bilangan bulat positif).")
    if b <= a:
        raise ValueError("Batas atas b harus lebih besar daripada batas bawah a.")

    x = np.linspace(float(a), float(b), int(n) + 1)
    y = np.asarray(f(x), dtype=float)
    h = (float(b) - float(a)) / int(n)
    hasil = (h / 2.0) * (y[0] + 2.0 * np.sum(y[1:-1]) + y[-1])
    return {
        "hasil": float(hasil),
        "x": x,
        "y": y,
        "n": int(n),
        "h": float(h),
    }


def simpson_13(f, a: float, b: float, n: int) -> dict:
    """Integrasi numerik aturan Simpson 1/3 pada interval [a, b] dengan n genap >= 2."""
    if not isinstance(n, (int, np.integer)) or n < 2 or n % 2 != 0:
        raise ValueError("Jumlah pias n pada Simpson 1/3 harus genap dan >= 2.")
    if b <= a:
        raise ValueError("Batas atas b harus lebih besar daripada batas bawah a.")

    x = np.linspace(float(a), float(b), int(n) + 1)
    y = np.asarray(f(x), dtype=float)
    h = (float(b) - float(a)) / int(n)
    hasil = (h / 3.0) * (
        y[0]
        + 4.0 * np.sum(y[1:-1:2])
        + 2.0 * np.sum(y[2:-2:2])
        + y[-1]
    )
    return {
        "hasil": float(hasil),
        "x": x,
        "y": y,
        "n": int(n),
        "h": float(h),
    }
