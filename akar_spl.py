"""
akar_spl.py — Modul Akar Persamaan Non-Linear & Sistem Persamaan Linear (Anggota 1)

Menyediakan:
- Metode Bisection (Bagi Dua)
- Metode Newton-Raphson
- Eliminasi Gauss dengan Partial Pivoting (NumPy)
"""

import numpy as np


def bisection(
    f, a: float, b: float, tol: float = 1e-6, max_iter: int = 100
) -> dict:
    """Mencari akar f(x) = 0 pada interval [a, b] dengan metode Bisection."""
    a, b = float(a), float(b)
    if a >= b:
        raise ValueError("Batas bawah a harus lebih kecil daripada batas atas b.")
    if tol <= 0:
        raise ValueError("Toleransi tol harus bernilai positif.")
    if max_iter < 1:
        raise ValueError("Jumlah iterasi maksimum harus >= 1.")

    fa, fb = float(f(a)), float(f(b))
    if abs(fa) == 0.0:
        return {
            "akar": a,
            "iterasi": 0,
            "konvergen": True,
            "riwayat": np.array([[0, a, b, a, fa, 0.0]], dtype=float),
        }
    if abs(fb) == 0.0:
        return {
            "akar": b,
            "iterasi": 0,
            "konvergen": True,
            "riwayat": np.array([[0, a, b, b, fb, 0.0]], dtype=float),
        }
    if fa * fb > 0.0:
        raise ValueError(
            f"Syarat tanda berlawanan tidak terpenuhi: f({a})={fa:.6f} dan "
            f"f({b})={fb:.6f} memiliki tanda sama (f(a)*f(b) > 0)."
        )

    riwayat = []
    c = a
    for iterasi in range(1, max_iter + 1):
        c = 0.5 * (a + b)
        fc = float(f(c))
        galat_perkiraan = abs(b - a) / 2.0
        riwayat.append((iterasi, a, b, c, fc, galat_perkiraan))

        if abs(fc) < 1e-14 or galat_perkiraan < tol:
            return {
                "akar": float(c),
                "iterasi": iterasi,
                "konvergen": True,
                "riwayat": np.array(riwayat, dtype=float),
            }

        if fa * fc < 0.0:
            b, fb = c, fc
        else:
            a, fa = c, fc

    return {
        "akar": float(c),
        "iterasi": max_iter,
        "konvergen": False,
        "riwayat": np.array(riwayat, dtype=float),
    }


def newton_raphson(
    f, df, x0: float, tol: float = 1e-6, max_iter: int = 100
) -> dict:
    """Mencari akar f(x) = 0 dengan tebakan awal x0 dan fungsi turunan df."""
    if tol <= 0:
        raise ValueError("Toleransi tol harus bernilai positif.")
    if max_iter < 1:
        raise ValueError("Jumlah iterasi maksimum harus >= 1.")

    riwayat = []
    x = float(x0)
    for iterasi in range(1, max_iter + 1):
        fx = float(f(x))
        dfx = float(df(x))
        if abs(dfx) < 1e-14:
            raise ZeroDivisionError(
                f"Turunan mendekati nol pada iterasi ke-{iterasi} (x={x:.6f}, f'(x)={dfx:.3e})."
            )

        x_baru = x - fx / dfx
        galat_perkiraan = abs(x_baru - x)
        riwayat.append((iterasi, x, fx, dfx, x_baru, galat_perkiraan))

        if galat_perkiraan < tol or abs(float(f(x_baru))) < 1e-14:
            return {
                "akar": float(x_baru),
                "iterasi": iterasi,
                "konvergen": True,
                "riwayat": np.array(riwayat, dtype=float),
            }
        x = x_baru

    return {
        "akar": float(x),
        "iterasi": max_iter,
        "konvergen": False,
        "riwayat": np.array(riwayat, dtype=float),
    }


def eliminasi_gauss(A, b) -> np.ndarray:
    """Menyelesaikan sistem persamaan linear Ax = b dengan Eliminasi Gauss & Partial Pivoting."""
    A_arr = np.array(A, dtype=float)
    b_arr = np.array(b, dtype=float)

    if A_arr.ndim != 2 or A_arr.shape[0] != A_arr.shape[1]:
        raise ValueError("Matriks A harus berupa matriks persegi (n x n).")
    if b_arr.ndim != 1 or b_arr.shape[0] != A_arr.shape[0]:
        raise ValueError("Dimensi matriks A dan vektor b tidak sesuai.")

    A_aug = np.hstack([A_arr, b_arr.reshape(-1, 1)])
    n, m = A_aug.shape
    if m != n + 1:
        raise ValueError("Dimensi matriks augmented tidak valid.")

    # Eliminasi maju dengan partial pivoting
    for k in range(n - 1):
        pivot_rel = int(np.argmax(np.abs(A_aug[k:, k]))) + k
        if abs(A_aug[pivot_rel, k]) < 1e-12:
            raise np.linalg.LinAlgError(
                f"Matriks singular atau hampir singular pada kolom ke-{k}."
            )
        if pivot_rel != k:
            A_aug[[k, pivot_rel]] = A_aug[[pivot_rel, k]]

        for i in range(k + 1, n):
            faktor = A_aug[i, k] / A_aug[k, k]
            A_aug[i, k:] -= faktor * A_aug[k, k:]

    if abs(A_aug[n - 1, n - 1]) < 1e-12:
        raise np.linalg.LinAlgError("Matriks singular pada baris terakhir.")

    # Substitusi balik
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        x[i] = (A_aug[i, n] - np.dot(A_aug[i, i + 1 : n], x[i + 1 : n])) / A_aug[
            i, i
        ]
    return x
