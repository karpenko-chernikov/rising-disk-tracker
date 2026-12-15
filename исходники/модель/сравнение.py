"""Сравнение численной модели с экспериментальным рядом трекера."""

from __future__ import annotations

from typing import Any

import numpy as np


def невязка_с_экспериментом(
    табл: dict[str, np.ndarray],
    модель: dict[str, np.ndarray] | Any,
) -> dict[str, Any]:
    if hasattr(модель, "t_с"):
        модель = {
            "t_с": модель.t_с,
            "Y_м": модель.Y_м,
            "Z_м": модель.Z_м,
            "Omega_рад_с": модель.Omega_рад_с,
        }
    if not модель or "t_с" not in модель:
        return {
            "rmse_Y": None,
            "rmse_Z": None,
            "rmse_Omega": None,
            "описание": "Модель не посчитана (нет W/δ/R/m или короткий ролик).",
        }
    t = табл["t_с"]

    def interp(key):
        return np.interp(t, модель["t_с"], модель[key], left=np.nan, right=np.nan)

    Ym, Zm, Om = interp("Y_м"), interp("Z_м"), interp("Omega_рад_с")
    mask = np.isfinite(табл["Y_м"]) & np.isfinite(Ym)
    if mask.sum() < 10:
        return {
            "rmse_Y": None,
            "rmse_Z": None,
            "rmse_Omega": None,
            "описание": "Мало общего времени для сравнения.",
        }

    def rmse(a, b, m):
        return float(np.sqrt(np.nanmean((a[m] - b[m]) ** 2)))

    m2 = mask & np.isfinite(табл["Omega_рад_с"])
    rY = rmse(табл["Y_м"], Ym, mask)
    rZ = rmse(табл["Z_м"], Zm, mask)
    rO = rmse(табл["Omega_рад_с"], Om, m2) if m2.sum() else None
    return {
        "rmse_Y": rY,
        "rmse_Z": rZ,
        "rmse_Omega": rO,
        "Y_модель": Ym,
        "Z_модель": Zm,
        "Omega_модель": Om,
        "описание": (
            "Сравнение с размерной моделью Maas (те же W, δ, R, m; трение k0/k1/k2 по умолчанию). "
            f"RMSE: Y={rY*1000:.2f} мм, Z={rZ*1000:.2f} мм"
            + (f", Ω={rO:.3f} рад/с." if rO is not None else ".")
            + " Большая невязка ≠ ошибка трекера: модель упрощена; δ — горизонтальный сдвиг контакта; "
            "экспериментальный нуль Y/Z — относительный (первые ~2 с), а не точка контакта O."
        ),
    }
