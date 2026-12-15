"""Разбор имени файла: n120_d-10.mov → об/мин и δ мм."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass


@dataclass
class ПараметрыИмени:
    n_об_мин: float | None = None
    delta_мм: float | None = None
    сырое_имя: str = ""


_N = re.compile(r"(?i)(?:^|[_\s-])n\s*([+-]?\d+(?:[.,]\d+)?)")
_D = re.compile(r"(?i)(?:^|[_\s-])(?:d|δ|delta)\s*([+-]?\d+(?:[.,]\d+)?)")


class ОшибкаИмени(ValueError):
    """В имени файла нет n и/или d."""


def разобрать_имя(имя_файла: str) -> ПараметрыИмени:
    stem = имя_файла.rsplit(".", 1)[0] if "." in имя_файла else имя_файла
    s = stem.replace(" ", "_")
    out = ПараметрыИмени(сырое_имя=stem)

    m = _N.search("_" + s)
    if m:
        out.n_об_мин = float(m.group(1).replace(",", "."))

    m = _D.search("_" + s)
    if m:
        out.delta_мм = float(m.group(1).replace(",", "."))

    return out


def проверить_имя(params: ПараметрыИмени, *, строго: bool = True) -> list[str]:
    """Проверить, что в имени есть n и d. При строго=True — исключение."""
    проблемы: list[str] = []
    if params.n_об_мин is None:
        проблемы.append("нет n (об/мин ведущего колеса), пример: n120")
    if params.delta_мм is None:
        проблемы.append("нет d/δ (горизонтальный сдвиг, мм), пример: d-10 или d12")
    if проблемы and строго:
        raise ОшибкаИмени(
            f"Имя «{params.сырое_имя}»: " + "; ".join(проблемы) + ". "
            "Переименуйте файл или запустите с --force."
        )
    return проблемы


def w_из_n(n_об_мин: float, r_кол_мм: float) -> float:
    """Линейный W в м/с: W = ω · r_кол."""
    omega = 2.0 * math.pi * n_об_мин / 60.0
    return omega * (r_кол_мм / 1000.0)
