"""Одиночный численный прогон: графики и ряды на русском в папку симуляция/."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from модель.физика import ПараметрыДиска, НачальноеСостояние, смоделировать, РезультатСимуляции

BG = "#0a0a14"
FG = "#c8c8d8"
CYAN = "#00e5ff"
MGNT = "#ff2bd6"
YELL = "#ffe600"


def _стиль(ax):
    ax.set_facecolor(BG)
    ax.tick_params(colors=FG)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)
    for sp in ax.spines.values():
        sp.set_color("#333355")
    ax.grid(True, color="#1a1a2e", alpha=0.8)


def _классифицировать(om: np.ndarray, y: np.ndarray) -> str:
    n = len(om)
    if n < 10:
        return "мало данных"
    tail_o = om[3 * n // 4 :]
    tail_y = y[3 * n // 4 :]
    std_o = float(np.std(tail_o))
    std_y = float(np.std(tail_y))
    mean_o = float(np.abs(np.mean(tail_o)))
    if std_y < 0.015 and std_o < 0.08 and mean_o > 0.20:
        return "устойчивое вращение"
    if std_o < 0.18:
        return "периодические колебания"
    return "хаотическое / нерегулярное"


def запустить_прогон(
    *,
    корень: Path,
    W_мм_с: float = 14.0,
    delta_мм: float = 0.0,
    R_мм: float = 80.0,
    масса_г: float = 1000.0,
    длительность_с: float = 20.0,
    Y0_мм: float = 40.0,
    Z0_мм: float = 0.0,
    Omega0: float = 0.8,
) -> Path:
    """Считает модель и пишет результаты в симуляция/<штамп>/."""
    out_root = корень / "симуляция"
    out_root.mkdir(parents=True, exist_ok=True)
    штамп = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    имя = f"W{W_мм_с:g}_d{delta_мм:+g}_R{R_мм:g}"
    out = out_root / f"{штамп}_{имя}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "графики").mkdir(exist_ok=True)

    p = ПараметрыДиска(
        R_м=R_мм / 1000.0,
        W_м_с=W_мм_с / 1000.0,
        delta_м=delta_мм / 1000.0,
        масса_кг=масса_г / 1000.0,
    )
    init = НачальноеСостояние(
        Y=Y0_мм / 1000.0,
        Z=Z0_мм / 1000.0,
        Omega=Omega0,
    )
    print(f"Симуляция W={W_мм_с} мм/с, δ={delta_мм} мм, R={R_мм} мм …")
    r = смоделировать(
        параметры=p,
        t_end=длительность_с,
        Y0=init.Y,
        Z0=init.Z,
        Omega0=init.Omega,
    )
    if not isinstance(r, РезультатСимуляции):
        raise RuntimeError("Симуляция не удалась")

    режим = _классифицировать(r.Omega_рад_с, r.Y_м)
    _сохранить_ряды(r, out)
    _сохранить_графики(r, p, режим, out / "графики")
    _сохранить_отчёт(r, p, init, режим, длительность_с, out)
    _сохранить_мета(r, p, init, режим, out)

    print(f"Готово → симуляция/{out.name}/")
    print(f"  режим: {режим}; вылет: {'да' if r.вылет else 'нет'}")
    return out


def _сохранить_ряды(r: РезультатСимуляции, out: Path) -> None:
    df = pd.DataFrame(
        {
            "t, с": r.t_с,
            "Y, м": r.Y_м,
            "Z, м": r.Z_м,
            "Ω, рад/с": r.Omega_рад_с,
            "β, рад": r.beta_рад,
        }
    )
    словарь = pd.DataFrame(
        [
            {"колонка": "t, с", "что_означает": "Время симуляции"},
            {"колонка": "Y, м", "что_означает": "Горизонталь центра; нуль = точка контакта модели"},
            {"колонка": "Z, м", "что_означает": "Вертикаль центра (вверх)"},
            {"колонка": "Ω, рад/с", "что_означает": "Угловая скорость диска"},
            {"колонка": "β, рад", "что_означает": "Угол поворота диска"},
        ]
    )
    df.to_csv(out / "ряд_по_времени.csv", index=False, float_format="%.8g")
    with pd.ExcelWriter(out / "ряд_по_времени.xlsx", engine="openpyxl") as w:
        df.to_excel(w, sheet_name="ряд", index=False)
        словарь.to_excel(w, sheet_name="словарь", index=False)


def _сохранить_графики(
    r: РезультатСимуляции,
    p: ПараметрыДиска,
    режим: str,
    fig_dir: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor(BG)
    _стиль(ax)
    c = np.linspace(0, 1, len(r.t_с))
    ax.scatter(r.Y_м * 1000, r.Z_м * 1000, c=c, s=4, cmap="plasma", linewidths=0)
    ax.plot(r.Y_м[0] * 1000, r.Z_м[0] * 1000, "o", color=CYAN, ms=8, label="старт")
    ax.plot(r.Y_м[-1] * 1000, r.Z_м[-1] * 1000, "X", color=MGNT, ms=9, label="конец")
    ax.axvline(p.delta_м * 1000, color=YELL, ls="--", lw=1, alpha=0.7, label="δ (контакт)")
    ax.set_xlabel("Y, мм")
    ax.set_ylabel("Z, мм")
    ax.set_title(f"Траектория центра\n{режим}")
    ax.legend(facecolor=BG, edgecolor="#333355", labelcolor=FG, fontsize=8)
    ax.set_aspect("equal", adjustable="datalim")
    fig.savefig(fig_dir / "траектория.png", dpi=140, bbox_inches="tight", facecolor=BG)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    fig.patch.set_facecolor(BG)
    for ax, series, ylab, color in zip(
        axes,
        [r.Y_м * 1000, r.Z_м * 1000, r.Omega_рад_с],
        ["Y, мм", "Z, мм", "Ω, рад/с"],
        [CYAN, MGNT, YELL],
    ):
        _стиль(ax)
        ax.plot(r.t_с, series, color=color, lw=1.2)
        ax.set_ylabel(ylab)
    axes[-1].set_xlabel("t, с")
    axes[0].set_title(f"Ряды во времени · W={p.W_м_с*1000:.1f} мм/с, δ={p.delta_м*1000:+.1f} мм")
    fig.savefig(fig_dir / "ряды_во_времени.png", dpi=140, bbox_inches="tight", facecolor=BG)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    fig.patch.set_facecolor(BG)
    _стиль(ax)
    ax.plot(r.Y_м * 1000, r.Omega_рад_с, color=CYAN, lw=0.8, alpha=0.9)
    ax.set_xlabel("Y, мм")
    ax.set_ylabel("Ω, рад/с")
    ax.set_title("Фазовый портрет Y–Ω")
    fig.savefig(fig_dir / "фаза_Y_Omega.png", dpi=140, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def _сохранить_отчёт(
    r: РезультатСимуляции,
    p: ПараметрыДиска,
    init: НачальноеСостояние,
    режим: str,
    t_end: float,
    out: Path,
) -> None:
    lines = [
        "ОТЧЁТ ЧИСЛЕННОЙ СИМУЛЯЦИИ «ПОДНИМАЮЩИЙСЯ ДИСК»",
        "=" * 50,
        "",
        f"W = {p.W_м_с*1000:.3g} мм/с — линейная скорость привода",
        f"δ = {p.delta_м*1000:+.3g} мм — горизонтальный сдвиг контакта (Y_eff = Y − δ)",
        f"R = {p.R_м*1000:.3g} мм — радиус диска",
        f"m = {p.масса_кг*1000:.3g} г — масса",
        f"Длительность: {t_end:g} с (факт. до t={r.t_с[-1]:.2f} с"
        + (", вылет" if r.вылет else "")
        + ")",
        "",
        f"Старт: Y={init.Y*1000:.2f} мм, Z={init.Z*1000:.2f} мм, Ω={init.Omega:.3g} рад/с",
        f"Режим (эвристика): {режим}",
        f"⟨Ω⟩ = {np.mean(r.Omega_рад_с):.4g} рад/с, σ(Ω) = {np.std(r.Omega_рад_с):.4g}",
        f"σ(Y) = {np.std(r.Y_м)*1000:.3g} мм, σ(Z) = {np.std(r.Z_м)*1000:.3g} мм",
        "",
        "Файлы: ряд_по_времени.xlsx, графики/, мета.json",
        "Связь с опытом: положите видео во входящие/ и ./диск.sh обработать —",
        "в отчёте ролика будет сравнение с этой же моделью.",
        "",
    ]
    (out / "отчёт.txt").write_text("\n".join(lines), encoding="utf-8")


def _сохранить_мета(
    r: РезультатСимуляции,
    p: ПараметрыДиска,
    init: НачальноеСостояние,
    режим: str,
    out: Path,
) -> None:
    мета = {
        "W_мм_с": p.W_м_с * 1000,
        "delta_мм": p.delta_м * 1000,
        "R_мм": p.R_м * 1000,
        "масса_г": p.масса_кг * 1000,
        "старт": {"Y_мм": init.Y * 1000, "Z_мм": init.Z * 1000, "Omega": init.Omega},
        "режим": режим,
        "вылет": r.вылет,
        "длительность_с": float(r.t_с[-1]),
        "Omega_среднее": float(np.mean(r.Omega_рад_с)),
        "Omega_sigma": float(np.std(r.Omega_рад_с)),
        "пояснение_delta": "Горизонтальный сдвиг контакта, мм; Y_eff = Y − δ",
    }
    (out / "мета.json").write_text(
        json.dumps(мета, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
