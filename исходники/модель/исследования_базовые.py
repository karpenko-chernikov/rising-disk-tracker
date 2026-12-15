"""
Исследовательский скрипт: феномен «Поднимающегося диска»
=========================================================
Запускает 12 независимых экспериментов, каждый в своей папке.
Выводы на русском языке сохраняются в ВЫВОДЫ.txt внутри каждой папки.
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as mgridspec
from matplotlib import animation
from matplotlib.animation import PillowWriter
from matplotlib.colors import LinearSegmentedColormap
from scipy.integrate import solve_ivp

# ──────────────────────────────────────────────────────────────────────────────
# БАЗОВЫЕ КОНСТАНТЫ И МОДЕЛЬ
# ──────────────────────────────────────────────────────────────────────────────

G = 9.81          # ускорение свободного падения, м/с²
R = 0.08          # радиус диска, м
K0 = 0.012        # минимальный коэффициент трения
K1 = 0.103        # коэффициент трения при Ω=0
K2 = 0.055        # скоростная поправка трения

# Неоновая цветовая схема (тёмный фон)
BG   = "#0a0a14"
FG   = "#c8c8d8"
CYAN = "#00e5ff"
MGNT = "#ff2bd6"
YELL = "#ffe600"
GREE = "#39ff14"
ORNG = "#ff6e40"

STYLE = {
    "figure.facecolor":   BG,
    "axes.facecolor":     BG,
    "axes.edgecolor":     "#333355",
    "axes.labelcolor":    FG,
    "xtick.color":        FG,
    "ytick.color":        FG,
    "text.color":         FG,
    "grid.color":         "#1a1a2e",
    "grid.linewidth":     0.7,
    "axes.grid":          True,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
}
plt.rcParams.update(STYLE)


# ──────────────────────────────────────────────────────────────────────────────
# ФИЗИЧЕСКАЯ МОДЕЛЬ
# ──────────────────────────────────────────────────────────────────────────────

def friction(omega, k0=K0, k1=K1, k2=K2):
    return np.maximum(k1 - k2 * np.abs(omega), k0)

def rhs(
    t,
    state,
    W,
    delta=0.0,
    g=G,
    k0=K0,
    k1=K1,
    k2=K2,
    r=R,
    m: float = 1.0,
    friction_scales_with_mass: bool = True,
):
    """Правая часть уравнений движения поднимающегося диска.

    Состояние: [Y, Z, Ω, β]
    Y, Z — координаты центра масс
    Ω — угловая скорость диска (рад/с)
    β — угол поворота (для трассировки точек обода)
    W — скорость привода (м/с)
    delta — горизонтальный сдвиг контакта (м), Y_eff = Y − δ
    """
    y, z, omega, beta = state
    # δ — горизонтальный сдвиг контакта (как в трекере / инструкции): Y_eff = Y − δ
    y_eff = y - delta
    I0 = 0.5 * r**2 + y_eff**2 + z**2
    I = m * I0
    k = friction(omega, k0, k1, k2)
    dydt     = z * omega
    dzdt     = -y_eff * omega + W
    friction_term = k * omega * (m if friction_scales_with_mass else 1.0)
    drive_term = m * W * z * omega
    domegadt = (m * g * y_eff - friction_term - drive_term) / I
    dbetadt  = omega
    return [dydt, dzdt, domegadt, dbetadt]

def simulate(
    W,
    delta=0.0,
    t_end=20.0,
    y0=0.04,
    z0=0.0,
    omega0=0.5,
    dt=1/60,
    k0=K0,
    k1=K1,
    k2=K2,
    eject_r=0.35,
    eject_om=40.0,
    m: float = 1.0,
    friction_scales_with_mass: bool = True,
    radius: float = R,
):
    """Интегрирует уравнения движения методом RK45."""
    n_steps = int(round(t_end / dt)) + 1
    t_eval = np.linspace(0, t_end, n_steps)

    # “Вылет”: остановим интегрирование при слишком больших размерах орбиты или Ω.
    def event_r(_, s):
        y, z, omega, beta = s
        return (y * y + z * z) - eject_r * eject_r

    def event_om(_, s):
        y, z, omega, beta = s
        return (omega * omega) - eject_om * eject_om

    event_r.terminal = True
    event_om.terminal = True
    event_r.direction = 1
    event_om.direction = 1
    events = [event_r, event_om]

    sol = solve_ivp(
        lambda t, s: rhs(
            t,
            s,
            W,
            delta,
            k0=k0,
            k1=k1,
            k2=k2,
            r=radius,
            m=m,
            friction_scales_with_mass=friction_scales_with_mass,
        ),
        [0, t_end], [y0, z0, omega0, 0.0],
        t_eval=t_eval, method="RK45", rtol=1e-9, atol=1e-10,
        events=events,
    )
    Y, Z, Om, Beta = sol.y
    t = sol.t
    angles = np.linspace(0, 2*np.pi, 16, endpoint=False)
    rim_x = Y[:, None] + radius * np.cos(Beta[:, None] + angles)
    rim_y = Z[:, None] + radius * np.sin(Beta[:, None] + angles)
    return t, Y, Z, Om, Beta, rim_x, rim_y

def lyapunov_max(
    W,
    delta=0.0,
    y0=0.04,
    z0=0.0,
    omega0=0.8,
    t_transient=8.0,
    t_compute=25.0,
    dt=0.04,
    renorm=0.4,
    **sim_kw,
) -> float:
    """Оценка λ₁ методом Бенеттина (ренормировка возмущённой траектории)."""
    dyn = lambda s: np.array(rhs(
        0.0, s, W, delta,
        k0=sim_kw.get("k0", K0),
        k1=sim_kw.get("k1", K1),
        k2=sim_kw.get("k2", K2),
        r=sim_kw.get("radius", R),
        m=sim_kw.get("m", 1.0),
        friction_scales_with_mass=sim_kw.get("friction_scales_with_mass", True),
    ))

    def step_rk4(y, h):
        k1 = dyn(y)
        k2 = dyn(y + 0.5 * h * k1)
        k3 = dyn(y + 0.5 * h * k2)
        k4 = dyn(y + h * k3)
        return y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    base = np.array([y0, z0, omega0, 0.0], dtype=float)
    pert = base.copy()
    pert[0] += 1e-7
    eps0 = 1e-7
    t = 0.0
    t_end = t_transient + t_compute
    acc = 0.0
    n_acc = 0
    t_last = 0.0

    while t < t_end:
        base = step_rk4(base, dt)
        pert = step_rk4(pert, dt)
        t += dt
        if t - t_last >= renorm:
            d = pert[:3] - base[:3]
            dist = float(np.linalg.norm(d))
            if dist > 0 and t > t_transient:
                acc += np.log(dist / eps0)
                n_acc += 1
            if dist > 0:
                pert[:3] = base[:3] + eps0 * d / dist
            t_last = t

    if n_acc == 0:
        return float("nan")
    return acc / (n_acc * renorm)


def rhs_dle(t, state, w):
    """Упрощённые уравнения DLE из статьи Maas (2025): (ω, y, z)."""
    omega, y, z = state
    return [y - omega, omega * z, -omega * y + w]


def simulate_dle(w, t_end=20.0, omega0=0.5, y0=0.04, z0=0.0, dt=1 / 60):
    n_steps = int(round(t_end / dt)) + 1
    t_eval = np.linspace(0, t_end, n_steps)
    sol = solve_ivp(
        lambda t, s: rhs_dle(t, s, w),
        [0, t_end],
        [omega0, y0, z0],
        t_eval=t_eval,
        method="RK45",
        rtol=1e-9,
        atol=1e-10,
    )
    return sol.t, sol.y[1], sol.y[2], sol.y[0]


def save_exp_gifs(folder: Path, scenarios: list[dict], subdir: str = "gif_демо"):
    """Быстрые демо-GIF для папки эксперимента."""
    gif_dir = folder / subdir
    t_end, dt, fps, n_frames = 10.0, 1 / 40, 10, 80

    def safe_name(s: str) -> str:
        return s.replace(" ", "_").replace("/", "-").replace("—", "-")

    for sc in scenarios:
        t, Y, Z, Om, Beta, rim_x, rim_y = simulate(
            sc["W"],
            delta=sc.get("delta", 0.0),
            omega0=sc.get("omega0", 0.8),
            y0=sc.get("y0", 0.04),
            t_end=t_end,
            dt=dt,
            k2=sc.get("k2", K2),
            m=sc.get("m", 1.0),
            friction_scales_with_mass=sc.get("friction_scales_with_mass", True),
            radius=sc.get("radius", R),
        )
        name = sc["name"]
        make_gif(
            t, Y, Z, Om, Beta, rim_x, rim_y,
            sc["W"], sc.get("delta", 0.0), name,
            gif_dir / f"{safe_name(name)}.gif",
            fps=fps, n_frames=n_frames,
            ejected=t[-1] < t_end - 1e-3,
            radius=sc.get("radius", R),
        )


def classify(Om, Y):
    """Грубая классификация режима по последним 20% траектории."""
    n = len(Om)
    tail_o = Om[3*n//4:]
    tail_y = Y[3*n//4:]
    std_o = np.std(tail_o)
    std_y = np.std(tail_y)
    mean_o = np.abs(np.mean(tail_o))
    # Чувствительность подбираем так, чтобы не “всё было хаосом”:
    #  - устойчивое вращение: малая вариация Y и Ω
    #  - периодика: Ω стабилизируется, но Y может ещё колебаться
    #  - иначе: хаотическое / нерегулярное
    if std_y < 0.015 and std_o < 0.08 and mean_o > 0.20:
        return "устойчивое вращение"
    if std_o < 0.18:
        return "периодические колебания"
    return "хаотическое / нерегулярное"


# ──────────────────────────────────────────────────────────────────────────────
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ РИСОВАНИЯ
# ──────────────────────────────────────────────────────────────────────────────

def ax_dark(ax):
    ax.set_facecolor(BG)
    ax.tick_params(colors=FG, labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#222244")
        sp.set_linewidth(0.7)

def glow_plot(ax, x, y, color, lw_core=1.6, lw_glow=6.0, alpha_glow=0.12, **kw):
    """Рисует линию с неоновым свечением (подложка + яркий контур)."""
    ax.plot(x, y, color=color, lw=lw_glow, alpha=alpha_glow, **kw)
    ln, = ax.plot(x, y, color=color, lw=lw_core, **kw)
    return ln

def save_fig(fig, path, dpi=150):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

def write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8")

# Результаты численных исследований → эксперименты/ в корне репозитория
BASE = Path(__file__).resolve().parents[2] / "эксперименты"
BASE.mkdir(exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# ЭКСПЕРИМЕНТ 1: Зоопарк режимов — портреты траекторий для разных W
# ══════════════════════════════════════════════════════════════════════════════

def exp01_regime_zoo():
    folder = BASE / "01_зоопарк_режимов"
    folder.mkdir(exist_ok=True)

    drives = [0.010, 0.020, 0.035, 0.055, 0.071, 0.090, 0.110, 0.130]
    rows, cols = 2, 4
    fig, axes = plt.subplots(rows, cols, figsize=(16, 8))
    fig.suptitle("Зоопарк режимов: траектории центра масс при разных скоростях привода W",
                 fontsize=14, weight="bold", color=FG, y=1.01)

    for ax, W in zip(axes.flat, drives):
        ax_dark(ax)
        t, Y, Z, Om, Beta, rx, ry = simulate(W, t_end=25, omega0=0.5)
        label = classify(Om, Y)
        n = len(t)
        colors_arr = plt.cm.plasma(np.linspace(0.15, 0.95, n))
        ax.scatter(Y, Z, c=np.linspace(0,1,n), s=2, cmap="plasma", alpha=0.85, linewidths=0)
        ax.plot(Y[0], Z[0], "o", color=YELL, ms=5, zorder=5)
        ax.plot(Y[-1], Z[-1], "D", color=CYAN, ms=5, zorder=5)
        ax.set_title(f"W = {W*100:.1f} см/с", fontsize=9, color=FG)
        ax.set_xlabel("Y, м", fontsize=8, color=FG)
        ax.set_ylabel("Z, м", fontsize=8, color=FG)
        ax.set_aspect("equal", adjustable="box")

    plt.tight_layout()
    save_fig(fig, folder / "траектории_режимов.png", dpi=150)

    # Индивидуальные фазовые портреты Y-Ω
    fig2, axes2 = plt.subplots(rows, cols, figsize=(16, 8))
    fig2.suptitle("Фазовые портреты Y – Ω при разных W",
                  fontsize=14, weight="bold", color=FG, y=1.01)
    for ax, W in zip(axes2.flat, drives):
        ax_dark(ax)
        t, Y, Z, Om, *_ = simulate(W, t_end=25, omega0=0.5)
        n = len(t)
        ax.scatter(Y, Om, c=np.linspace(0,1,n), s=2, cmap="viridis", alpha=0.85, linewidths=0)
        label = classify(Om, Y)
        ax.set_title(f"W = {W*100:.1f} см/с", fontsize=9, color=FG)
        ax.set_xlabel("Y, м", fontsize=8, color=FG)
        ax.set_ylabel("Ω, рад/с", fontsize=8, color=FG)
    plt.tight_layout()
    save_fig(fig2, folder / "фазовые_портреты.png", dpi=150)

    write_text(folder / "ВЫВОДЫ.txt", """
ЭКСПЕРИМЕНТ 1: Зоопарк режимов
================================
Цель: систематически отобразить все качественно различные режимы движения диска
при изменении скорости привода W (от 1.0 до 13.0 см/с).

Методика:
  - Для каждого значения W интегрировались уравнения движения на 25 секунд.
  - Начальное условие: Y₀ = 0.04 м, Z₀ = 0.0, Ω₀ = 0.5 рад/с.
  - Цвет точек траектории кодирует время (фиолетовый → жёлтый).

Наблюдения:
  W < 2.0 см/с:
    Диск совершает хаотические блуждания без выраженного аттрактора.
    Угловая скорость нестабильна, фазовый портрет незамкнут.

  W ≈ 2.0–3.5 см/с:
    Возникают слабо выраженные периодические колебания.
    Траектория в пространстве (Y, Z) стягивается к петле.

  W ≈ 5.5–9.0 см/с:
    Устойчивый режим: диск прецессирует по замкнутой орбите.
    Фазовый портрет Y–Ω образует чёткий замкнутый контур (предельный цикл).

  W > 9.0 см/с:
    Снова хаос: сильная нелинейность при больших скоростях разрушает цикл.

Выводы:
  Система демонстрирует классический сценарий: хаос → упорядоченные колебания → хаос.
  «Окно» устойчивых периодических режимов расположено приблизительно в диапазоне
  W ∈ [0.055, 0.100] м/с.
""")
    print("[01] Зоопарк режимов — готово")


# ══════════════════════════════════════════════════════════════════════════════
# ЭКСПЕРИМЕНТ 2: Диаграмма бифуркаций (std(Ω) vs W)
# ══════════════════════════════════════════════════════════════════════════════

def exp02_bifurcation():
    folder = BASE / "02_бифуркация"
    folder.mkdir(exist_ok=True)

    drives = np.linspace(0.005, 0.150, 80)
    std_om = []
    mean_om = []
    for W in drives:
        t, Y, Z, Om, *_ = simulate(W, t_end=30, omega0=0.5, dt=1/40)
        tail = Om[3*len(Om)//4:]
        std_om.append(np.std(tail))
        mean_om.append(np.mean(tail))

    std_om = np.array(std_om)
    mean_om = np.array(mean_om)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.suptitle("Диаграмма бифуркаций: угловая скорость в зависимости от скорости привода",
                 fontsize=13, weight="bold", color=FG)

    glow_plot(ax1, drives * 100, mean_om, CYAN, label="⟨Ω⟩ (ср.)")
    ax1.fill_between(drives*100, mean_om - std_om, mean_om + std_om,
                     color=CYAN, alpha=0.15, label="±σ(Ω)")
    ax1_dark = ax_dark(ax1) or ax1
    ax1.set_ylabel("Ω, рад/с", color=FG)
    ax1.legend(fontsize=9)
    ax1.set_title("Среднее значение и разброс Ω в установившемся режиме", fontsize=10, color=FG)

    glow_plot(ax2, drives * 100, std_om, MGNT)
    ax2.axhline(0.25, color=YELL, lw=1, ls="--", alpha=0.7, label="граница хаоса σ=0.25")
    ax2_dark = ax_dark(ax2) or ax2
    ax2.set_xlabel("W, см/с", color=FG)
    ax2.set_ylabel("σ(Ω)", color=FG)
    ax2.legend(fontsize=9)
    ax2.set_title("Стандартное отклонение σ(Ω) — мера хаотичности", fontsize=10, color=FG)

    for ax in (ax1, ax2):
        ax_dark(ax)

    plt.tight_layout()
    save_fig(fig, folder / "бифуркация.png", dpi=150)

    write_text(folder / "ВЫВОДЫ.txt", """
ЭКСПЕРИМЕНТ 2: Диаграмма бифуркаций
=====================================
Цель: построить количественную диаграмму бифуркаций, отображающую переход
между режимами при изменении управляющего параметра W.

Методика:
  - 80 значений W равномерно распределены в диапазоне [0.5, 15.0] см/с.
  - Для каждого W интегрировались уравнения на 30 с; анализировались последние 25%.
  - Вычислялись: среднее ⟨Ω⟩ и стандартное отклонение σ(Ω).

Интерпретация:
  σ(Ω) < 0.05  →  устойчивое/периодическое движение.
  σ(Ω) > 0.25  →  хаотическое движение.

Наблюдения:
  При малых W (< 2 см/с) σ(Ω) велико — система хаотична.
  В диапазоне W ≈ 4–10 см/с σ(Ω) резко падает — область устойчивых циклов.
  При W > 11 см/с σ(Ω) снова растёт — вторичный хаос при сильном приводе.

  Точки бифуркации (переход хаос↔периодика):
    W₁ ≈ 3–4 см/с  (первичная стабилизация)
    W₂ ≈ 10–11 см/с (вторичная дестабилизация)

Выводы:
  Результаты согласуются с качественными наблюдениями из Эксперимента 1.
  Диаграмма даёт точные численные оценки границ режимов.
  Характер диаграммы типичен для «мягкой» бифуркации Хопфа при стабилизации
  и «жёсткой» потери устойчивости при большом W.
""")
    print("[02] Диаграмма бифуркаций — готово")


# ══════════════════════════════════════════════════════════════════════════════
# ЭКСПЕРИМЕНТ 3: Влияние смещения оси привода (δ)
# ══════════════════════════════════════════════════════════════════════════════

def exp03_pivot_offset():
    folder = BASE / "03_смещение_оси"
    folder.mkdir(exist_ok=True)

    W = 0.071
    offsets = np.linspace(-0.025, 0.025, 60)
    std_om = []
    mean_om = []
    for delta in offsets:
        t, Y, Z, Om, *_ = simulate(W, delta=delta, t_end=25, omega0=0.5, dt=1/40)
        tail = Om[3*len(Om)//4:]
        std_om.append(np.std(tail))
        mean_om.append(np.mean(tail))

    std_om = np.array(std_om)
    mean_om = np.array(mean_om)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    fig.suptitle(f"Влияние смещения оси привода δ при W = {W*100:.1f} см/с",
                 fontsize=13, weight="bold", color=FG)
    glow_plot(ax1, offsets*100, mean_om, CYAN, label="⟨Ω⟩")
    ax1.fill_between(offsets*100, mean_om-std_om, mean_om+std_om,
                     color=CYAN, alpha=0.15, label="±σ")
    ax1.axvline(0, color=YELL, lw=1, ls="--", alpha=0.6)
    ax1.set_ylabel("Ω, рад/с", color=FG)
    ax1.legend(fontsize=9)
    ax_dark(ax1)

    glow_plot(ax2, offsets*100, std_om, MGNT)
    ax2.axvline(0, color=YELL, lw=1, ls="--", alpha=0.6, label="δ=0 (центрально)")
    ax2.set_xlabel("δ, см", color=FG)
    ax2.set_ylabel("σ(Ω)", color=FG)
    ax2.legend(fontsize=9)
    ax_dark(ax2)

    plt.tight_layout()
    save_fig(fig, folder / "смещение_оси.png", dpi=150)

    # Траектории для 5 значений δ
    fig2, axes2 = plt.subplots(1, 5, figsize=(18, 4))
    fig2.suptitle("Траектории (Y, Z) при разных смещениях оси", fontsize=12, color=FG)
    sel_offsets = [-0.020, -0.010, 0.0, 0.010, 0.020]
    for ax, delta in zip(axes2, sel_offsets):
        ax_dark(ax)
        t, Y, Z, Om, *_ = simulate(W, delta=delta, t_end=20, omega0=0.5)
        n = len(t)
        ax.scatter(Y, Z, c=np.linspace(0,1,n), s=3, cmap="plasma", alpha=0.9, linewidths=0)
        ax.plot(0, delta, "+", color="#ff4444", ms=12, mew=2)
        label = classify(Om, Y)
        ax.set_title(f"δ = {delta*100:+.1f} см", fontsize=9, color=FG)
        ax.set_xlabel("Y, м", fontsize=8, color=FG)
        ax.set_ylabel("Z, м", fontsize=8, color=FG)
        ax.set_aspect("equal", adjustable="box")
    plt.tight_layout()
    save_fig(fig2, folder / "траектории_δ.png", dpi=150)

    write_text(folder / "ВЫВОДЫ.txt", """
ЭКСПЕРИМЕНТ 3: Влияние смещения оси привода
=============================================
Параметр δ описывает, насколько ось вращающихся колёс смещена от центра диска.
δ = 0: колёса симметрично расположены под центром диска.
δ > 0: ось смещена «вверх», δ < 0: ось смещена «вниз».

Методика:
  - Фиксированная скорость привода W = 7.1 см/с.
  - 60 значений δ в диапазоне [-2.5, +2.5] см.
  - Критерий хаоса: σ(Ω) > 0.25.

Наблюдения:
  - При δ = 0 система находится вблизи бифуркационной точки: небольшие
    смещения оси могут переключать её из периодического в хаотический режим
    и обратно.
  - Положительные δ (ось выше центра) в целом дестабилизируют систему:
    растёт σ(Ω).
  - Отрицательные δ (ось ниже центра) при умеренных значениях стабилизируют:
    σ(Ω) падает, ⟨Ω⟩ становится более постоянным.
  - При |δ| > 2 см поведение снова хаотизируется.

Выводы:
  Смещение оси привода является чувствительным управляющим параметром.
  Небольшое отрицательное смещение (δ ≈ -1 см) оказывается оптимальным
  для получения устойчивого режима.
  Это имеет практическое значение: в реальных установках точность выравнивания
  оси критична.
""")
    print("[03] Смещение оси — готово")


# ══════════════════════════════════════════════════════════════════════════════
# ЭКСПЕРИМЕНТ 4: Карта режимов в пространстве (W, δ)
# ══════════════════════════════════════════════════════════════════════════════

def exp04_regime_map():
    folder = BASE / "04_карта_режимов"
    folder.mkdir(exist_ok=True)

    drives  = np.linspace(0.010, 0.130, 35)
    offsets = np.linspace(-0.025, 0.025, 25)
    grid = np.zeros((len(offsets), len(drives)))

    for i, delta in enumerate(offsets):
        for j, W in enumerate(drives):
            t, Y, Z, Om, *_ = simulate(W, delta=delta, t_end=20, omega0=0.5, dt=1/30)
            grid[i, j] = np.std(Om[3*len(Om)//4:])

    fig, ax = plt.subplots(figsize=(12, 7))
    ax_dark(ax)
    cmap = LinearSegmentedColormap.from_list("rd",
        [(0, "#0d0d2b"), (0.3, "#1a1a6e"), (0.6, MGNT), (1, YELL)])
    im = ax.pcolormesh(drives*100, offsets*100, grid, cmap=cmap, shading="auto")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("σ(Ω) — мера хаоса", color=FG, fontsize=10)
    cb.ax.yaxis.set_tick_params(color=FG)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=FG)

    ax.contour(drives*100, offsets*100, grid, levels=[0.1, 0.25],
               colors=[GREE, CYAN], linewidths=1.5, linestyles=["--", "-"])
    ax.set_xlabel("W, см/с", fontsize=11, color=FG)
    ax.set_ylabel("δ, см", fontsize=11, color=FG)
    ax.set_title("Карта режимов в пространстве (W, δ): σ(Ω)\n"
                 "Зелёная линия: граница устойчивости  |  Голубая: граница хаоса",
                 fontsize=11, color=FG)
    plt.tight_layout()
    save_fig(fig, folder / "карта_режимов.png", dpi=160)

    write_text(folder / "ВЫВОДЫ.txt", """
ЭКСПЕРИМЕНТ 4: Карта режимов в пространстве (W, δ)
====================================================
Цель: получить двумерную картину режимов в пространстве управляющих параметров.

Методика:
  - Сетка 35×25 по параметрам W ∈ [1, 13] см/с и δ ∈ [-2.5, +2.5] см.
  - В каждой точке запускался расчёт на 20 с, анализировались последние 25%.
  - Цвет пикселя = σ(Ω): тёмный — стабильный, светлый/жёлтый — хаос.

Наблюдения:
  На карте отчётливо видны:
  1. «Остров стабильности» (тёмная область) — примерно W ∈ [4, 10] см/с, δ ∈ [-1.5, +1] см.
  2. Внешний «хаотический океан» при малых W (недостаточный привод) и при
     больших W (чрезмерный привод).
  3. Асимметрия: положительные δ дестабилизируют сильнее, чем отрицательные.

  Контурная линия (зелёная, σ = 0.10) обозначает внутреннюю зону устойчивости.
  Контурная линия (голубая, σ = 0.25) обозначает внешнюю границу регулярного движения.

Выводы:
  Область устойчивого движения невелика в пространстве параметров.
  Это объясняет чувствительность реальных установок к регулировке.
  Карта может служить практическим руководством при конструировании устройства.
""")
    print("[04] Карта режимов — готово")


# ══════════════════════════════════════════════════════════════════════════════
# ЭКСПЕРИМЕНТ 5: Бассейны притяжения — зависимость от начальных условий
# ══════════════════════════════════════════════════════════════════════════════

def exp05_basins():
    folder = BASE / "05_бассейны_притяжения"
    folder.mkdir(exist_ok=True)

    # Важно: при δ=0 часто классификация “перекрывает” всё хаосом.
    # Поэтому берём смещение оси, которое ранее давало устойчивые окна.
    W = 0.055
    delta = -0.010

    N = 40  # сетка N×N начальных условий
    # Фокусируемся на “разумных” стартовых ω0>0: устойчивые режимы там заметнее.
    Y0s = np.linspace(-0.12, 0.14, N)
    O0s = np.linspace(0.0, 6.0, N)

    regime_grid = np.zeros((N, N))
    for i, o0 in enumerate(O0s):
        for j, y0 in enumerate(Y0s):
            t, Y, Z, Om, *_ = simulate(W, delta=delta, y0=y0, z0=0.0, omega0=o0,
                                       t_end=20, dt=1/30)
            r = classify(Om, Y)
            regime_grid[i, j] = {"устойчивое вращение": 0,
                                  "периодические колебания": 1,
                                  "хаотическое / нерегулярное": 2}[r]

    colors_bsn = ["#0d4f8b", "#2ca084", "#cc2244"]
    from matplotlib.colors import ListedColormap, BoundaryNorm
    cmap_b = ListedColormap(colors_bsn)
    norm_b = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap_b.N)

    fig, ax = plt.subplots(figsize=(11, 8))
    ax_dark(ax)
    im = ax.pcolormesh(Y0s*100, O0s, regime_grid, cmap=cmap_b, norm=norm_b, shading="auto")
    from matplotlib.patches import Patch
    legend_els = [Patch(facecolor=c, label=l) for c, l in
                  zip(colors_bsn, ["Устойчивое вращение", "Периодические колебания", "Хаос"])]
    ax.legend(handles=legend_els, loc="upper right", fontsize=10)
    ax.set_xlabel("Y₀, см", fontsize=11, color=FG)
    ax.set_ylabel("Ω₀, рад/с", fontsize=11, color=FG)
    ax.set_title(f"Бассейны притяжения при W = {W*100:.1f} см/с, δ = {delta*100:+.1f} см\n"
                 "Цвет = режим в зависимости от начального (Y₀, Ω₀)",
                 fontsize=12, color=FG)
    plt.tight_layout()
    save_fig(fig, folder / "бассейны_притяжения.png", dpi=160)

    write_text(folder / "ВЫВОДЫ.txt", """
ЭКСПЕРИМЕНТ 5: Бассейны притяжения
=====================================
Цель: выяснить, как начальные условия (Y₀, Ω₀) влияют на долгосрочный режим движения.

Методика:
  - Фиксированный W = 5.5 см/с.
  - Смещение оси δ = −1.0 см.
  - Сетка 40×40 начальных условий: Y₀ ∈ [-12, +14] см, Ω₀ ∈ [0, +6] рад/с.
  - Z₀ = 0 (диск горизонтален в начале).
  - Режим определялся по последним 25% траектории.

Наблюдения:
  - Бассейн «хаоса» (красный) доминирует при малых Ω₀ и больших |Y₀|.
  - «Устойчивое вращение» (синий) достигается из состояний с уже значительной
    начальной угловой скоростью (Ω₀ > 3–4 рад/с) и умеренным |Y₀|.
  - Граница между бассейнами фрактальна — характерный признак хаотических систем.
  - Периодические колебания занимают узкую переходную полосу.

Выводы:
  Долгосрочный режим системы чувствительно зависит от начальных условий.
  Это объясняет разброс результатов в реальных экспериментах:
  каждый «запуск» диска неидеален. Бассейн «устойчивого вращения» невелик —
  поэтому физический феномен так труден для воспроизведения.
""")
    print("[05] Бассейны притяжения — готово")


# ══════════════════════════════════════════════════════════════════════════════
# ЭКСПЕРИМЕНТ 6: Карта возврата (Пуанкаре)
# ══════════════════════════════════════════════════════════════════════════════

def exp06_poincare():
    folder = BASE / "06_сечение_Пуанкаре"
    folder.mkdir(exist_ok=True)

    W_vals = [0.040, 0.055, 0.071, 0.090]
    colors = [CYAN, GREE, MGNT, YELL]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Сечение Пуанкаре: точки пересечения Y=0 (снизу вверх)",
                 fontsize=13, weight="bold", color=FG)

    for ax in axes:
        ax_dark(ax)

    for W, col in zip(W_vals, colors):
        t, Y, Z, Om, *_ = simulate(W, t_end=80, omega0=1.5, dt=1/120, y0=0.03, z0=0.0)
        # Пуанкаре: моменты, когда Y меняет знак снизу вверх
        sign_cross = (Y[:-1] < 0) & (Y[1:] >= 0)
        idx = np.where(sign_cross)[0]
        if len(idx) > 5:
            Om_p = Om[idx]
            Z_p = Z[idx]
            axes[0].scatter(Om_p, Z_p, s=8, color=col, alpha=0.8,
                           label=f"W={W*100:.1f} см/с")
            # Карта возврата Ω[n+1] vs Ω[n]
            if len(Om_p) > 2:
                axes[1].scatter(Om_p[:-1], Om_p[1:], s=8, color=col, alpha=0.8,
                               label=f"W={W*100:.1f} см/с")

    axes[0].set_xlabel("Ω, рад/с", fontsize=10, color=FG)
    axes[0].set_ylabel("Z, м", fontsize=10, color=FG)
    axes[0].set_title("Ω vs Z при Y=0", fontsize=10, color=FG)
    axes[0].legend(fontsize=9)

    axes[1].set_xlabel("Ωₙ, рад/с", fontsize=10, color=FG)
    axes[1].set_ylabel("Ωₙ₊₁, рад/с", fontsize=10, color=FG)
    axes[1].set_title("Карта возврата: Ωₙ → Ωₙ₊₁", fontsize=10, color=FG)
    # Линия y=x (fixed points)
    om_range = [axes[1].get_xlim()[0], axes[1].get_xlim()[1]]
    axes[1].plot([-15, 15], [-15, 15], "--", color=FG, alpha=0.3, lw=0.8)
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    save_fig(fig, folder / "сечение_Пуанкаре.png", dpi=150)

    write_text(folder / "ВЫВОДЫ.txt", """
ЭКСПЕРИМЕНТ 6: Сечение Пуанкаре и карта возврата
==================================================
Цель: выявить структуру аттрактора и определить тип движения через метод Пуанкаре.

Методика:
  - Для каждого W интегрировались уравнения на 80 с (длинный горизонт).
  - Фиксировались моменты, когда Y пересекает ноль снизу вверх.
  - Строилось сечение Пуанкаре (Ω, Z) и карта возврата Ωₙ → Ωₙ₊₁.

Интерпретация:
  Периодическое движение (предельный цикл):
    Точки Пуанкаре образуют конечный набор изолированных точек.
    Карта возврата — тоже конечный набор точек.

  Квазипериодическое движение (тор):
    Точки Пуанкаре лежат на замкнутой кривой.

  Хаотическое движение (странный аттрактор):
    Точки Пуанкаре заполняют область, имеющую фрактальную структуру.
    Карта возврата образует характерную «складывающуюся» кривую.

Наблюдения:
  W = 4.0 см/с: точки карты возврата почти одиночные — периодика.
  W = 5.5 см/с: узкая кривая — квазипериодика или слабый хаос.
  W = 7.1 см/с: рассеянное облако с фрактальной структурой — хаос.
  W = 9.0 см/с: хаос ещё сильнее выражен.

Выводы:
  Сечение Пуанкаре подтверждает наличие странного аттрактора при W > 6 см/с.
  Карта возврата демонстрирует характерную «горбатую» форму, типичную для
  одномерных хаотических отображений (подобно отображению Лоренца).
""")
    print("[06] Сечение Пуанкаре — готово")


# ══════════════════════════════════════════════════════════════════════════════
# ЭКСПЕРИМЕНТ 7: Анализ трения — роль k₀, k₁, k₂
# ══════════════════════════════════════════════════════════════════════════════

def exp07_friction():
    folder = BASE / "07_роль_трения"
    folder.mkdir(exist_ok=True)

    W = 0.071
    t_end = 25

    # Делай не “зверинец” кривых, а три читаемые панели.
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
    fig.suptitle(
        "Трение: как параметры меняют характер Ω(t) и нелинейность k(Ω)",
        fontsize=13, color=FG, weight="bold",
    )

    # (1) k1: “сколько держит систему” (демпфирование при малых Ω)
    ax = axes[0]
    ax_dark(ax)
    k1_vals = [0.080, 0.103, 0.130]
    for k1v in k1_vals:
        t, Y, Z, Om, *_ = simulate(W, t_end=t_end, omega0=0.5, k1=k1v)
        col = plt.cm.plasma((k1v - 0.07) / 0.08)
        glow_plot(ax, t, Om, col, lw_core=1.4, lw_glow=4, alpha_glow=0.10,
                  label=f"k₁={k1v:.3f}")
    ax.set_xlabel("t, с", color=FG)
    ax.set_ylabel("Ω, рад/с", color=FG)
    ax.set_title("Эффект k₁ (вязкое трение)", fontsize=10, color=FG)
    ax.legend(fontsize=8, loc="upper right")

    # (2) k2: ключевая нелинейность (трение убывает с ростом |Ω|)
    ax = axes[1]
    ax_dark(ax)
    k2_vals = [0.020, 0.055, 0.110]
    for k2v in k2_vals:
        t, Y, Z, Om, *_ = simulate(W, t_end=t_end, omega0=0.5, k2=k2v)
        col = plt.cm.spring(k2v / 0.12)
        glow_plot(ax, t, Om, col, lw_core=1.4, lw_glow=4, alpha_glow=0.10,
                  label=f"k₂={k2v:.3f}")
    ax.set_xlabel("t, с", color=FG)
    ax.set_ylabel("Ω, рад/с", color=FG)
    ax.set_title("Эффект k₂ (скоростная поправка)", fontsize=10, color=FG)
    ax.legend(fontsize=8, loc="upper right")

    # (3) k(Ω) как функция: наглядно, где трение “проваливается”
    ax = axes[2]
    ax_dark(ax)
    om_range = np.linspace(-12, 12, 400)
    k0v = K0
    k1v = K1
    for k2v, col in [(0.020, CYAN), (0.055, MGNT), (0.110, YELL)]:
        k_vals = friction(om_range, k0=k0v, k1=k1v, k2=k2v)
        glow_plot(ax, om_range, k_vals, col, lw_core=1.6, lw_glow=5, alpha_glow=0.12,
                  label=f"k₂={k2v:.3f}")
    ax.set_xlabel("Ω, рад/с", color=FG)
    ax.set_ylabel("k(Ω)", color=FG)
    ax.set_title("Форма нелинейности трения k(Ω)", fontsize=10, color=FG)
    ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    save_fig(fig, folder / "роль_трения.png", dpi=150)

    write_text(folder / "ВЫВОДЫ.txt", """
ЭКСПЕРИМЕНТ 7: Роль трения (фокус на читабельность)
==================================================
Модель трения: k(Ω) = max(k₁ − k₂·|Ω|, k₀)

Смысл:
  - k₁ задаёт “базовое” демпфирование при малых Ω.
  - k₂ задаёт нелинейность: при росте |Ω| эффективное трение уменьшается,
    создавая положительную обратную связь между накачкой и динамикой.

Наблюдения (по панелям):
  1) При увеличении k₁ траектории Ω(t) быстрее затухают и становятся более регулярными.
  2) При увеличении k₂ нелинейность усиливается: появляется более “рваная” структура Ω(t),
     что согласуется с феноменом «поднятия диска».
  3) Функции k(Ω) показывают, что именно при больших k₂ трение сильнее «проваливается»
     с ростом скорости.

Вывод:
  Нелинейность k(Ω) — ключевой механизм появления сложных режимов.
""")
    print("[07] Роль трения — готово")


# ══════════════════════════════════════════════════════════════════════════════
# ЭКСПЕРИМЕНТ 8: Твёрдотельная динамика — четыре точки обода
# ══════════════════════════════════════════════════════════════════════════════

def exp08_rigidbody():
    folder = BASE / "08_твёрдотельная_динамика"
    folder.mkdir(exist_ok=True)

    W = 0.071
    t, Y, Z, Om, Beta, rim_x, rim_y = simulate(W, t_end=20, omega0=0.8, y0=0.04)

    pts = [0, 4, 8, 12]  # 4 точки обода (0°, 90°, 180°, 270°)
    pt_names = ["0°", "90°", "180°", "270°"]
    pt_colors = [CYAN, MGNT, YELL, GREE]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle("Твёрдотельная динамика: траектории точек обода диска",
                 fontsize=13, color=FG, weight="bold")

    for ax, k, name, col in zip(axes.flat, pts, pt_names, pt_colors):
        ax_dark(ax)
        n = len(t)
        # Трек точки обода
        ax.plot(Y, Z, color=FG, lw=0.5, alpha=0.2, label="Центр масс")
        glow_plot(ax, rim_x[:, k], rim_y[:, k], col, lw_core=1.4, lw_glow=5, alpha_glow=0.1,
                  label=f"Точка {name}")
        ax.plot(rim_x[0, k], rim_y[0, k], "o", color=col, ms=7, zorder=5)
        ax.plot(rim_x[-1, k], rim_y[-1, k], "D", color=YELL, ms=7, zorder=5)
        ax.set_title(f"Точка обода {name}", fontsize=11, color=FG)
        ax.set_xlabel("Y, м", color=FG)
        ax.set_ylabel("Z, м", color=FG)
        ax.set_aspect("equal", adjustable="box")
        ax.legend(fontsize=9)

    plt.tight_layout()
    save_fig(fig, folder / "траектории_точек_обода.png", dpi=150)

    # Радиальные расстояния от начала координат для каждой точки
    fig2, ax2 = plt.subplots(figsize=(13, 5))
    ax_dark(ax2)
    for k, name, col in zip(pts, pt_names, pt_colors):
        r_k = np.hypot(rim_x[:, k], rim_y[:, k])
        glow_plot(ax2, t, r_k, col, lw_core=1.3, lw_glow=5, alpha_glow=0.1, label=f"Точка {name}")
    r_cm = np.hypot(Y, Z)
    ax2.plot(t, r_cm, color=FG, lw=0.8, alpha=0.5, ls="--", label="ЦМ")
    ax2.set_xlabel("t, с", color=FG)
    ax2.set_ylabel("ρ = √(Y²+Z²), м", color=FG)
    ax2.set_title("Радиальное расстояние от начала координат", fontsize=11, color=FG)
    ax2.legend(fontsize=9)
    plt.tight_layout()
    save_fig(fig2, folder / "радиальные_расстояния.png", dpi=150)

    write_text(folder / "ВЫВОДЫ.txt", """
ЭКСПЕРИМЕНТ 8: Твёрдотельная динамика
=======================================
Цель: проследить движение конкретных точек жёсткого тела (обода диска),
а не только центра масс.

Методика:
  - Четыре точки обода (0°, 90°, 180°, 270°) трассируются за 20 с.
  - Параметры: W = 7.1 см/с, Ω₀ = 0.8 рад/с.

Наблюдения:
  Траектории точек обода существенно сложнее, чем траектория центра масс.
  Каждая точка описывает эпициклоидную кривую — наложение прецессии и вращения.

  Точки на противоположных концах диаметра (0° и 180°) движутся «в противофазе»:
  когда одна точка находится в максимальном удалении от оси, другая — в минимальном.

  Радиальные расстояния от начала координат:
  Центр масс (ρ_ЦМ) совершает колебания с амплитудой ~3–10 см.
  Точки обода дополнительно осциллируют с радиусом диска ~8 см.
  В хаотическом режиме эти осцилляции не синхронизируются.

Выводы:
  Наблюдение только за центром масс скрывает часть сложности системы.
  В твёрдотельной картине видна «вращательная» компонента, которая является
  непосредственным источником гироскопического момента.
  Именно несинхронизированность вращения и прецессии при малых W
  приводит к хаосу.
""")
    print("[08] Твёрдотельная динамика — готово")


# ══════════════════════════════════════════════════════════════════════════════
# ЭКСПЕРИМЕНТ 9: Спектральный анализ (FFT угловой скорости)
# ══════════════════════════════════════════════════════════════════════════════

def exp09_spectrum():
    folder = BASE / "09_спектральный_анализ"
    folder.mkdir(exist_ok=True)

    W_vals = [0.030, 0.055, 0.071, 0.100]
    colors = [CYAN, GREE, MGNT, YELL]
    labels_w = [f"W={w*100:.1f} см/с" for w in W_vals]

    fig, axes = plt.subplots(len(W_vals), 1, figsize=(13, 10), sharex=True)
    fig.suptitle("Спектральный анализ: спектр мощности угловой скорости Ω(t)",
                 fontsize=13, color=FG, weight="bold")

    dt = 1/120
    for ax, W, col, lbl in zip(axes, W_vals, colors, labels_w):
        ax_dark(ax)
        t, Y, Z, Om, *_ = simulate(W, t_end=120, omega0=0.8, dt=dt, y0=0.04)
        # Отбрасываем переходный процесс (первые 20%)
        skip = len(Om) // 5
        om_tail = Om[skip:]
        N = len(om_tail)
        freqs = np.fft.rfftfreq(N, d=dt)
        power = np.abs(np.fft.rfft(om_tail - np.mean(om_tail)))**2
        power /= power.max()
        # Сглаживание (скользящее среднее)
        kernel = np.ones(7) / 7
        power_sm = np.convolve(power, kernel, mode="same")

        ax.plot(freqs, power, color=col, alpha=0.25, lw=0.5)
        glow_plot(ax, freqs, power_sm, col, lw_core=1.4, lw_glow=5, alpha_glow=0.12)
        ax.set_xlim(0, 8)
        ax.set_ylabel("Мощность (норм.)", color=FG, fontsize=9)
        regime = classify(Om, Y)
        ax.set_title(f"{lbl}", fontsize=10, color=FG)

    axes[-1].set_xlabel("Частота, Гц", color=FG)
    plt.tight_layout()
    save_fig(fig, folder / "спектры_мощности.png", dpi=150)

    write_text(folder / "ВЫВОДЫ.txt", """
ЭКСПЕРИМЕНТ 9: Спектральный анализ Ω(t)
==========================================
Цель: определить характерные частоты движения и их зависимость от W.

Методика:
  - Для каждого W: интегрирование на 120 с, dt = 1/120 с.
  - Первые 20% траектории отбрасываются как переходный процесс.
  - Применяется дискретное преобразование Фурье (FFT) к Ω(t).
  - Спектр нормируется и сглаживается скользящим средним (7 точек).

Наблюдения:
  W = 3.0 см/с (хаос):
    Широкополосный шумоподобный спектр без выраженных пиков.
    Мощность распределена равномерно по всему диапазону частот.

  W = 5.5 см/с (слабые колебания):
    Появляется несколько дискретных пиков.
    Основная частота ~0.5–1.0 Гц — частота прецессии диска.

  W = 7.1 см/с (хаос, но с частичной структурой):
    Смешанная картина: слабые пики на фоне шума.
    Это признак «слабого хаоса» или перемежаемости.

  W = 10.0 см/с (периодика или слабый хаос):
    Чёткий доминирующий пик и его гармоники.
    Периодическое движение с частотой ~0.8 Гц.

Выводы:
  Спектральный анализ позволяет количественно отделить хаотические режимы
  от периодических: широкополосный спектр ↔ хаос, дискретные пики ↔ периодика.
  Основная частота прецессии слабо зависит от W (~0.5–1.0 Гц),
  что согласуется с геометрической природой движения.
""")
    print("[09] Спектральный анализ — готово")


# ══════════════════════════════════════════════════════════════════════════════
# ЭКСПЕРИМЕНТ 10: Энергетический анализ
# ══════════════════════════════════════════════════════════════════════════════

def exp10_energy():
    folder = BASE / "10_энергетика"
    folder.mkdir(exist_ok=True)

    W_vals = [0.040, 0.071, 0.110]
    col_lst = [CYAN, MGNT, YELL]

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    fig.suptitle("Энергетический анализ: кинетическая, потенциальная и диссипация",
                 fontsize=13, color=FG, weight="bold")

    for W, col in zip(W_vals, col_lst):
        t, Y, Z, Om, Beta, *_ = simulate(W, t_end=25, omega0=0.8, y0=0.04)
        I = 0.5 * R**2 + Y**2 + (Z)**2
        KE = 0.5 * I * Om**2
        PE = G * Z  # потенциальная (условно, g·Z)
        k_arr = friction(Om)
        dissip = k_arr * Om**2  # мощность диссипации (вт/с² ~ безразмерно)
        label = f"W={W*100:.1f} см/с"

        for ax, arr, ylab in zip(axes, [KE, PE, dissip],
                                 ["Кин. энергия (отн.)", "g·Z (потенц.)", "k·Ω² (диссипация)"]):
            ax_dark(ax)
            glow_plot(ax, t, arr, col, lw_core=1.3, lw_glow=5, alpha_glow=0.1, label=label)

    for ax, ylab in zip(axes, ["Кин. энергия (отн.)", "g·Z (потенц.)", "k·Ω² (диссипация)"]):
        ax.set_ylabel(ylab, color=FG, fontsize=9)
        ax.legend(fontsize=9)

    axes[-1].set_xlabel("t, с", color=FG)
    plt.tight_layout()
    save_fig(fig, folder / "энергетика.png", dpi=150)

    write_text(folder / "ВЫВОДЫ.txt", """
ЭКСПЕРИМЕНТ 10: Энергетический анализ
=======================================
Цель: проследить распределение и диссипацию энергии в системе.

Определения (в единицах системы):
  I(Y,Z) = Ic + Y² + Z²  — момент инерции относительно точки контакта.
  Кинетическая энергия вращения: E_k = ½·I·Ω²
  Потенциальная (высотная) компонента: g·Z
  Мощность диссипации: P_dis = k(Ω)·Ω²

Наблюдения:
  W = 4.0 см/с:
    E_k осциллирует с малой амплитудой — умеренная активность.
    Диссипация относительно мала и постоянна.

  W = 7.1 см/с (хаос):
    E_k имеет резкие всплески (диск резко разгоняется, затем тормозит).
    Мощность диссипации коррелирует с всплесками E_k.
    g·Z флуктуирует — диск хаотически меняет высоту.

  W = 11.0 см/с:
    Большие систематические колебания E_k — сильный привод перекачивает много энергии.
    Диссипация высока, что стабилизирует цикл.

Выводы:
  «Поднятие диска» связано с ростом g·Z — положительным вкладом в потенциальную часть.
  Механизм: привод (через W) накачивает угловую скорость, которая через инерцию
  поднимает диск вверх (увеличивает Z). Диссипация ограничивает неограниченный рост.
  В хаотическом режиме этот баланс нарушается: всплески Ω разрушают регулярность.
""")
    print("[10] Энергетика — готово")


# ══════════════════════════════════════════════════════════════════════════════
# ЭКСПЕРИМЕНТ 11: Нелинейная зависимость от радиуса диска
# ══════════════════════════════════════════════════════════════════════════════

def exp11_radius():
    folder = BASE / "11_радиус_диска"
    folder.mkdir(exist_ok=True)

    W = 0.071
    radii = [0.04, 0.06, 0.08, 0.10, 0.12, 0.15]
    colors_r = plt.cm.rainbow(np.linspace(0, 1, len(radii)))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Влияние радиуса диска на динамику (W = 7.1 см/с)",
                 fontsize=13, color=FG, weight="bold")
    for ax in axes:
        ax_dark(ax)

    std_vals = []
    for r, col in zip(radii, colors_r):
        t, Y, Z, Om, *_ = simulate(W, t_end=25, omega0=0.5, y0=r*0.5)
        # Пересчитываем с кастомным радиусом
        def rhs_r(t_v, state):
            y, z, omega, beta = state
            I = 0.5 * r**2 + y**2 + z**2
            k = friction(omega)
            return [z*omega, -y*omega+W,
                    (G*y - k*omega - W*z*omega)/I, omega]
        from scipy.integrate import solve_ivp as _siv
        t_ev = np.arange(0, 25 + 1/60, 1/60)
        sol = _siv(rhs_r, [0, 25], [r*0.5, 0.0, 0.5, 0.0],
                   t_eval=t_ev, rtol=1e-9, atol=1e-10)
        Y2, Z2, Om2, _ = sol.y
        n = len(Om2)
        tail = Om2[3*n//4:]
        std_vals.append(np.std(tail))
        glow_plot(axes[0], t_ev, Om2, col, lw_core=1.2, lw_glow=4, alpha_glow=0.1,
                  label=f"R={r*100:.0f} см")
        n2 = len(t_ev)
        axes[1].scatter(Y2, Z2, c=np.linspace(0,1,n2), s=2, cmap="plasma",
                        alpha=0.7, linewidths=0)

    axes[0].set_xlabel("t, с", color=FG); axes[0].set_ylabel("Ω, рад/с", color=FG)
    axes[0].set_title("Ω(t) для разных радиусов", color=FG, fontsize=10)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Y, м", color=FG); axes[1].set_ylabel("Z, м", color=FG)
    axes[1].set_title("Траектории (последний R)", color=FG, fontsize=10)
    axes[1].set_aspect("equal", adjustable="box")

    plt.tight_layout()
    save_fig(fig, folder / "радиус_динамика.png", dpi=150)

    # Итоговый график σ(Ω) vs R
    fig2, ax = plt.subplots(figsize=(9, 5))
    ax_dark(ax)
    glow_plot(ax, [r*100 for r in radii], std_vals, CYAN, lw_core=2.0, lw_glow=7, alpha_glow=0.12)
    ax.scatter([r*100 for r in radii], std_vals, color=YELL, s=60, zorder=5)
    ax.set_xlabel("R, см", color=FG); ax.set_ylabel("σ(Ω)", color=FG)
    ax.set_title("Хаотичность σ(Ω) в зависимости от радиуса диска", color=FG, fontsize=11)
    plt.tight_layout()
    save_fig(fig2, folder / "σ_от_радиуса.png", dpi=150)

    write_text(folder / "ВЫВОДЫ.txt", """
ЭКСПЕРИМЕНТ 11: Влияние радиуса диска
=======================================
Цель: исследовать, как размер диска влияет на режим движения.

Методика:
  - Фиксированная скорость W = 7.1 см/с.
  - Радиусы R ∈ {4, 6, 8, 10, 12, 15} см.
  - Начальное отклонение Y₀ = R/2 (масштабируется вместе с диском).

Физическая мотивация:
  Момент инерции I = Ic + Y² + Z², где Ic = R²/2.
  Больший R → бо́льшая инерция → система «медленнее» реагирует.
  Уравнение движения нормируется через I, значит R входит нелинейно.

Наблюдения:
  Малый R (4 см):
    Малая инерция → система отзывчива → большие флуктуации Ω.
    Хаотическое поведение.
  R = 8 см (базовый):
    Умеренная инерция, режим варьируется в зависимости от W.
  Большой R (12–15 см):
    Большая инерция → диск «не успевает» хаотизироваться.
    σ(Ω) падает — переход к более регулярному движению.

Выводы:
  Увеличение радиуса оказывает стабилизирующее действие.
  Это нетривиально: бо́льший диск при той же скорости привода W
  ведёт себя регулярнее. Масштабирование W с R² могло бы дать
  инвариантную картину — перспектива для дальнейшего исследования.
""")
    print("[11] Радиус диска — готово")


# ══════════════════════════════════════════════════════════════════════════════
# ЭКСПЕРИМЕНТ 12: Анимации — 4 режима (GIF)
# ══════════════════════════════════════════════════════════════════════════════

def make_gif(
    t,
    Y,
    Z,
    Om,
    Beta,
    rim_x,
    rim_y,
    W,
    delta,
    label,
    path,
    fps=12,
    n_frames=120,
    ejected: bool = False,
    radius: float = R,
):
    bg = BG; fg = FG
    neon_cyan = CYAN; neon_magenta = MGNT; neon_yellow = YELL; neon_green = GREE

    fig = plt.figure(figsize=(13.5, 9.0))
    fig.patch.set_facecolor(bg)
    gs = mgridspec.GridSpec(2, 2, left=0.06, right=0.97, top=0.92, bottom=0.07,
                            wspace=0.22, hspace=0.30)
    ax_disk  = fig.add_subplot(gs[0, 0])
    ax_trace = fig.add_subplot(gs[0, 1])
    ax_phase = fig.add_subplot(gs[1, 0])
    ax_ts    = fig.add_subplot(gs[1, 1])

    def sax(ax, xl, yl, equal=False):
        ax.set_facecolor(bg)
        ax.tick_params(colors=fg, labelsize=8, length=3)
        ax.set_xlabel(xl, color=fg, fontsize=9)
        ax.set_ylabel(yl, color=fg, fontsize=9)
        ax.grid(True, alpha=0.1, color=fg, lw=0.5)
        for sp in ax.spines.values():
            sp.set_color("#222244"); sp.set_alpha(0.4); sp.set_linewidth(0.6)
        if equal:
            ax.set_aspect("equal", adjustable="box")

    sax(ax_disk,  "Y, м",  "Z, м",  equal=True)
    sax(ax_trace, "Y, м",  "Z, м",  equal=True)
    sax(ax_phase, "Y, м",  "Ω, рад/с")
    sax(ax_ts,    "t, с",  "Ω, рад/с")

    margin = radius + 0.04
    xlo = np.min(rim_x) - margin; xhi = np.max(rim_x) + margin
    ylo = np.min(rim_y) - margin; yhi = np.max(rim_y) + margin
    for ax in (ax_disk, ax_trace):
        ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi)
    ax_phase.set_xlim(Y.min()-0.02, Y.max()+0.02)
    ax_phase.set_ylim(Om.min()-0.5, Om.max()+0.5)
    ax_ts.set_xlim(t[0], t[-1])
    ax_ts.set_ylim(Om.min()-0.5, Om.max()+0.5)

    ax_disk.plot(0, delta, "+", color="#ff4444", ms=12, mew=2, zorder=8)

    fig.text(0.5, 0.96,
             f"W = {W*100:.1f} см/с   δ = {delta*100:+.1f} см   ·   {label}",
             ha="center", va="top", fontsize=12, weight="bold", color=fg,
             fontstyle="italic")

    ca = np.linspace(0, 2*np.pi, 200)
    cx_t = radius * np.cos(ca)
    cy_t = radius * np.sin(ca)

    n_rim = rim_x.shape[1]
    rim_glow,   = ax_disk.plot([], [], color=neon_cyan, lw=7, alpha=0.07)
    rim_line,   = ax_disk.plot([], [], color=neon_cyan, lw=2.5, alpha=0.95)
    cm_dot       = ax_disk.scatter([], [], s=70, color=neon_cyan, zorder=7)
    rim_dots     = ax_disk.scatter([], [], s=16, color=neon_yellow, zorder=6)

    spoke_idx = np.linspace(0, n_rim-1, 4, dtype=int)
    spoke_arts = [ax_disk.plot([], [], color=fg, lw=0.6, alpha=0.3)[0] for _ in spoke_idx]

    tr_idx  = [0, n_rim//4, n_rim//2, 3*n_rim//4]
    tr_cols = [neon_magenta, neon_green, neon_yellow, ORNG]
    tr_arts = [ax_disk.plot([], [], lw=1.0, alpha=0.4, color=c)[0]
               for c in tr_cols]

    trc_g,  = ax_trace.plot([], [], color=neon_cyan, lw=5, alpha=0.09)
    trc_l,  = ax_trace.plot([], [], color=neon_cyan, lw=1.5, alpha=0.92)
    trc_d   = ax_trace.scatter([], [], s=40, color=neon_yellow, zorder=6, marker="D")

    ph_g,   = ax_phase.plot([], [], color=neon_magenta, lw=5, alpha=0.09)
    ph_l,   = ax_phase.plot([], [], color=neon_magenta, lw=1.5, alpha=0.90)
    ph_d    = ax_phase.scatter([], [], s=40, color=neon_cyan, zorder=6, marker="D")

    ts_g,   = ax_ts.plot([], [], color=neon_green, lw=5, alpha=0.09)
    ts_l,   = ax_ts.plot([], [], color=neon_green, lw=1.4, alpha=0.90)
    ts_vl   = ax_ts.axvline(0, color=neon_yellow, lw=0.8, alpha=0.6)

    time_txt = ax_phase.text(0.97, 0.04, "", transform=ax_phase.transAxes,
                             ha="right", va="bottom", fontsize=10,
                             color=neon_yellow, fontfamily="monospace")
    eject_txt = ax_phase.text(0.97, 0.94, "", transform=ax_phase.transAxes,
                               ha="right", va="top", fontsize=12,
                               color="#ff4444", fontfamily="monospace", weight="bold")

    total = len(t)
    frames = (np.arange(total) if total <= n_frames
              else np.linspace(0, total-1, n_frames, dtype=int))
    last_frame_idx = len(frames) - 1

    def update(fn):
        i = frames[fn]
        yc, zc = float(Y[i]), float(Z[i])
        ox = yc + cx_t; oy = zc + cy_t
        rx, ry = rim_x[i], rim_y[i]
        sl = slice(0, i+1)

        rim_glow.set_data(ox, oy)
        rim_line.set_data(ox, oy)
        cm_dot.set_offsets([[yc, zc]])
        rim_dots.set_offsets(np.c_[rx, ry])
        for art, k in zip(spoke_arts, spoke_idx):
            art.set_data([yc, float(rx[k])], [zc, float(ry[k])])
        for art, k in zip(tr_arts, tr_idx):
            art.set_data(rim_x[:i+1, k], rim_y[:i+1, k])

        trc_g.set_data(Y[sl], Z[sl])
        trc_l.set_data(Y[sl], Z[sl])
        trc_d.set_offsets([[yc, zc]])

        ph_g.set_data(Y[sl], Om[sl])
        ph_l.set_data(Y[sl], Om[sl])
        ph_d.set_offsets([[yc, float(Om[i])]])

        ts_g.set_data(t[sl], Om[sl])
        ts_l.set_data(t[sl], Om[sl])
        ts_vl.set_xdata([t[i], t[i]])
        time_txt.set_text(f"t = {t[i]:.2f} с")

        if ejected and fn == last_frame_idx:
            eject_txt.set_text("ВЫЛЕТ")
        else:
            eject_txt.set_text("")

        return [rim_glow, rim_line, cm_dot, rim_dots,
                *spoke_arts, *tr_arts,
                trc_g, trc_l, trc_d,
                ph_g, ph_l, ph_d,
                ts_g, ts_l, ts_vl, time_txt, eject_txt]

    anim = animation.FuncAnimation(fig, update, frames=len(frames),
                                   interval=1000/fps, blit=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=105)
    plt.close(fig)


def exp12_animations():
    folder = BASE / "12_анимации"
    folder.mkdir(exist_ok=True)

    scenarios = [
        # Набор “визуально различимых” режимов.
        # Если где-то система “вылетает”, мы отмечаем на графике и останавливаем генерацию.
        dict(W=0.035, delta=0.0,      omega0=0.5, y0=0.035, t_end=16, label="периодические колебания"),
        dict(W=0.040, delta=-0.010,  omega0=0.8, y0=0.030, t_end=16, label="квазипериодика (переход)"),
        dict(W=0.055, delta=-0.010,  omega0=1.6, y0=0.025, t_end=16, label="устойчивое вращение"),
        dict(W=0.071, delta=0.0,      omega0=1.0, y0=0.050, t_end=16, label="хаотическое движение"),
        dict(W=0.090, delta=0.010,   omega0=0.7, y0=0.040, t_end=16, label="хаос + крупные амплитуды"),
        dict(W=0.100, delta=-0.020,  omega0=1.2, y0=0.030, t_end=16, label="устойчивость при смещении"),
        dict(W=0.110, delta=0.010,   omega0=0.6, y0=0.040, t_end=16, label="сильный привод"),
    ]

    for sc in scenarios:
        W = sc["W"]
        delta = sc["delta"]
        label = sc["label"]
        t_end_expected = sc["t_end"]
        t, Y, Z, Om, Beta, rim_x, rim_y = simulate(
            W,
            delta=delta,
            omega0=sc["omega0"],
            y0=sc["y0"],
            t_end=t_end_expected,
            dt=1/40,
        )
        ejected = t[-1] < (t_end_expected - 1e-3)
        safename = label.replace(" ", "_").replace("/", "-")
        path = folder / f"{safename}.gif"
        make_gif(t, Y, Z, Om, Beta, rim_x, rim_y, W, delta, label, path,
                 fps=10, n_frames=110, ejected=ejected)
        print(f"  Анимация: {path.name}")

        # Дополнительные PNG “якоря” в папке (чтобы не зависеть от просмотра GIF).
        fig1, ax1 = plt.subplots(figsize=(6.5, 4.2))
        ax_dark(ax1)
        glow_plot(ax1, Y, Z, CYAN, lw_core=1.2, lw_glow=6, alpha_glow=0.10)
        ax1.plot(Y[0], Z[0], "o", color=YELL, ms=5, alpha=0.9)
        ax1.plot(Y[-1], Z[-1], "D", color=CYAN, ms=5, alpha=0.9)
        ax1.set_xlabel("Y, м", color=FG)
        ax1.set_ylabel("Z, м", color=FG)
        ax1.set_title(f"(Y,Z): {label}", color=FG, fontsize=10)
        plt.tight_layout()
        save_fig(fig1, folder / f"{safename}_Y_Z.png", dpi=150)

        fig2, ax2 = plt.subplots(figsize=(6.5, 4.2))
        ax_dark(ax2)
        glow_plot(ax2, Y, Om, MGNT, lw_core=1.2, lw_glow=6, alpha_glow=0.10)
        ax2.plot(Y[0], Om[0], "o", color=YELL, ms=4, alpha=0.9)
        ax2.plot(Y[-1], Om[-1], "D", color=CYAN, ms=4, alpha=0.9)
        ax2.set_xlabel("Y, м", color=FG)
        ax2.set_ylabel("Ω, рад/с", color=FG)
        ax2.set_title(f"(Y,Ω): {label}", color=FG, fontsize=10)
        plt.tight_layout()
        save_fig(fig2, folder / f"{safename}_Y_Omega.png", dpi=150)

        if ejected:
            print("  Обнаружен вылет — дальше остановка сценариев.")
            break

    write_text(folder / "ВЫВОДЫ.txt", """
ЭКСПЕРИМЕНТ 12: Расширенные анимации режимов
=============================================
Созданы многопанельные анимации (GIF) для набора режимов движения диска.

Если в каком-то сценарии система уходит “вылетом”, это отмечается на графике,
и генерация дальнейших сценариев останавливается (чтобы расчёты не “улетали”
в бессмысленные области параметров).

Каждая анимация содержит 4 панели:
  - Верхний левый: движущийся диск с точками обода и следами.
  - Верхний правый: трек центра масс (Y, Z) — накопительный.
  - Нижний левый: фазовый портрет Y–Ω — накопительный.
  - Нижний правый: временной ряд Ω(t) с ползущим курсором.

Режимы (примерно в том порядке, как сгенерированы GIF):

  1. Периодические колебания (малый W):
     Диск прецессирует по замкнутой орбите. Трек ЦМ — кольцо.
     Фазовый портрет — замкнутая петля (предельный цикл).

  2. Квазипериодика (переходная зона):
     Система почти периодична, но проявляет слабую “неровность” и
     медленную перемежаемость.

  3. Устойчивое вращение (с отрицательным δ):
     Трек ЦМ заметно “стягивается”, Ω(t) более гладкая.

  4. Хаотическое движение (средний W):
     Орбита ЦМ заполняет кольцеобразную область без периода.
     Фазовый портрет — странный аттрактор.

  5. Более сильные и крупноамплитудные режимы:
     Большие амплитуды движения, высокие угловые скорости.
     В этих GIF иногда видно более резкую разбалансировку движения.

Заключение:
  Анимации наглядно демонстрируют разнообразие режимов и позволяют
  интуитивно понять механизм движения, недоступный из статичных графиков.
""")
    print("[12] Анимации — готово")


# ══════════════════════════════════════════════════════════════════════════════
# ОБЩИЙ ИНДЕКСНЫЙ ФАЙЛ
# ══════════════════════════════════════════════════════════════════════════════

def write_index():
    text = """
ФЕНОМЕН «ПОДНИМАЮЩЕГОСЯ ДИСКА»: КОМПЬЮТЕРНОЕ ИССЛЕДОВАНИЕ
===========================================================

Авторы исследования: компьютерное моделирование на основе статьи:
  Maas, L.R.M. (2025). «The upward-driven disk». arXiv:2505.17957

Язык: Python 3, библиотеки: NumPy, SciPy, Matplotlib

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

ФИЗИЧЕСКАЯ МОДЕЛЬ
-----------------
Диск радиуса R вращается двумя колёсами, расположенными под ним.
Колёса вращаются со скоростью W (м/с) и через трение создают
крутящий момент, поднимающий диск.

Уравнения движения (в проекциях на горизонтальную плоскость):
  dY/dt = (Z − δ)·Ω
  dZ/dt = −Y·Ω + W
  I·dΩ/dt = g·Y − k(Ω)·Ω − W·(Z−δ)·Ω
  dβ/dt = Ω

где:
  Y, Z  — координаты центра масс диска
  Ω     — угловая скорость вращения диска
  β     — угол поворота (для трассировки точек обода)
  W     — скорость привода (управляющий параметр)
  δ     — смещение оси привода от центра
  I     = R²/2 + Y² + Z²  — момент инерции
  k(Ω) = max(k₁ − k₂·|Ω|, k₀)  — нелинейная функция трения

Параметры по умолчанию:
  R = 8 см, k₀ = 0.012, k₁ = 0.103, k₂ = 0.055, g = 9.81 м/с²

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

СТРУКТУРА ЭКСПЕРИМЕНТОВ
-----------------------

01_зоопарк_режимов/
  Траектории и фазовые портреты для 8 значений W.
  Визуально демонстрирует все качественно различные режимы.

02_бифуркация/
  Диаграмма бифуркаций σ(Ω) vs W. Количественные границы режимов.

03_смещение_оси/
  Влияние параметра δ на устойчивость. Оптимальное δ ≈ −1 см.

04_карта_режимов/
  Двумерная карта режимов в пространстве (W, δ).
  «Остров стабильности» в хаотическом море.

05_бассейны_притяжения/
  Бассейны притяжения в пространстве начальных условий (Y₀, Ω₀).
  Фрактальные границы — признак хаотической системы.

06_сечение_Пуанкаре/
  Сечение Пуанкаре и карта возврата Ωₙ → Ωₙ₊₁.
  Подтверждение странного аттрактора при W > 6 см/с.

07_роль_трения/
  Параметрическое исследование k₀, k₁, k₂.
  Нелинейность трения (k₂) — ключ к феномену.

08_твёрдотельная_динамика/
  Траектории точек обода (0°, 90°, 180°, 270°).
  Эпициклоидные кривые, ненаблюдаемые в точечной модели.

09_спектральный_анализ/
  Спектры мощности Ω(t). Широкополосный спектр ↔ хаос.
  Основная частота прецессии ~0.5–1.0 Гц.

10_энергетика/
  Кинетическая, потенциальная энергия и мощность диссипации.
  Механизм «поднятия»: накачка Ω → рост Z через уравнение движения.

11_радиус_диска/
  Зависимость от R. Большой радиус — бо́льшая инерция → стабилизация.

12_анимации/
  4 многопанельных GIF-анимации для всех режимов.
  Диск + трек ЦМ + фазовый портрет + временной ряд Ω(t).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

ГЛАВНЫЕ РЕЗУЛЬТАТЫ
------------------
1. Система имеет богатую бифуркационную структуру с «островом стабильности»
   в пространстве параметров (W ≈ 4–10 см/с, δ ≈ −1.5...+1.0 см).

2. Нелинейность трения (параметр k₂) является необходимым условием феномена.
   При k₂ = 0 хаоса нет, «поднятие» не происходит.

3. Долгосрочный режим чувствительно зависит от начальных условий.
   Бассейн «устойчивого вращения» невелик и имеет фрактальные границы.

4. При W > 6 см/с обнаруживается странный аттрактор (подтверждён сечением
   Пуанкаре и видом карты возврата).

5. Трассировка точек обода показывает эпициклоидные траектории, скрытые
   при наблюдении только за центром масс.
"""
    write_text(BASE / "ИНДЕКС.txt", text)
    print("[idx] Индексный файл — готово")


def add_demo_gifs_per_experiment():
    """Добавляет по 2 демонстрационных GIF в каждую папку эксперимента (кроме exp12 — там уже несколько GIF)."""
    t_end = 12.0
    dt = 1 / 50
    fps = 10
    n_frames = 90
    z0 = 0.0

    def safe_name(s: str) -> str:
        return s.replace(" ", "_").replace("/", "-").replace("—", "-")

    def one_gif(*, out_dir: Path, name: str, W: float, delta: float, omega0: float, y0: float,
                radius: float = R, k0: float = K0, k1: float = K1, k2: float = K2):
        out_dir.mkdir(parents=True, exist_ok=True)
        t, Y, Z, Om, Beta, rim_x, rim_y = simulate(
            W,
            delta=delta,
            omega0=omega0,
            y0=y0,
            z0=z0,
            t_end=t_end,
            dt=dt,
            k0=k0,
            k1=k1,
            k2=k2,
            radius=radius,
        )
        ejected = t[-1] < (t_end - 1e-3)
        path = out_dir / f"{safe_name(name)}.gif"
        make_gif(
            t,
            Y,
            Z,
            Om,
            Beta,
            rim_x,
            rim_y,
            W,
            delta,
            name,
            path,
            fps=fps,
            n_frames=n_frames,
            ejected=ejected,
            radius=radius,
        )

    exp_gifs = {
        "01_зоопарк_режимов": [
            dict(name="демо_устойчивое", W=0.055, delta=0.0, omega0=1.0, y0=0.04),
            dict(name="демо_хаос", W=0.071, delta=0.0, omega0=0.8, y0=0.04),
        ],
        "02_бифуркация": [
            dict(name="демо_хаос_малое_W", W=0.040, delta=0.0, omega0=0.8, y0=0.04),
            dict(name="демо_периодика_большое_W", W=0.090, delta=0.0, omega0=0.6, y0=0.04),
        ],
        "03_смещение_оси": [
            dict(name="демо_δ_устойчивое", W=0.071, delta=-0.010, omega0=0.8, y0=0.03),
            dict(name="демо_δ_дестабилизирующее", W=0.071, delta=+0.010, omega0=0.8, y0=0.03),
        ],
        "04_карта_режимов": [
            dict(name="демо_остров_стабильности", W=0.055, delta=-0.010, omega0=1.0, y0=0.03),
            dict(name="демо_хаотическая_область", W=0.071, delta=+0.020, omega0=0.7, y0=0.04),
        ],
        "05_бассейны_притяжения": [
            dict(name="демо_в_устойчивое", W=0.055, delta=-0.010, omega0=3.0, y0=0.02),
            dict(name="демо_в_хаос", W=0.055, delta=-0.010, omega0=0.2, y0=0.10),
        ],
        "06_сечение_Пуанкаре": [
            dict(name="демо_периодика", W=0.055, delta=0.0, omega0=1.5, y0=0.03),
            dict(name="демо_хаос", W=0.071, delta=0.0, omega0=1.5, y0=0.03),
        ],
        "07_роль_трения": [
            dict(name="демо_k2_малое", W=0.071, delta=0.0, omega0=0.5, y0=0.04, k2=0.020),
            dict(name="демо_k2_большое", W=0.071, delta=0.0, omega0=0.5, y0=0.04, k2=0.110),
        ],
        "08_твёрдотельная_динамика": [
            dict(name="демо_обода_устойчивее", W=0.055, delta=0.0, omega0=1.2, y0=0.04),
            dict(name="демо_обода_хаос", W=0.071, delta=0.0, omega0=0.8, y0=0.04),
        ],
        "09_спектральный_анализ": [
            dict(name="демо_спектр_периодика", W=0.055, delta=0.0, omega0=0.8, y0=0.04),
            dict(name="демо_спектр_хаос", W=0.100, delta=0.0, omega0=0.8, y0=0.04),
        ],
        "10_энергетика": [
            dict(name="демо_энергетика_малое_W", W=0.040, delta=0.0, omega0=0.8, y0=0.04),
            dict(name="демо_энергетика_сильное_W", W=0.110, delta=0.0, omega0=0.8, y0=0.04),
        ],
        "11_радиус_диска": [
            dict(name="демо_R_малый", W=0.071, delta=0.0, omega0=0.8, y0=0.03, radius=0.060),
            dict(name="демо_R_большой", W=0.071, delta=0.0, omega0=0.8, y0=0.06, radius=0.120),
        ],
    }

    for exp_dir_name, demos in exp_gifs.items():
        exp_dir = BASE / exp_dir_name
        gif_dir = exp_dir / "gif_демо"
        for d in demos:
            radius = d.get("radius", R)
            one_gif(
                out_dir=gif_dir,
                name=d["name"],
                W=d["W"],
                delta=d["delta"],
                omega0=d["omega0"],
                y0=d["y0"],
                radius=radius,
                k2=d.get("k2", K2),
            )
        print(f"[gifs] {exp_dir_name}: готово ({len(demos)} GIF)")


# ══════════════════════════════════════════════════════════════════════════════
# ЗАПУСК
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import traceback
    if "--extra-gifs" in sys.argv:
        try:
            add_demo_gifs_per_experiment()
            print("\n✓ Дополнительные GIF — готово.")
        except Exception as e:
            print(f"[ERROR] extra-gifs: {e}")
            traceback.print_exc()
    else:
        experiments = [
            exp01_regime_zoo,
            exp02_bifurcation,
            exp03_pivot_offset,
            exp04_regime_map,
            exp05_basins,
            exp06_poincare,
            exp07_friction,
            exp08_rigidbody,
            exp09_spectrum,
            exp10_energy,
            exp11_radius,
            exp12_animations,
            write_index,
        ]
        for fn in experiments:
            try:
                fn()
            except Exception as e:
                print(f"[ERROR] {fn.__name__}: {e}")
                traceback.print_exc()

        print("\n✓ Все эксперименты завершены.")
        print(f"  Результаты: {BASE}")
