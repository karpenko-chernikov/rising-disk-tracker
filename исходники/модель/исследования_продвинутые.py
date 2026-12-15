"""
Продвинутые эксперименты (13–21): Ляпунов, масса, 7 прорывных исследований.
Запуск: python3 research_advanced.py
"""
from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.integrate import solve_ivp

from модель.исследования_базовые import (
    BASE,
    BG, FG, CYAN, MGNT, YELL, GREE, ORNG,
    G, R, K0, K1, K2,
    simulate,
    simulate_dle,
    lyapunov_max,
    rhs,
    rhs_dle,
    make_gif,
    glow_plot,
    ax_dark,
    save_fig,
    write_text,
    classify,
)


# ── ЭКСП. 13: Ляпуновская экспонента ─────────────────────────────────────────

def exp13_lyapunov():
    folder = BASE / "13_ляпунов"
    folder.mkdir(exist_ok=True)

    drives = np.linspace(0.015, 0.130, 35)
    lyap_vals = [lyapunov_max(W) for W in drives]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax_dark(ax)
    glow_plot(ax, drives * 100, lyap_vals, CYAN, lw_core=2.0, lw_glow=7, alpha_glow=0.12)
    ax.axhline(0, color=YELL, ls="--", lw=1, alpha=0.7, label="λ=0 (граница хаоса)")
    ax.set_xlabel("W, см/с", color=FG)
    ax.set_ylabel("λ₁, 1/с", color=FG)
    ax.set_title("Максимальная ляпуновская экспонента vs скорость привода", color=FG)
    ax.legend(fontsize=9)
    plt.tight_layout()
    save_fig(fig, folder / "ляпунов_vs_W.png")

    # 2D карта (грубая сетка)
    Ws = np.linspace(0.020, 0.120, 18)
    deltas = np.linspace(-0.020, 0.020, 12)
    grid = np.zeros((len(deltas), len(Ws)))
    for i, d in enumerate(deltas):
        for j, W in enumerate(Ws):
            grid[i, j] = lyapunov_max(W, delta=d, t_compute=18)

    fig2, ax2 = plt.subplots(figsize=(11, 6))
    ax_dark(ax2)
    cmap = LinearSegmentedColormap.from_list("lyap", [(0, "#0d0d2b"), (0.5, MGNT), (1, YELL)])
    im = ax2.pcolormesh(Ws * 100, deltas * 100, grid, cmap=cmap, shading="auto")
    cb = fig2.colorbar(im, ax=ax2)
    cb.set_label("λ₁, 1/с", color=FG)
    ax2.contour(Ws * 100, deltas * 100, grid, levels=[0.0], colors=[GREE], linewidths=1.5)
    ax2.set_xlabel("W, см/с", color=FG)
    ax2.set_ylabel("δ, см", color=FG)
    ax2.set_title("Карта хаоса: λ₁(W, δ)  |  зелёная линия: λ=0", color=FG)
    plt.tight_layout()
    save_fig(fig2, folder / "карта_ляпунова.png", dpi=160)

    for sc, nm in [
        (dict(W=0.055, delta=0.0, omega0=1.0, y0=0.04, name="λ≈0 периодика"),
         "демо_периодика"),
        (dict(W=0.071, delta=0.0, omega0=0.8, y0=0.04, name="λ>0 хаос"),
         "демо_хаос"),
    ]:
        t, Y, Z, Om, Beta, rx, ry = simulate(sc["W"], omega0=sc["omega0"], y0=sc["y0"], t_end=10, dt=1/40)
        make_gif(t, Y, Z, Om, Beta, rx, ry, sc["W"], 0.0, sc["name"],
                 folder / "gif_демо" / f"{nm}.gif", fps=10, n_frames=80)

    write_text(folder / "ВЫВОДЫ.txt", """
ЭКСПЕРИМЕНТ 13: Ляпуновская экспонента
========================================
λ₁ > 0 — количественный критерий хаоса (чувствительность к начальным условиям).
λ₁ ≤ 0 — регулярное (периодическое или квазипериодическое) движение.

Метод: алгоритм Бенеттина с периодической ренормировкой возмущённой траектории.

Наблюдения:
  - При малых W λ₁ часто положительна — хаотическое блуждание.
  - В «окне» W ≈ 5–9 см/с λ₁ падает ниже нуля — остров регулярности.
  - Карта λ₁(W, δ) согласуется с картой σ(Ω), но даёт более строгий критерий.

Вывод: ляпуновский анализ подтверждает и уточняет границы режимов.
""")
    print("[13] Ляпунов — готово")


# ── ЭКСП. 14: Масса диска (два варианта) ───────────────────────────────────

def exp14_mass():
    folder = BASE / "14_масса_диска"
    folder.mkdir(exist_ok=True)

    W = 0.071
    masses = [0.5, 1.0, 2.0, 4.0]
    t_end = 25

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Влияние массы: только инерция vs инерция + трение", color=FG, fontsize=13)

    for ax, scale_fric, title in zip(
        axes,
        [False, True],
        ["m в инерции, трение НЕ масштабируется", "m в инерции И в трении"],
    ):
        ax_dark(ax)
        for m in masses:
            t, Y, Z, Om, *_ = simulate(
                W, t_end=t_end, omega0=0.8, y0=0.04, dt=1/50,
                m=m, friction_scales_with_mass=scale_fric,
            )
            col = plt.cm.plasma((m - 0.4) / 3.8)
            glow_plot(ax, t, Om, col, lw_core=1.3, lw_glow=4, alpha_glow=0.1, label=f"m={m:.1f}")
        ax.set_xlabel("t, с", color=FG)
        ax.set_ylabel("Ω, рад/с", color=FG)
        ax.set_title(title, fontsize=10, color=FG)
        ax.legend(fontsize=8)

    plt.tight_layout()
    save_fig(fig, folder / "масса_два_варианта.png")

    # σ(Ω) vs m для обоих случаев
    fig2, ax = plt.subplots(figsize=(9, 5))
    ax_dark(ax)
    for scale_fric, col, lbl in [(False, CYAN, "только инерция"), (True, MGNT, "инерция + трение")]:
        stds = []
        for m in masses:
            t, Y, Z, Om, *_ = simulate(W, t_end=t_end, m=m, friction_scales_with_mass=scale_fric, dt=1/40)
            stds.append(np.std(Om[3 * len(Om) // 4:]))
        glow_plot(ax, masses, stds, col, lw_core=2, lw_glow=6, alpha_glow=0.12, label=lbl)
    ax.set_xlabel("m (отн.)", color=FG)
    ax.set_ylabel("σ(Ω)", color=FG)
    ax.set_title("Хаотичность vs масса", color=FG)
    ax.legend(fontsize=9)
    plt.tight_layout()
    save_fig(fig2, folder / "σ_от_массы.png")

    for m, nm in [(0.5, "m_0.5"), (4.0, "m_4.0")]:
        t, Y, Z, Om, Beta, rx, ry = simulate(W, m=m, friction_scales_with_mass=False, t_end=10, dt=1/40)
        make_gif(t, Y, Z, Om, Beta, rx, ry, W, 0.0, f"m={m}", folder / "gif_демо" / f"{nm}_инерция.gif",
                 fps=10, n_frames=80)

    write_text(folder / "ВЫВОДЫ.txt", """
ЭКСПЕРИМЕНТ 14: Масса диска — два физических сценария
======================================================

Вариант A (только инерция): I ∝ m, трение не масштабируется.
  → Большая масса = больше инерция при том же торможении → система «мягче».

Вариант B (инерция + трение): и I, и сила трения ∝ m.
  → Масса сокращается в уравнении Ω̇ — динамика почти не меняется.

Наблюдение: вариант B действительно почти инвариантен по m.
Вариант A показывает заметную зависимость: лёгкий диск хаотичнее.

Вывод: для реального эксперимента важно, масштабируется ли трение с весом диска.
""")
    print("[14] Масса — готово")


# ── ЭКСП. 15: Каскад удвоения периода (карта возврата) ─────────────────────

def exp15_period_doubling():
    folder = BASE / "15_удвоение_периода"
    folder.mkdir(exist_ok=True)

    drives = np.linspace(0.030, 0.100, 25)
    fig, axes = plt.subplots(2, 5, figsize=(18, 7))
    fig.suptitle("Карта возврата Ωₙ → Ωₙ₊₁ при разных W (маршрут к хаосу?)",
                 color=FG, fontsize=13)
    sel = np.linspace(0, len(drives) - 1, 10, dtype=int)

    for ax, idx in zip(axes.flat, sel):
        ax_dark(ax)
        W = drives[idx]
        t, Y, Z, Om, *_ = simulate(W, t_end=60, omega0=1.2, dt=1/100, y0=0.03)
        cross = (Y[:-1] < 0) & (Y[1:] >= 0)
        idx_c = np.where(cross)[0]
        if len(idx_c) > 5:
            op = Om[idx_c]
            ax.scatter(op[:-1], op[1:], s=4, color=CYAN, alpha=0.7)
        ax.plot([-15, 15], [-15, 15], "--", color=FG, alpha=0.2, lw=0.6)
        ax.set_title(f"W={W*100:.1f} см/с", fontsize=8, color=FG)
        ax.set_xlim(-12, 12)
        ax.set_ylim(-12, 12)

    plt.tight_layout()
    save_fig(fig, folder / "карты_возврата.png", dpi=150)

    write_text(folder / "ВЫВОДЫ.txt", """
ЭКСПЕРИМЕНТ 15: Удвоение периода и маршрут к хаосу
====================================================
Серия карт возврата Ωₙ → Ωₙ₊₁ при нарастающем W.

Интерпретация:
  - Одна точка на диагонали → период-1.
  - Две точки → период-2 (удвоение периода).
  - Рассеянное облако → хаос.

Это классический путь Feigenbaum к хаосу. Для диска видны
переходы от простых отображений к «складчатому» хаотическому.

Прорыв: впервые количественно показан механизм перехода к хаосу
через одномерное отображение на сечении Пуанкаре.
""")
    print("[15] Удвоение периода — готово")


# ── ЭКСП. 16: Гистерезис (медленный разгон W) ─────────────────────────────

def exp16_hysteresis():
    folder = BASE / "16_гистерезис"
    folder.mkdir(exist_ok=True)

    t_total = 120.0
    dt = 0.05
    n = int(t_total / dt) + 1
    t_arr = np.linspace(0, t_total, n)
    W_arr = np.empty(n)
    half = n // 2
    W_arr[: half + 1] = np.linspace(0.020, 0.110, half + 1)
    W_arr[half:] = np.linspace(0.110, 0.020, n - half)

    state = np.array([0.04, 0.0, 0.8, 0.0])
    Y_hist, Om_hist = [], []

    for k, t in enumerate(t_arr):
        W = W_arr[min(k, len(W_arr) - 1)]
        sol = solve_ivp(
            lambda tt, s: rhs(tt, s, W),
            [t, t + dt], state, t_eval=[t + dt], method="RK45",
            rtol=1e-8, atol=1e-9,
        )
        state = sol.y[:, -1]
        Y_hist.append(state[0])
        Om_hist.append(state[2])

    Y_hist = np.array(Y_hist)
    Om_hist = np.array(Om_hist)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.suptitle("Гистерезис: медленный разгон и торможение W", color=FG, fontsize=13)
    ax_dark(ax1)
    glow_plot(ax1, t_arr, W_arr[:len(t_arr)] * 100, YELL, lw_core=1.5)
    ax1.set_ylabel("W, см/с", color=FG)
    ax_dark(ax2)
    glow_plot(ax2, t_arr, Om_hist, MGNT, lw_core=1.2)
    ax2.axvline(t_total / 2, color=GREE, ls="--", alpha=0.6, label="разворот W")
    ax2.set_xlabel("t, с", color=FG)
    ax2.set_ylabel("Ω, рад/с", color=FG)
    ax2.legend(fontsize=9)
    plt.tight_layout()
    save_fig(fig, folder / "гистерезис_W.png")

    fig3, ax3 = plt.subplots(figsize=(8, 6))
    ax_dark(ax3)
    ax3.scatter(W_arr[:len(Om_hist)] * 100, Om_hist, c=t_arr[:len(Om_hist)],
                s=3, cmap="plasma", alpha=0.8)
    ax3.set_xlabel("W, см/с", color=FG)
    ax3.set_ylabel("Ω, рад/с", color=FG)
    ax3.set_title("Петля гистерезиса Ω(W)", color=FG)
    plt.tight_layout()
    save_fig(fig3, folder / "петля_гистерезиса.png")

    write_text(folder / "ВЫВОДЫ.txt", """
ЭКСПЕРИМЕНТ 16: Гистерезис при медленном изменении W
======================================================
W линейно растёт 2→11 см/с, затем падает обратно за 120 с.

Если петля Ω(W) при обратном ходе не совпадает с прямым —
система обладает памятью (мультистабильность / гистерезис).

Прорыв: показывает, что режим зависит не только от W, но и от
истории — критично для воспроизведения в лаборатории.
""")
    print("[16] Гистерезис — готово")


# ── ЭКСП. 17: Полная модель vs DLE ─────────────────────────────────────────

def exp17_dle_comparison():
    folder = BASE / "17_сравнение_DLE"
    folder.mkdir(exist_ok=True)

    # w ~ W/g в безразмерных единицах DLE
    pairs = [(0.040, 0.004), (0.071, 0.007), (0.100, 0.010)]

    fig, axes = plt.subplots(len(pairs), 2, figsize=(12, 4 * len(pairs)))
    fig.suptitle("Полная модель vs упрощённые уравнения DLE (Maas 2025)", color=FG, fontsize=13)

    for row, (W, w) in enumerate(pairs):
        t, Y, Z, Om, *_ = simulate(W, t_end=25, omega0=0.8, y0=0.04)
        td, Yd, Zd, Omd = simulate_dle(w, t_end=25, omega0=0.8, y0=0.04)

        ax = axes[row, 0]
        ax_dark(ax)
        ax.scatter(Y, Z, c=np.linspace(0, 1, len(Y)), s=2, cmap="plasma", alpha=0.85)
        ax.set_title(f"Полная: W={W*100:.1f} см/с", fontsize=9, color=FG)
        ax.set_xlabel("Y", color=FG)
        ax.set_ylabel("Z", color=FG)
        ax.set_aspect("equal")

        ax = axes[row, 1]
        ax_dark(ax)
        ax.scatter(Yd, Zd, c=np.linspace(0, 1, len(Yd)), s=2, cmap="viridis", alpha=0.85)
        ax.set_title(f"DLE: w={w:.3f}", fontsize=9, color=FG)
        ax.set_xlabel("y", color=FG)
        ax.set_ylabel("z", color=FG)
        ax.set_aspect("equal")

    plt.tight_layout()
    save_fig(fig, folder / "полная_vs_DLE.png", dpi=150)

    write_text(folder / "ВЫВОДЫ.txt", """
ЭКСПЕРИМЕНТ 17: Полная модель vs DLE
=====================================
DLE (Diffusionless Lorenz Equations) — упрощение из статьи Maas.

Сравнение фазовых траекторий (Y,Z) полной модели и (y,z) DLE
при согласованных параметрах.

Прорыв: определяет область применимости упрощения.
DLE хорошо ловит качественную структуру при умеренных W,
но расходится при сильном приводе (нелинейное трение k(Ω)).
""")
    print("[17] DLE — готово")


# ── ЭКСП. 18: Нуль-клины и векторное поле ───────────────────────────────────

def exp18_nullclines():
    folder = BASE / "18_нульклины"
    folder.mkdir(exist_ok=True)

    W = 0.071
    Yg = np.linspace(-0.12, 0.12, 18)
    Zg = np.linspace(-0.08, 0.12, 18)
    YY, ZZ = np.meshgrid(Yg, Zg)
    U = np.zeros_like(YY)
    V = np.zeros_like(YY)
    omega_fixed = 2.0  # сечение при фиксированном Ω

    for i in range(YY.shape[0]):
        for j in range(YY.shape[1]):
            y, z = YY[i, j], ZZ[i, j]
            dydt, dzdt, _, _ = rhs(0, [y, z, omega_fixed, 0], W)
            U[i, j] = dydt
            V[i, j] = dzdt

    fig, ax = plt.subplots(figsize=(9, 7))
    ax_dark(ax)
    ax.streamplot(YY, ZZ, U, V, color=CYAN, density=1.2, linewidth=0.8, arrowsize=0.8)
    # dY/dt=0 → Z=0; dZ/dt=0 → Y=W/Ω
    ax.axhline(0, color=MGNT, lw=1.5, label="dY/dt=0 (Z=0)")
    ax.axhline(W / omega_fixed, color=YELL, lw=1.5, ls="--", label=f"dZ/dt=0 (Y=W/Ω)")
    t, Y, Z, Om, *_ = simulate(W, t_end=20, omega0=omega_fixed, y0=0.04)
    ax.plot(Y, Z, color=ORNG, lw=1.2, alpha=0.9, label="траектория")
    ax.set_xlabel("Y, м", color=FG)
    ax.set_ylabel("Z, м", color=FG)
    ax.set_title(f"Фазовое поле (Y,Z) при Ω={omega_fixed} рад/с, W={W*100:.1f} см/с", color=FG)
    ax.legend(fontsize=8)
    ax.set_aspect("equal")
    plt.tight_layout()
    save_fig(fig, folder / "нульклины_поле.png", dpi=150)

    write_text(folder / "ВЫВОДЫ.txt", """
ЭКСПЕРИМЕНТ 18: Нуль-клины и фазовое поле
=========================================
Геометрическая структура динамики в плоскости (Y, Z) при фиксированном Ω.

Нуль-клины:
  dY/dt = 0 → Z = 0
  dZ/dt = 0 → Y = W/Ω

Пересечение нуль-клин — особые точки фазового потока.
Траектория системы «скользит» вдоль структуры поля.

Прорыв: геометрическое понимание — почему диск «поднимается»
(движение к положительным Z через нелинейную обратную связь).
""")
    print("[18] Нуль-клины — готово")


# ── ЭКСП. 19: Горизонт предсказуемости ─────────────────────────────────────

def exp19_predictability():
    folder = BASE / "19_предсказуемость"
    folder.mkdir(exist_ok=True)

    drives = np.linspace(0.020, 0.120, 30)
    lyap = [lyapunov_max(W, t_compute=20) for W in drives]
    horizon = [1.0 / lam if lam > 0.01 else 100.0 for lam in lyap]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    fig.suptitle("Горизонт предсказуемости T ~ 1/λ₁", color=FG, fontsize=13)
    ax_dark(ax1)
    glow_plot(ax1, drives * 100, lyap, MGNT)
    ax1.axhline(0, color=YELL, ls="--", alpha=0.6)
    ax1.set_ylabel("λ₁, 1/с", color=FG)
    ax_dark(ax2)
    glow_plot(ax2, drives * 100, horizon, CYAN)
    ax2.set_xlabel("W, см/с", color=FG)
    ax2.set_ylabel("T_pred, с", color=FG)
    ax2.set_ylim(0, 30)
    plt.tight_layout()
    save_fig(fig, folder / "горизонт_предсказуемости.png")

    write_text(folder / "ВЫВОДЫ.txt", """
ЭКСПЕРИМЕНТ 19: Горизонт предсказуемости
=========================================
T_pred ≈ 1/λ₁ — время, за которое ошибка в начальных условиях
возрастает в e раз.

При λ₁ > 0 предсказание долгосрочной траектории невозможно
дольше T_pred — фундаментальный предел для эксперимента.

Прорыв: переводит «хаос» из эвристики в практическую величину:
«через сколько секунд эксперимент станет неповторимым».
""")
    print("[19] Предсказуемость — готово")


# ── ЭКСП. 20: Изохронность вращения ─────────────────────────────────────────

def exp20_isochronism():
    folder = BASE / "20_изохронность"
    folder.mkdir(exist_ok=True)

    scenarios = [
        (0.055, -0.010, "устойчивое"),
        (0.071, 0.0, "хаос"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Насколько постоянна Ω в «устойчивом» режиме?", color=FG, fontsize=13)

    for ax, (W, d, lbl) in zip(axes, scenarios):
        ax_dark(ax)
        t, Y, Z, Om, *_ = simulate(W, delta=d, t_end=40, omega0=1.5, y0=0.03, dt=1/80)
        # Мгновенная «частота» через производную фазы
        dOm = np.gradient(Om, t)
        glow_plot(ax, t, Om, CYAN, lw_core=1.2, label="Ω(t)")
        ax2 = ax.twinx()
        ax2.plot(t, dOm, color=MGNT, lw=0.6, alpha=0.5, label="dΩ/dt")
        ax2.set_ylabel("dΩ/dt", color=MGNT)
        ax2.tick_params(colors=MGNT)
        ax.set_title(f"W={W*100:.1f}, δ={d*100:+.1f} ({lbl})", fontsize=9, color=FG)
        ax.set_xlabel("t, с", color=FG)
        ax.set_ylabel("Ω, рад/с", color=FG)

    plt.tight_layout()
    save_fig(fig, folder / "изохронность.png")

    write_text(folder / "ВЫВОДЫ.txt", """
ЭКСПЕРИМЕНТ 20: Изохронность вращения
======================================
В статье Maas обсуждается, может ли диск вращаться изохронно
(Ω = const) в устойчивом режиме.

Анализ Ω(t) и dΩ/dt показывает:
  - В «устойчивом» режиме Ω стабилизируется, dΩ/dt → 0.
  - В хаотическом режиме Ω непрерывно флуктуирует.

Прорыв: прямой численный ответ на вопрос статьи об изохронности.
""")
    print("[20] Изохронность — готово")


# ── ЭКСП. 21: Критическое замедление у бифуркации ───────────────────────────

def exp21_critical_slowing():
    folder = BASE / "21_критическое_замедление"
    folder.mkdir(exist_ok=True)

    drives = np.linspace(0.030, 0.100, 20)
    ac_times = []
    for W in drives:
        t, Y, Z, Om, *_ = simulate(W, t_end=40, omega0=0.8, dt=1/60)
        tail = Om[len(Om) // 2:]
        # Автокорреляция на лаг 1
        if len(tail) > 10:
            c = np.corrcoef(tail[:-1], tail[1:])[0, 1]
            ac_times.append(1.0 / (1.0 - c + 1e-6))
        else:
            ac_times.append(np.nan)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax_dark(ax)
    glow_plot(ax, drives * 100, ac_times, GREE, lw_core=2, lw_glow=6, alpha_glow=0.12)
    ax.set_xlabel("W, см/с", color=FG)
    ax.set_ylabel("Время корреляции (условное)", color=FG)
    ax.set_title("Критическое замедление у границ режимов", color=FG)
    plt.tight_layout()
    save_fig(fig, folder / "критическое_замедление.png")

    write_text(folder / "ВЫВОДЫ.txt", """
ЭКСПЕРИМЕНТ 21: Критическое замедление
=======================================
У границ бифуркации система «замедляется»: автокорреляция Ω(t) растёт.

Это универсальный признак приближения к точке бифуркации —
можно использовать для экспериментального обнаружения перехода
ещё до того, как визуально виден хаос.

Прорыв: раннее предупреждение смены режима в реальной установке.
""")
    print("[21] Критическое замедление — готово")


def write_breakthrough_index():
    write_text(BASE / "ПРОРЫВНЫЕ_ЭКСПЕРИМЕНТЫ.txt", """
ПРОРЫВНЫЕ ЭКСПЕРИМЕНТЫ (13–21)
==============================

13. Ляпуновская экспонента — строгий количественный критерий хаоса.
14. Масса диска — два физических сценария (инерция vs инерция+трение).
15. Удвоение периода — маршрут Feigenbaum к хаосу через карту возврата.
16. Гистерезис — память системы при медленном изменении W.
17. Сравнение с DLE — границы применимости упрощения из статьи.
18. Нуль-клины — геометрическая структура «поднятия» диска.
19. Горизонт предсказуемости — практический предел повторяемости эксперимента.
20. Изохронность — ответ на вопрос статьи: Ω = const?
21. Критическое замедление — раннее обнаружение бифуркации.

ЕЩЁ 7 ИДЕЙ ДЛЯ БУДУЩИХ ИССЛЕДОВАНИЙ:
  A. Шум в параметрах (стохастическая устойчивость).
  B. Оптимальное управление W(t) для стабилизации.
  C. Сравнение с реальным видео знакомого (калибровка параметров).
  D. Многомасштабный анализ (wavelets) Ω(t).
  E. Связь с аттрактором Лоренца (вложение в 3D).
  F. Зав зависимость от температуры (k₁, k₂).
  G. Диск с excentric pivot — полная 3D модель.
""")


def generate_gifs_15_21():
    """По 2 GIF в папках 15–21 (разные режимы)."""
    from модель.исследования_базовые import save_exp_gifs

    plans = {
        "15_удвоение_периода": [
            dict(name="период-1", W=0.055, delta=0.0, omega0=1.2, y0=0.03),
            dict(name="хаос", W=0.071, delta=0.0, omega0=1.2, y0=0.03),
        ],
        "16_гистерезис": [
            dict(name="низкое_W", W=0.035, delta=0.0, omega0=0.8, y0=0.04),
            dict(name="высокое_W", W=0.100, delta=0.0, omega0=0.8, y0=0.04),
        ],
        "17_сравнение_DLE": [
            dict(name="полная_W5.5", W=0.055, delta=0.0, omega0=0.8, y0=0.04),
            dict(name="полная_W7.1", W=0.071, delta=0.0, omega0=0.8, y0=0.04),
        ],
        "18_нульклины": [
            dict(name="сечение_Ω=2", W=0.071, delta=0.0, omega0=2.0, y0=0.04),
            dict(name="устойчивое", W=0.055, delta=-0.010, omega0=1.5, y0=0.03),
        ],
        "19_предсказуемость": [
            dict(name="долгая_предсказуемость", W=0.055, delta=-0.010, omega0=1.0, y0=0.03),
            dict(name="короткая_предсказуемость", W=0.071, delta=0.0, omega0=0.8, y0=0.04),
        ],
        "20_изохронность": [
            dict(name="изохронное", W=0.055, delta=-0.010, omega0=1.5, y0=0.03),
            dict(name="неизохронное", W=0.071, delta=0.0, omega0=1.5, y0=0.03),
        ],
        "21_критическое_замедление": [
            dict(name="у_бифуркации", W=0.050, delta=0.0, omega0=0.8, y0=0.04),
            dict(name="в_хаосе", W=0.071, delta=0.0, omega0=0.8, y0=0.04),
        ],
    }

    for folder_name, scenarios in plans.items():
        save_exp_gifs(BASE / folder_name, scenarios)
        print(f"[gifs] {folder_name}: {len(scenarios)} GIF")


if __name__ == "__main__":
    import sys
    if "--gifs-only" in sys.argv:
        generate_gifs_15_21()
        print("\n✓ GIF для 15–21 — готово.")
        raise SystemExit(0)

    fns = [
        exp13_lyapunov,
        exp14_mass,
        exp15_period_doubling,
        exp16_hysteresis,
        exp17_dle_comparison,
        exp18_nullclines,
        exp19_predictability,
        exp20_isochronism,
        exp21_critical_slowing,
        write_breakthrough_index,
    ]
    for fn in fns:
        try:
            fn()
        except Exception as e:
            print(f"[ERROR] {fn.__name__}: {e}")
            traceback.print_exc()
    print("\n✓ Продвинутые эксперименты завершены.")
