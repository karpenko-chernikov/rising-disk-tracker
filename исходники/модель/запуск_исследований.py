"""Запуск пакетов численных исследований из CLI."""

from __future__ import annotations

import traceback
from pathlib import Path


def запустить_исследования(*, какие: str = "базовые") -> int:
    """какие: базовые | продвинутые | все | gif-базовые | gif-продвинутые"""
    err = 0
    if какие in {"базовые", "все"}:
        err += _базовые()
    if какие in {"продвинутые", "все"}:
        err += _продвинутые()
    if какие == "gif-базовые":
        err += _gif_базовые()
    if какие == "gif-продвинутые":
        err += _gif_продвинутые()
    return 0 if err == 0 else 1


def _базовые() -> int:
    from модель.исследования_базовые import (
        BASE,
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
    )

    BASE.mkdir(parents=True, exist_ok=True)
    print(f"Базовые исследования → {BASE}")
    fns = [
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
    return _прогнать(fns)


def _продвинутые() -> int:
    from модель.исследования_базовые import BASE
    from модель.исследования_продвинутые import (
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
    )

    BASE.mkdir(parents=True, exist_ok=True)
    print(f"Продвинутые исследования → {BASE}")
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
    return _прогнать(fns)


def _gif_базовые() -> int:
    from модель.исследования_базовые import add_demo_gifs_per_experiment

    try:
        add_demo_gifs_per_experiment()
        print("✓ Дополнительные GIF (базовые) — готово.")
        return 0
    except Exception as e:
        print(f"[ERROR] gif-базовые: {e}")
        traceback.print_exc()
        return 1


def _gif_продвинутые() -> int:
    from модель.исследования_продвинутые import generate_gifs_15_21

    try:
        generate_gifs_15_21()
        print("✓ GIF для 15–21 — готово.")
        return 0
    except Exception as e:
        print(f"[ERROR] gif-продвинутые: {e}")
        traceback.print_exc()
        return 1


def _прогнать(fns) -> int:
    err = 0
    for fn in fns:
        try:
            fn()
        except Exception as e:
            err += 1
            print(f"[ERROR] {fn.__name__}: {e}")
            traceback.print_exc()
    print("\n✓ Пакет исследований завершён.")
    return err
