"""Размерная модель Maas: ОДУ поднимающегося диска.

δ — горизонтальный сдвиг контакта (как в трекере и инструкции):
Y_eff = Y − δ. Совпадает с постановкой лабораторного опыта.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

G = 9.81
K0, K1, K2 = 0.012, 0.103, 0.055


@dataclass(frozen=True)
class ПараметрыДиска:
    R_м: float = 0.08
    W_м_с: float = 0.014
    delta_м: float = 0.0
    масса_кг: float = 1.0
    k0: float = K0
    k1: float = K1
    k2: float = K2
    трение_с_массой: bool = True
    g: float = G
    точек_обода: int = 16


@dataclass(frozen=True)
class НачальноеСостояние:
    Y: float = 0.04
    Z: float = 0.0
    Omega: float = 0.8
    beta: float = 0.0


@dataclass
class РезультатСимуляции:
    t_с: np.ndarray
    Y_м: np.ndarray
    Z_м: np.ndarray
    Omega_рад_с: np.ndarray
    beta_рад: np.ndarray
    обод_Y: np.ndarray
    обод_Z: np.ndarray
    вылет: bool = False


def коэффициент_трения(omega: float | np.ndarray, p: ПараметрыДиска) -> float | np.ndarray:
    return np.maximum(p.k1 - p.k2 * np.abs(omega), p.k0)


def _rhs(_: float, state: np.ndarray, p: ПараметрыДиска) -> list[float]:
    y, z, omega, _beta = state
    y_eff = y - p.delta_м
    I = p.масса_кг * (0.5 * p.R_м**2 + y_eff**2 + z**2)
    k = float(коэффициент_трения(omega, p))
    fr = k * omega * (p.масса_кг if p.трение_с_массой else 1.0)
    drive = p.масса_кг * p.W_м_с * z * omega
    dydt = z * omega
    dzdt = -y_eff * omega + p.W_м_с
    domega = (p.масса_кг * p.g * y_eff - fr - drive) / I
    return [dydt, dzdt, domega, omega]


def смоделировать(
    *,
    W_м_с: float | None = None,
    delta_м: float = 0.0,
    R_м: float = 0.08,
    масса_кг: float = 1.0,
    t_end: float = 20.0,
    Y0: float = 0.04,
    Z0: float = 0.0,
    Omega0: float = 0.8,
    beta0: float = 0.0,
    dt: float = 1 / 60,
    параметры: ПараметрыДиска | None = None,
    вылет_r: float = 0.35,
    вылет_omega: float = 40.0,
) -> РезультатСимуляции | dict:
    """Интегрирует ОДУ. Возвращает РезультатСимуляции или dict (совместимость с трекером)."""
    if параметры is None:
        if W_м_с is None or t_end < 0.5:
            return {}
        p = ПараметрыДиска(
            R_м=R_м,
            W_м_с=W_м_с,
            delta_м=delta_м,
            масса_кг=масса_кг,
        )
    else:
        p = параметры

    n_steps = int(round(t_end / dt)) + 1
    t_eval = np.linspace(0, t_end, n_steps)
    y0 = [Y0, Z0, Omega0, beta0]

    def event_r(_t, s, *_a):
        return (s[0] ** 2 + s[1] ** 2) - вылет_r**2

    def event_om(_t, s, *_a):
        return s[2] ** 2 - вылет_omega**2

    event_r.terminal = True
    event_om.terminal = True
    event_r.direction = 1
    event_om.direction = 1

    sol = solve_ivp(
        lambda t, s: _rhs(t, s, p),
        (0, t_end),
        y0,
        t_eval=t_eval,
        method="RK45",
        rtol=1e-9,
        atol=1e-10,
        events=[event_r, event_om],
        dense_output=False,
    )
    if not sol.success and len(sol.t) < 2:
        return {}

    Y, Z, Om, Beta = sol.y
    angles = np.linspace(0, 2 * np.pi, p.точек_обода, endpoint=False)
    обод_Y = Y[:, None] + p.R_м * np.cos(Beta[:, None] + angles)
    обод_Z = Z[:, None] + p.R_м * np.sin(Beta[:, None] + angles)
    вылет = bool(sol.t[-1] < t_end - 1e-3)

    return РезультатСимуляции(
        t_с=sol.t,
        Y_м=Y,
        Z_м=Z,
        Omega_рад_с=Om,
        beta_рад=Beta,
        обод_Y=обод_Y,
        обод_Z=обод_Z,
        вылет=вылет,
    )


def результат_в_словарь(r: РезультатСимуляции | dict) -> dict:
    if isinstance(r, dict):
        return r
    return {
        "t_с": r.t_с,
        "Y_м": r.Y_м,
        "Z_м": r.Z_м,
        "Omega_рад_с": r.Omega_рад_с,
        "beta_рад": r.beta_рад,
    }
