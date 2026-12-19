"""Детекция диска + ArUco.

Идея: на каждом кадре ищем белый диск (круг) → центр и масштаб (мм/px).
Метки нужны для угла β. Достаточно **одной** видимой метки: β = угол(метка−центр) − θ_id.
Две–три метки уточняют β. Так нет скачка центра при пропаже меток за стойкой.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class КадрПоза:
    t: float
    cx_px: float | None = None
    cy_px: float | None = None
    Y_м: float | None = None
    Z_м: float | None = None
    beta_рад: float | None = None
    мм_на_px: float | None = None
    n_меток: int = 0
    ids: list[int] = field(default_factory=list)
    quality: float = 0.0
    углы_меток_px: dict[int, np.ndarray] = field(default_factory=dict)
    центры_меток_px: dict[int, tuple[float, float]] = field(default_factory=dict)
    R_диска_px: float | None = None
    эллипс: tuple[float, float, float] | None = None  # не используем; для оверлея


def _словарь(имя: str):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, имя))


def _детектор(словарь):
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 23
    params.minMarkerPerimeterRate = 0.01
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(словарь, params)


def _сторона_px(corners: np.ndarray) -> float:
    d = [
        np.linalg.norm(corners[0] - corners[1]),
        np.linalg.norm(corners[1] - corners[2]),
        np.linalg.norm(corners[2] - corners[3]),
        np.linalg.norm(corners[3] - corners[0]),
    ]
    return float(np.mean(d))


def _известные_id(раскладка: dict[str, Any]) -> set[int]:
    return {int(k) for k in (раскладка.get("углы_меток_град") or {})}


def _развернуть_к(prev: float | None, ang: float) -> float:
    if prev is None:
        return ang
    d = ang - prev
    d = (d + math.pi) % (2 * math.pi) - math.pi
    return prev + d


def _disk_fill(mask: np.ndarray, cx: float, cy: float, r: float) -> tuple[float, float]:
    """Заполнение диска и кольца у края (0..1)."""
    h, w = mask.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= (0.92 * r) ** 2
    ring = disk & ((xx - cx) ** 2 + (yy - cy) ** 2 >= (0.55 * r) ** 2)
    fill = float(mask[disk].mean() / 255.0) if disk.any() else 0.0
    ring_f = float(mask[ring].mean() / 255.0) if ring.any() else 0.0
    return fill, ring_f


def найти_диск(
    frame: np.ndarray,
    *,
    prev_cx: float | None = None,
    prev_cy: float | None = None,
    prev_r: float | None = None,
) -> tuple[float, float, float, float] | None:
    """Белый диск на тёмном фоне → (cx, cy, R_px, score).

    Стойка режет диск → minEnclosingCircle уезжает в белую массу.
    Основной путь: Hough по краю + fill кольца. История жёстко режет прыжки.
    """
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 150), (180, 80, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)

    min_r = 0.12 * min(w, h)
    max_r = 0.55 * min(w, h)
    best = None
    best_score = -1e9
    prev_fill = None
    if prev_cx is not None and prev_cy is not None and prev_r is not None:
        prev_fill, _ = _disk_fill(mask, prev_cx, prev_cy, prev_r)

    def _consider(cx: float, cy: float, r: float, base: float) -> None:
        nonlocal best, best_score
        if r < min_r or r > max_r:
            return
        if prev_cx is not None and prev_cy is not None and prev_r is not None:
            dist = math.hypot(cx - prev_cx, cy - prev_cy)
            dr = abs(r - prev_r) / max(prev_r, 1.0)
            # узкий коридор вокруг прошлого круга (анти-уезд в белую массу)
            if dist > 0.28 * prev_r or dr > 0.18:
                return
        fill, ring_f = _disk_fill(mask, cx, cy, r)
        if fill < 0.30 or ring_f < 0.32:
            return
        # не уезжать в сторону, если там fill хуже чем у якоря
        if prev_fill is not None and fill + 0.03 < prev_fill:
            if math.hypot(cx - prev_cx, cy - prev_cy) > 0.08 * prev_r:
                return
        score = base + 1.6 * fill + 2.4 * ring_f
        if prev_cx is not None and prev_cy is not None and prev_r is not None:
            dist = math.hypot(cx - prev_cx, cy - prev_cy)
            dr = abs(r - prev_r) / max(prev_r, 1.0)
            score += 10.0 * max(0.0, 1.0 - dist / max(0.28 * prev_r, 1.0))
            score += 4.0 * max(0.0, 1.0 - dr / 0.18)
        if score > best_score:
            best_score = score
            best = (float(cx), float(cy), float(r), float(min(1.0, 0.5 * fill + 0.5 * ring_f)))

    # контур — слабый кандидат (полумесяц врёт)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        area = cv2.contourArea(c)
        if area < math.pi * (min_r**2) * 0.25:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(c)
        circ = float(area / (math.pi * r * r + 1e-9))
        if circ < 0.32:
            continue
        _consider(float(cx), float(cy), float(r), base=0.3 * circ)

    # Hough — основной
    edges = cv2.Canny(mask, 50, 150)
    if prev_r is not None:
        min_h = int(max(min_r, 0.80 * prev_r))
        max_h = int(min(max_r, 1.20 * prev_r))
    else:
        min_h = int(min_r)
        max_h = int(max_r)
    circles = cv2.HoughCircles(
        edges,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=int(0.35 * min(w, h)),
        param1=100,
        param2=22,
        minRadius=min_h,
        maxRadius=max_h,
    )
    if circles is not None:
        for x, y, r in circles[0]:
            _consider(float(x), float(y), float(r), base=2.0)

    if best is None and prev_cx is not None and prev_cy is not None and prev_r is not None:
        fill, ring_f = _disk_fill(mask, prev_cx, prev_cy, prev_r)
        if fill >= 0.28 and ring_f >= 0.25:
            return float(prev_cx), float(prev_cy), float(prev_r), float(min(0.40, 0.5 * fill + 0.5 * ring_f))
        return None
    return best


def _beta_из_меток(
    centers: dict[int, tuple[float, float]],
    cx: float,
    cy: float,
    углы: dict[int, float],
    prev_beta: float | None,
) -> tuple[float | None, float]:
    """β по одной или нескольким меткам относительно известного центра диска."""
    betas = []
    for id_, (mx, my) in centers.items():
        if id_ not in углы:
            continue
        # угол метки в системе кадра (y вверх)
        ang = math.atan2(-(my - cy), mx - cx)
        th = math.radians(углы[id_])
        betas.append(ang - th)
    if not betas:
        return None, 0.0
    # среднее на окружности относительно prev
    if prev_beta is not None:
        betas = [_развернуть_к(prev_beta, b) for b in betas]
        beta = float(np.mean(betas))
    else:
        # взять первую и развернуть остальные к ней
        b0 = betas[0]
        betas = [_развернуть_к(b0, b) for b in betas]
        beta = float(np.mean(betas))
    # согласованность
    if len(betas) == 1:
        q = 0.55
    else:
        spread = float(np.std(betas))
        q = float(min(1.0, 0.55 + 0.45 * (len(betas) - 1) / 2.0) * max(0.0, 1.0 - spread))
    return beta, q


def _kabsch_уточнение(
    centers: dict[int, tuple[float, float]],
    sides: dict[int, float],
    раскладка: dict[str, Any],
    r_m: float,
) -> tuple[float, float, float, float] | None:
    """Опционально: при ≥2 метках уточнить центр Kabsch (если диск сильно перекрыт)."""
    a_мм = float(раскладка["сторона_aruco_мм"])
    углы = {int(k): float(v) for k, v in раскладка["углы_меток_град"].items()}
    ids = [i for i in centers if i in углы]
    if len(ids) < 2:
        return None
    side_list = [sides[i] for i in ids if i in sides]
    if not side_list:
        return None
    мм_на_px = a_мм / float(np.median(side_list))
    P, Q = [], []
    for i in ids:
        th = math.radians(углы[i])
        P.append([r_m * math.cos(th), r_m * math.sin(th)])
        mx, my = centers[i]
        Q.append([mx * мм_на_px, -my * мм_на_px])
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    t = qc - pc @ R.T
    cx = float(t[0] / мм_на_px)
    cy = float(-t[1] / мм_на_px)
    beta = float(math.atan2(R[1, 0], R[0, 0]))
    return cx, cy, beta, мм_на_px


def трек_видео(
    path: Path,
    раскладка: dict[str, Any],
    *,
    макс_кадров: int | None = None,
    прогресс_каждые: int = 60,
) -> tuple[list[КадрПоза], dict[str, Any]]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть видео: {path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    словарь = _словарь(раскладка.get("семейство_aruco", "DICT_4X4_50"))
    det = _детектор(словарь)
    known = _известные_id(раскладка)
    углы = {int(k): float(v) for k, v in раскладка["углы_меток_град"].items()}
    R_мм = float(раскладка["R_мм"])
    r_m_yaml = float(раскладка["радиус_меток_мм"])

    кадры: list[КадрПоза] = []
    prev_cx = prev_cy = prev_r = prev_beta = None
    prev_omega = 0.0  # рад/с, для предсказания меток
    prev_centers: dict[int, tuple[float, float]] = {}
    low_q_streak = 0
    cold_better_streak = 0
    force_reanchor = False  # cold только что принят — прыжок разрешён
    # сглаживание центра диска (диск/камера двигаются медленно относительно fps)
    alpha = 0.22
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if макс_кадров is not None and i >= макс_кадров:
            break
        t = i / fps
        dt = 1.0 / fps

        # --- диск ---
        # если долго плохое Q — искать без якоря (иначе «залипаем» мимо диска)
        use_prev = prev_cx is not None and low_q_streak < 20
        disk = найти_диск(
            frame,
            prev_cx=prev_cx if use_prev else None,
            prev_cy=prev_cy if use_prev else None,
            prev_r=prev_r if use_prev else None,
        )
        # сверка с холодным поиском: сразу если якорь пуст;
        # иначе — только если cold стабильно лучше несколько кадров (антидребезг)
        recheck = (disk is None) or (low_q_streak >= 6) or (i > 0 and i % 20 == 0)
        if recheck:
            cold = найти_диск(frame)
            adopt = False
            if cold is not None:
                r_ok = prev_r is None or abs(cold[2] - prev_r) / prev_r < 0.35
                if disk is None and r_ok:
                    adopt = True
                    cold_better_streak = 0
                elif r_ok and (disk[3] < 0.35 or cold[3] > disk[3] + 0.08):
                    cold_better_streak += 1
                    # большая дыра в качестве — перепрыгиваем сразу
                    if (
                        cold[3] > disk[3] + 0.25
                        or cold_better_streak >= 2
                        or disk[3] < 0.30
                    ):
                        adopt = True
                        cold_better_streak = 0
                else:
                    cold_better_streak = 0
            else:
                cold_better_streak = 0
            if adopt and cold is not None:
                disk = cold
                force_reanchor = True
        else:
            cold_better_streak = 0
        # --- метки (с ROI вокруг предсказания по ω) ---
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = det.detectMarkers(gray)
        centers: dict[int, tuple[float, float]] = {}
        sides: dict[int, float] = {}
        углы_px: dict[int, np.ndarray] = {}
        if ids is not None and len(ids):
            for c, idv in zip(corners, ids.flatten()):
                id_ = int(idv)
                if id_ not in known:
                    continue
                pts = c.reshape(4, 2).astype(float)
                углы_px[id_] = pts
                centers[id_] = (float(pts[:, 0].mean()), float(pts[:, 1].mean()))
                sides[id_] = _сторона_px(pts)

        # добить пропущенные метки: поиск в ROI вокруг предсказанной позиции
        if prev_cx is not None and prev_centers and prev_r is not None:
            dβ = prev_omega * dt
            cos_b, sin_b = math.cos(dβ), math.sin(dβ)
            for id_, (mx, my) in prev_centers.items():
                if id_ in centers:
                    continue
                # поворот вокруг центра диска (в кадре y вниз → угол с минусом)
                dx, dy = mx - prev_cx, my - prev_cy
                # β растёт против часовой в системе y-up; в кадре:
                px = prev_cx + dx * cos_b + dy * sin_b
                py = prev_cy - dx * sin_b + dy * cos_b
                # ROI пошире: блюр при быстром вращении
                half = max(28, int(0.18 * prev_r))
                x0, y0 = max(0, int(px) - half), max(0, int(py) - half)
                x1, y1 = min(w, int(px) + half), min(h, int(py) + half)
                if x1 - x0 < 16 or y1 - y0 < 16:
                    continue
                roi = gray[y0:y1, x0:x1]
                # лёгкий contrast stretch — ArUco лучше ловит на блюре
                roi = cv2.normalize(roi, None, 0, 255, cv2.NORM_MINMAX)
                c2, id2, _ = det.detectMarkers(roi)
                if id2 is None:
                    continue
                for c, idv in zip(c2, id2.flatten()):
                    idn = int(idv)
                    if idn != id_ or idn not in known:
                        continue
                    pts = c.reshape(4, 2).astype(float)
                    pts[:, 0] += x0
                    pts[:, 1] += y0
                    углы_px[idn] = pts
                    centers[idn] = (float(pts[:, 0].mean()), float(pts[:, 1].mean()))
                    sides[idn] = _сторона_px(pts)

        k = КадрПоза(
            t=t,
            n_меток=len(centers),
            ids=sorted(centers),
            углы_меток_px=углы_px,
            центры_меток_px=centers,
        )

        # метки обязаны лежать внутри диска — иначе круг точно мимо
        if disk is not None and centers:
            dcx, dcy, dR, ds = disk
            if any(math.hypot(mx - dcx, my - dcy) > 1.02 * dR for mx, my in centers.values()):
                cold = найти_диск(frame)
                if cold is not None and all(
                    math.hypot(mx - cold[0], my - cold[1]) <= 1.02 * cold[2]
                    for mx, my in centers.values()
                ):
                    disk = cold

        cx = cy = R_px = None
        disk_score = 0.0
        if disk is not None:
            cx_r, cy_r, R_px, disk_score = disk
            if prev_cx is not None and prev_cy is not None and prev_r is not None:
                dist = math.hypot(cx_r - prev_cx, cy_r - prev_cy)
                # резкий прыжок: cold-reanchor или хороший score при плохом Q
                if dist > 0.30 * prev_r:
                    if force_reanchor or disk_score >= 0.48 or (disk_score >= 0.40 and low_q_streak >= 4):
                        cx, cy = cx_r, cy_r
                        low_q_streak = 0
                        force_reanchor = False
                    else:
                        # держим prev, но режем score чтобы Q падал и сработал cold
                        cx, cy, R_px = prev_cx, prev_cy, prev_r
                        disk_score = min(disk_score, 0.25)
                        force_reanchor = False
                else:
                    cx = (1 - alpha) * prev_cx + alpha * cx_r
                    cy = (1 - alpha) * prev_cy + alpha * cy_r
                    R_px = (1 - alpha) * prev_r + alpha * R_px
                    force_reanchor = False
            else:
                cx, cy = cx_r, cy_r
                force_reanchor = False

        # анти-дрейф: без меток или при низком Q сверяем fill с cold каждый кадр
        if cx is not None and R_px is not None and (len(centers) == 0 or low_q_streak >= 2 or i % 8 == 0):
            hsv_now = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask_now = cv2.inRange(hsv_now, (0, 0, 150), (180, 80, 255))
            mask_now = cv2.morphologyEx(mask_now, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8), iterations=2)
            fill_cur, ring_cur = _disk_fill(mask_now, cx, cy, R_px)
            cold2 = найти_диск(frame)
            if cold2 is not None:
                fill_c, ring_c = _disk_fill(mask_now, cold2[0], cold2[1], cold2[2])
                better = (fill_c > fill_cur + 0.05) or (ring_c > ring_cur + 0.08 and fill_c >= fill_cur)
                if better and (prev_r is None or abs(cold2[2] - R_px) / max(R_px, 1) < 0.30):
                    # если есть метки — cold обязан их содержать
                    if centers and any(
                        math.hypot(mx - cold2[0], my - cold2[1]) > 1.02 * cold2[2]
                        for mx, my in centers.values()
                    ):
                        pass
                    else:
                        cx, cy, R_px, disk_score = cold2
                        low_q_streak = 0

        мм_на_px = None
        beta = None
        q = 0.0
        if cx is not None and R_px is not None and R_px > 1:
            мм_на_px = R_мм / R_px
            k.R_диска_px = R_px
            # если метки пропали из-за блюра — берём предсказанные позиции
            centers_for_beta = centers
            predicted_only = False
            if not centers_for_beta and prev_centers and prev_cx is not None:
                dβ = prev_omega * dt
                cos_b, sin_b = math.cos(dβ), math.sin(dβ)
                pred: dict[int, tuple[float, float]] = {}
                for id_, (mx, my) in prev_centers.items():
                    dx, dy = mx - prev_cx, my - prev_cy
                    pred[id_] = (
                        prev_cx + dx * cos_b + dy * sin_b,
                        prev_cy - dx * sin_b + dy * cos_b,
                    )
                centers_for_beta = pred
                predicted_only = True
            beta, q_m = _beta_из_меток(centers_for_beta, cx, cy, углы, prev_beta)
            if predicted_only and beta is not None:
                q_m *= 0.55  # предсказание слабее детекции
            if beta is not None:
                q = 0.35 * disk_score + 0.65 * q_m
            else:
                # круг без β: Q следует за disk_score (плохой круг → низкий Q → recovery)
                q = 0.55 * disk_score + 0.15
            if beta is None and prev_beta is not None and disk_score >= 0.45:
                beta = prev_beta + prev_omega * dt
                q = max(q, 0.38)
        elif len(centers) >= 2:
            kab = _kabsch_уточнение(centers, sides, раскладка, r_m_yaml)
            if kab is not None:
                cx, cy, beta, мм_на_px = kab
                q = 0.4
                beta = _развернуть_к(prev_beta, beta)
                if prev_r:
                    k.R_диска_px = prev_r
        elif prev_cx is not None and prev_cy is not None and prev_r is not None:
            # нет диска и меток — держим позу (хвост не рвём)
            cx, cy, R_px = prev_cx, prev_cy, prev_r
            мм_на_px = R_мм / R_px
            k.R_диска_px = R_px
            beta = (prev_beta + prev_omega * dt) if prev_beta is not None else None
            q = 0.2

        if cx is not None and cy is not None and мм_на_px is not None:
            k.cx_px = cx
            k.cy_px = cy
            k.мм_на_px = мм_на_px
            k.beta_рад = beta
            k.quality = float(q)
            low_q_streak = low_q_streak + 1 if q < 0.40 else 0
            if k.R_диска_px:
                prev_r = k.R_диска_px
            # ω из β
            if beta is not None and prev_beta is not None:
                dβ = _развернуть_к(prev_beta, beta) - prev_beta
                prev_omega = 0.7 * prev_omega + 0.3 * (dβ / dt)
            prev_cx, prev_cy = cx, cy
            if beta is not None:
                prev_beta = beta
            if centers:
                prev_centers = dict(centers)
            elif low_q_streak > 30:
                prev_centers = {}

        кадры.append(k)
        i += 1
        if прогресс_каждые and i % прогресс_каждые == 0:
            print(f"  кадр {i}/{n_frames or '?'}…")

    cap.release()
    info = {
        "fps": fps,
        "n_frames": len(кадры),
        "width": w,
        "height": h,
        "путь": str(path),
        "метод": "диск+метки",
    }
    return кадры, info


def привязать_метры(
    кадры: list[КадрПоза],
    *,
    окно_нуля_с: float = 2.0,
) -> tuple[list[КадрПоза], dict[str, Any]]:
    """Y,Z в метрах: нуль — медиана центра за первые окно_нуля_с."""
    good = [k for k in кадры if k.cx_px is not None and k.мм_на_px is not None]
    if not good:
        return кадры, {"origin": None, "доля_трека": 0.0}

    # для нуля предпочитаем кадры с метками (уверенный β не обязателен)
    preferred = [k for k in good if k.n_меток >= 1 and k.quality >= 0.3]
    base = preferred if preferred else good

    t0 = base[0].t
    early = [k for k in base if k.t <= t0 + окно_нуля_с]
    if not early:
        early = base[: max(1, len(base) // 20)]

    мм_на_px = float(np.median([k.мм_на_px for k in early if k.мм_на_px]))
    ox = float(np.median([k.cx_px for k in early]))
    oy = float(np.median([k.cy_px for k in early]))

    betas = []
    last = None
    for k in кадры:
        if k.beta_рад is None:
            betas.append(None)
            continue
        b = _развернуть_к(last, k.beta_рад)
        betas.append(b)
        last = b

    for k, b_unw in zip(кадры, betas):
        if k.cx_px is None:
            continue
        k.Y_м = (k.cx_px - ox) * мм_на_px / 1000.0
        k.Z_м = -(k.cy_px - oy) * мм_на_px / 1000.0
        k.beta_рад = b_unw
        k.мм_на_px = мм_на_px

    n_valid = sum(1 for k in кадры if k.Y_м is not None)
    meta = {
        "origin_px": [ox, oy],
        "мм_на_px": мм_на_px,
        "доля_трека": n_valid / max(len(кадры), 1),
        "окно_нуля_с": окно_нуля_с,
    }
    return кадры, meta
