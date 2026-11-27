"""Отрисовка поверх кадра: скелет, «линия опоры», HUD.

Рисуем ТОЛЬКО используемые суставы (Правило 1 ТЗ: без кистей/пальцев).
Точки с conf < kp_conf — не рисуем (не захламляем кадр галлюцинациями).
Вход: кадр BGR + PersonPose + FrameStats; выход: новый кадр (BGR).
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from ..domain.dto import (
    AppConfig, FrameStats, PersonPose, SKELETON_EDGES, USED_KEYPOINTS,
)

# --- цвета (BGR) -------------------------------------------------------------
C_POINT = (60, 220, 60)     # валидный сустав — зелёный
C_EDGE = (60, 160, 60)      # связь — тускло-зелёный
C_LINE = (255, 180, 0)      # «линия опоры» — оранжевая
C_HUD_BG = (40, 40, 40)
C_HUD = (255, 255, 255)
C_HUD_OK = (80, 255, 80)
C_HUD_WARN = (80, 80, 255)

_HUD_X, _HUD_Y = 12, 12
_HUD_LINE_H = 24
_HUD_FONT = cv2.FONT_HERSHEY_SIMPLEX
_HUD_SCALE = 0.55
_HUD_THICK = 1


def draw(frame_bgr: np.ndarray, person: Optional[PersonPose],
         stats: Optional[FrameStats], cfg: AppConfig) -> np.ndarray:
    """Кадр + скелет + линия опоры + HUD -> новый кадр BGR."""
    out = frame_bgr

    if person is not None:
        _draw_skeleton(out, person, cfg)
    if cfg.pushup_angle_mode == "support_line":
        _draw_support_line(out, cfg)

    if stats is not None:
        _draw_hud(out, stats)
    return out


# ------------------------------------------------------------------ скелет
def _draw_skeleton(frame: np.ndarray, person: PersonPose, cfg: AppConfig) -> None:
    h, w = frame.shape[:2]
    pts = {}
    for name in USED_KEYPOINTS:
        kp = person.keypoints.get(name)
        if kp is None or kp.conf < cfg.kp_conf:
            continue
        x, y = int(kp.x), int(kp.y)
        if 0 <= x < w and 0 <= y < h:
            pts[name] = (x, y)
    # связи
    for a, b in SKELETON_EDGES:
        if a in pts and b in pts:
            cv2.line(frame, pts[a], pts[b], C_EDGE, 2)
    # точки (сверху)
    for p in pts.values():
        cv2.circle(frame, p, 4, C_POINT, -1)


# ------------------------------------------------------------------ опорная линия
def _draw_support_line(frame: np.ndarray, cfg: AppConfig) -> None:
    h, w = frame.shape[:2]
    y = int(cfg.support_line_frac * h)
    cv2.line(frame, (0, y), (w, y), C_LINE, 2)
    cv2.putText(frame, "support line (bed)", (8, y - 6),
                _HUD_FONT, 0.45, C_LINE, 1)


# ------------------------------------------------------------------ HUD
def _draw_hud(frame: np.ndarray, stats: FrameStats) -> None:
    h, w = frame.shape[:2]
    lines = []

    # упражнения (динамический список — приложение масштабируется)
    for name, ex in stats.exercises.items():
        mark = "OK" if ex.count >= ex.goal else ""
        lines.append((
            f"{ex.title}: {ex.count}/{ex.goal} {mark}  [{ex.state}]  {ex.angle:.1f}{ex.unit}",
            C_HUD_OK if mark else C_HUD,
        ))

    # статус
    if stats.goal_achieved:
        lines.append(("ЦЕЛЬ ДОСТИГНУТА — DONE", C_HUD_OK))
    else:
        lines.append(("Человек: " + ("найден" if stats.person_found else "НЕ найден"),
                      C_HUD if stats.person_found else C_HUD_WARN))
    lines.append((f"FPS: {stats.fps:.1f}", C_HUD))

    # фон под текстом
    panel_w = _hud_text_width(lines) + 16
    panel_h = len(lines) * _HUD_LINE_H + 10
    panel_w = min(panel_w, w - _HUD_X - 4)
    panel_h = min(panel_h, h - _HUD_Y - 4)
    cv2.rectangle(frame, (_HUD_X, _HUD_Y),
                  (_HUD_X + panel_w, _HUD_Y + panel_h), C_HUD_BG, -1)

    y = _HUD_Y + 18
    for text, color in lines:
        if y + _HUD_LINE_H > h - 4:
            break
        cv2.putText(frame, text, (_HUD_X + 8, y),
                    _HUD_FONT, _HUD_SCALE, color, _HUD_THICK)
        y += _HUD_LINE_H


def _hud_text_width(lines) -> int:
    return max((cv2.getTextSize(t, _HUD_FONT, _HUD_SCALE, _HUD_THICK)[0][0]
                for t, _ in lines), default=100)