"""Геометрия для углов (чистый Python, только math).

Координаты — пиксели кадра (y вниз). Угол ABC вычисляется между
векторами BA и BC; ориентация кадра (y вниз) на величину угла не влияет.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional, Tuple

Point = Tuple[float, float]


def dist(a: Point, b: Point) -> float:
    """Евклидово расстояние между точками."""
    return math.hypot(b[0] - a[0], b[1] - a[1])


def angle_at_vertex(a: Point, vertex: Point, c: Point) -> float:
    """Угол в градусах 0..180, вершина в `vertex` (угол a-vertex-c).

    Если какие-либо точки практически совпадают (вырожденный треугольник),
    возвращает 180.0 — «прямая», т.е. «расправленное» состояние: это
    безопасное значение, не вызывающее ложных переходов в FSM.
    """
    v1 = (a[0] - vertex[0], a[1] - vertex[1])
    v2 = (c[0] - vertex[0], c[1] - vertex[1])
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cos_a))


def first_valid(points: Iterable[Optional[Point]], min_n: int = 1) -> Optional[list]:
    """Первые min_n валидных (не-None) точек или None.

    Удобно для гибридов: ``first_valid([pt_ankle, pt_hip_fallback], 2)``.
    """
    out = []
    for p in points:
        if p is not None:
            out.append(p)
            if len(out) >= min_n:
                return out
    return None if len(out) < min_n else out