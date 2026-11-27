"""Спецификации упражнений: геометрия угла и параметры FSM.

Новое упражнение в приложении = новый ExerciseSpec (якоря-суставы +
пороги + цель). Ядро трекера (domain/tracker.py) оперирует СПИСКОМ
спецификаций и работает с любым их числом; GUI строит панель динамически.

Якоря (Anchor):
* "kp"           — ключевая точка по имени (COCO-именование, «белый список»);
* "support_line" — «линия опоры»: точка (x_сопряжённой_точки, y_линии),
                   где y_линии = cfg.support_line_frac * высота_кадра
                   (плоскость кровати; x берётся от указанного сустава,
                   напр. локтя).
Сигналы (SignalSpec = AngleSpec | DescentSignal):
* AngleSpec      — тройка якорей (a, v, c): угол a-v-c (вершина v), градусы;
* DescentSignal  — «спуск тела к опорной точке»: вертикальное расстояние
                   body→floor в пикселях кадра (1.0 = исходное «стоя»);
                   корректен в любой проекции. Нормировка — в трекере.

side_chains — кортеж «цепочек на сторону»: для каждой стороны (L/R)
список сигналов в порядке приоритета; берётся первый резолвящийся,
валидные стороны усредняются.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple, Union

from .dto import AppConfig

# --- удобные конструкторы якорей -----------------------------------------


def kp(name: str):
    """Якорь: ключевая точка по имени (left_hip, right_elbow, ...)."""
    return Anchor("kp", name)


def line_x(name: str):
    """Якорь: «линия опоры» — x от сустава `name`, y = доля высоты кадра."""
    return Anchor("support_line", name)


@dataclass(frozen=True)
class Anchor:
    kind: str = "kp"
    name: str = ""


@dataclass(frozen=True)
class AngleSpec:
    """Угол a-v-c: якорь a, вершина v, якорь c (градусы)."""
    a: Anchor
    v: Anchor
    c: Anchor

    @property
    def anchors(self) -> Tuple[Anchor, ...]:
        return (self.a, self.v, self.c)


@dataclass(frozen=True)
class DescentSignal:
    """Спуск тела к опорной точке: y_floor - y_body (px кадра, >0).

    СТОЯ = расстояние велико (≈ исходное), СЕД = мало. Нормировка на
    исходное значение (автокалибровка по старту сессии) — в трекере.
    Работает в любой проекции (лицом/боком/спиной), в отличие от 2D-угла.
    """
    body: Anchor
    floor: Anchor

    @property
    def anchors(self) -> Tuple[Anchor, ...]:
        return (self.body, self.floor)


#: Любой сигнал, используемый в цепочке упражнения
SignalSpec = Union[AngleSpec, DescentSignal]


@dataclass(frozen=True)
class ExerciseSpec:
    name: str            # машинное имя: "squat" | "pushup" | ...
    title: str           # человекочитаемое: "Приседания" | "Отжимания"
    high_label: str      # подпись состояния HIGH (СТОЯ / ВВЕРХ)
    low_label: str       # ... LOW (СЕД / ВНИЗ)
    high_thresh: float   # значение > порога => HIGH (угол в градусах или доля спуска)
    low_thresh: float    # значение < порога => LOW
    goal: int            # цель по повторениям (0 — без цели)
    side_chains: Tuple[Tuple[SignalSpec, ...], ...] = field(default=tuple)

    @property
    def descent(self) -> bool:
        """Сигнал упражнения — «спуск» (требуется автонормировка в трекере)."""
        return bool(self.side_chains) and \
            isinstance(self.side_chains[0][0], DescentSignal)


# --- фабрики спецификаций из AppConfig ------------------------------------

def _squat_chains(signal: str, mode: str) -> Tuple[Tuple[SignalSpec, ...], ...]:
    """Цепочки приседа по сторонам.

    signal: "descent" — таз→лодыжка (любая проекция) | "angle" — 2D-угол
            (только боковой ракурс): (a) таз-колено-лодыжка, (b) плечо-таз-колено.
    mode (для "angle"): "ankle" (только a) | "shoulder" (только b) | "hybrid" (a, фолбэк b).
    """
    if signal == "descent":
        return (
            (DescentSignal(kp("left_hip"), kp("left_ankle")),),
            (DescentSignal(kp("right_hip"), kp("right_ankle")),),
        )
    left, right = [], []
    if mode in ("hybrid", "ankle"):
        left.append(AngleSpec(kp("left_hip"), kp("left_knee"), kp("left_ankle")))
        right.append(AngleSpec(kp("right_hip"), kp("right_knee"), kp("right_ankle")))
    if mode in ("hybrid", "shoulder"):
        left.append(AngleSpec(kp("left_shoulder"), kp("left_hip"), kp("left_knee")))
        right.append(AngleSpec(kp("right_shoulder"), kp("right_hip"), kp("right_knee")))
    return (tuple(left), tuple(right))


def _pushup_chains(mode: str) -> Tuple[Tuple[SignalSpec, ...], ...]:
    """Цепочки отжиманий (человек стоит у кровати, руки за спиной, упор в кровать).

    (a) плечо-локоть-таз; (b) плечо-локоть-«линия опоры» (плоскость кровати).
    """
    left, right = [], []
    if mode == "support_line":
        left.append(AngleSpec(kp("left_shoulder"), kp("left_elbow"), line_x("left_elbow")))
        right.append(AngleSpec(kp("right_shoulder"), kp("right_elbow"), line_x("right_elbow")))
    else:  # "hip"
        left.append(AngleSpec(kp("left_shoulder"), kp("left_elbow"), kp("left_hip")))
        right.append(AngleSpec(kp("right_shoulder"), kp("right_elbow"), kp("right_hip")))
    return (tuple(left), tuple(right))


def build_exercise_specs(cfg: AppConfig) -> list:
    """Список спецификаций упражнений из конфигурации.

    Точка расширения: сюда добавляется новое упражнение (новый ExerciseSpec).
    """
    # Присед: пороги зависят от типа сигнала (descent — доли, angle — градусы)
    if cfg.squat_signal == "descent":
        squat_hi, squat_lo = cfg.squat_stand_frac, cfg.squat_sit_frac
    else:
        squat_hi, squat_lo = cfg.squat_stand_deg, cfg.squat_sit_deg
    return [
        ExerciseSpec(
            name="squat", title="Приседания",
            high_label="СТОЯ", low_label="СЕД",
            high_thresh=squat_hi, low_thresh=squat_lo,
            goal=cfg.squat_goal,
            side_chains=_squat_chains(cfg.squat_signal, cfg.squat_angle_mode),
        ),
        ExerciseSpec(
            name="pushup", title="Отжимания",
            high_label="ВВЕРХ", low_label="ВНИЗ",
            high_thresh=cfg.pushup_up_deg, low_thresh=cfg.pushup_down_deg,
            goal=cfg.pushup_goal,
            side_chains=_pushup_chains(cfg.pushup_angle_mode),
        ),
    ]