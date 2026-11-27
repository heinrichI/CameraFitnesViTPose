"""RestrictedExerciseTracker — алгоритмическое ядро приложения (домен).

Поток данных на один кадр (worker только пересылает; логика здесь):
    PersonPose (DTO от PoseBackend)
      -> One-Euro-сглаживание валидных точек (conf >= kp_conf; Правило 3:
         галлюцинации модели на скрытых точках гасим фильтром)
      -> для КАЖДОГО ExerciseSpec: значение сигнала по цепочке якорей
         (первый резолвящийся сигнал на сторону, валидные стороны усредняются;
         для «спуска» — автонормировка на исходное стоящее расстояние)
      -> AngleCycleFSM (гистерезис + мин. удержание) -> счётчики
      -> событие EVENT_GOAL (однократно), когда ВСЕ упражнения достигли цели

Приложение масштабируется на произвольное число упражнений: новое
упражнение = новая спецификация в app/domain/specs.py (build_exercise_specs).
Класс не знает про Qt/OpenCV/torch/serial — только DTO и math.
"""
from __future__ import annotations

import statistics
from typing import Dict, List, Optional, Tuple

from .dto import (
    AppConfig, ExerciseEvent, FrameStats, PersonPose,
    EVENT_GOAL, EVENT_REP, ExerciseStat,
)
from .fsm import AngleCycleFSM
from .geometry import angle_at_vertex
from .one_euro import KeypointSmoother
from .specs import Anchor, AngleSpec, DescentSignal, ExerciseSpec, build_exercise_specs

Point = Tuple[float, float]


class RestrictedExerciseTracker:
    """Обработка позы: сглаживание → углы → FSM → события. Общее на N упражнений."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self._smoother = KeypointSmoother(cfg.one_euro_min_cutoff,
                                          cfg.one_euro_beta,
                                          cfg.one_euro_d_cutoff)
        self.specs: List[ExerciseSpec] = build_exercise_specs(cfg)
        self.fsms: Dict[str, AngleCycleFSM] = {
            s.name: AngleCycleFSM(
                name=s.name, high_label=s.high_label, low_label=s.low_label,
                high_thresh=s.high_thresh, low_thresh=s.low_thresh,
                hold_ms=cfg.fsm_hold_ms, goal=s.goal,
                max_pause_ms=cfg.fsm_max_pause_ms,
            )
            for s in self.specs
        }
        self._done_sent = False
        self._frame_h_cache = 1080.0
        self._angle_cache: Dict[str, float] = {}   # name -> последнее значение сигнала
        # Автонормировка «спуска»: name -> базовое (стоя) расстояние и буфер калибровки
        self._descent_base: Dict[str, float] = {}
        self._descent_buf: Dict[str, List[float]] = {}

    # ------------------------------------------------------------------ API
    def reset(self) -> None:
        """Новая сессия: обнулить счётчики, FSM, сглаживание, флаг DONE."""
        self._smoother.reset()
        for fsm in self.fsms.values():
            fsm.reset()
        self._done_sent = False
        self._angle_cache.clear()
        self._descent_base.clear()
        self._descent_buf.clear()

    @property
    def done_sent(self) -> bool:
        return self._done_sent

    def process(self, pose: Optional[PersonPose], frame_height: int,
                t_ms: float) -> List[ExerciseEvent]:
        """Обработать кадр. Возвращает события (rep / goal).

        :param pose: поза крупнейшего человека (None — человек не найден);
        :param frame_height: высота кадра, px (нужна для «линии опоры»);
        :param t_ms: монотонное время кадра, мс.
        """
        if frame_height > 0:
            self._frame_h_cache = float(frame_height)

        paused = pose is None
        kps: Dict[str, object] = {}
        if pose is not None:
            kps = self._smooth(pose, t_ms)

        # 1) значения сигналов по всем упражнениям
        values: Dict[str, Optional[float]] = {}
        for spec in self.specs:
            angle = None if paused else self._exercise_value(spec, kps)
            if angle is not None and spec.descent:
                angle = self._normalize_descent(spec.name, angle)
            values[spec.name] = angle
            if angle is not None:
                self._angle_cache[spec.name] = angle

        # 2) замок «присед vs отжимания»: когда человек В приседе (спуск ниже
        #    порога «СЕД»), отжимания физически невозможны — но руки за спиной
        #    меняют угол Плечо-Локоть-Таз при опускании таза, и FSM отжиманий
        #    засчитывает присед как повторение. Во время приседа в FSM
        #    отжиманий подаём None (пауза; долгая пауза сбрасывает переход).
        squat_spec = next((s for s in self.specs if s.name == "squat"), None)
        sq_val = values.get("squat")
        squatting = (squat_spec is not None and sq_val is not None
                     and sq_val < squat_spec.low_thresh)

        events: List[ExerciseEvent] = []
        for spec in self.specs:
            angle = values[spec.name]
            if spec.name == "pushup" and squatting:
                angle = None
            fsm = self.fsms[spec.name]
            if fsm.update(angle, t_ms):
                events.append(ExerciseEvent(EVENT_REP, spec.name, fsm.count))

        # контур завершён: ВСЕ упражнения достигли цели -> DONE (однократно)
        if (not self._done_sent and self.specs
                and all(f.complete for f in self.fsms.values())):
            self._done_sent = True
            events.append(ExerciseEvent(EVENT_GOAL))
        return events

    def stats_snapshot(self, pose: Optional[PersonPose], fps: float) -> FrameStats:
        """Снимок состояния для GUI (вызывать после process())."""
        paused = pose is None
        ex_stats: Dict[str, ExerciseStat] = {}
        for spec in self.specs:
            fsm = self.fsms[spec.name]
            ex_stats[spec.name] = ExerciseStat(
                name=spec.name, title=spec.title,
                count=fsm.count, goal=fsm.goal,
                state=fsm.display_state(paused),
                angle=self._angle_cache.get(spec.name, 0.0),
                unit="×" if spec.descent else "°",
            )
        return FrameStats(
            fps=fps,
            person_found=pose is not None,
            goal_achieved=self._done_sent,
            exercises=ex_stats,
        )

    # ------------------------------------------------------------ internals
    def _normalize_descent(self, name: str, raw: float) -> Optional[float]:
        """Нормировка «спуска»: доля от исходного (стоя) расстояния, 1.0 = СТОЯ.

        Автокалибровка: 30 валидных (>0 px) замеров -> медиана = базовое
        значение (сессию человек начинает в положении СТОЯ). Нулевые
        замеры — галлюцинации модели (лодыжка «выше» таза) — отбрасываются;
        если базовое значение вырождено (< 40 px), калибровка продолжается
        скользящим окном. Дальше базовое значение не убывает — камера может
        «подойти» (растёт масштаб кадра).
        """
        base = self._descent_base.get(name)
        if base is not None:
            if raw > base:
                self._descent_base[name] = raw
                base = raw
            return raw / base if base > 0.0 else None

        buf = self._descent_buf.setdefault(name, [])
        if raw > 0.0:
            buf.append(raw)
            if len(buf) > 300:  # скользящее окно калибровки
                del buf[:len(buf) - 300]
        if len(buf) < 30:
            return None  # ещё калибруемся: FSM ждёт (пауза)
        base = statistics.median(buf)
        if base < 40.0:  # вырождено: всё ещё галлюцинации — продолжаем
            return None
        self._descent_base[name] = base
        return raw / base

    def _smooth(self, pose: PersonPose, t_ms: float) -> Dict[str, object]:
        """One-Euro-сглаживание валидных точек.

        Возвращает dict name -> (x, y) для точек с conf >= kp_conf.
        Невалидные точки не прогоняются через фильтр (их «запомненные»
        позиции сохраняются, но в сигнал не участвуют).
        """
        t = t_ms / 1000.0
        out: Dict[str, object] = {}
        for name, kp in pose.keypoints.items():
            if kp.conf < self.cfg.kp_conf:
                continue
            xy = self._smoother.smooth_xy(name, kp.x, kp.y, t)
            if xy is not None:
                out[name] = xy  # type: ignore[assignment]
        return out

    def _resolve_anchor(self, anchor: Anchor, kps: Dict[str, object],
                        frame_h: float) -> Optional[Point]:
        """Якорь -> точка в пикселях кадра (None, если не резолвится)."""
        if anchor.kind == "kp":
            return kps.get(anchor.name)
        if anchor.kind == "support_line":
            # x — от сопряжённого сустава (напр., локтя), y — «линия опоры»
            ref = kps.get(anchor.name)
            if ref is None:
                return None
            return (ref[0], self.cfg.support_line_frac * frame_h)  # type: ignore[index]
        return None

    def _signal_value(self, sig, kps: Dict[str, object],
                      frame_h: float) -> Optional[float]:
        """Один сигнал (угол или спуск) -> значение или None (неразрешим)."""
        pts = [self._resolve_anchor(a, kps, frame_h) for a in sig.anchors]
        if any(p is None for p in pts):
            return None
        if isinstance(sig, AngleSpec):
            return angle_at_vertex(pts[0], pts[1], pts[2])
        # DescentSignal: вертикальное расстояние body->floor (px), >0
        return max(0.0, pts[1][1] - pts[0][1])

    def _exercise_value(self, ex: ExerciseSpec, kps: Dict[str, object]) -> Optional[float]:
        """Значение сигнала упражнения: по каждой стороне — первый резолвящийся
        сигнал из цепочки; валидные стороны усредняются. None — нет валидных сторон."""
        vals = []
        frame_h = self._frame_h_cache
        for chain in ex.side_chains:
            for sig in chain:
                v = self._signal_value(sig, kps, frame_h)
                if v is not None:
                    vals.append(v)
                    break
        if not vals:
            return None
        return sum(vals) / len(vals)