"""FSM циклического упражнения: два предела + мёртвая зона.

Модель (общая для приседа и отжиманий):
    угол велик (выше HIGH)  -> состояние HIGH   (СТОЯ  / ВВЕРХ)
    угол мал  (ниже LOW)    -> состояние LOW    (СЕД   / ВНИЗ)
    между порогами          -> состояние не меняется (гистерезис)

Реализация:
* **гистерезис** — разные пороги входа в HIGH и LOW (по ТЗ: >160° / <90°),
  мёртвая зона между ними исключает дребезг на границе;
* **минимальное удержание** — после пересечения порога новое состояние
  подтверждается только если порог превышен непрерывно `hold_ms` (ТЗ:
  «переход ... с минимальным временем удержания состояния»);
* **пауза** — `angle is None` (человек не найден / точки невалидны):
  состояние и отсчёт удержания замораживаются, но цикл НЕ сбрасывается;
* **реп** — полный цикл HIGH -> LOW -> HIGH (и наоборот для «вниз-верх»):
  для нашей геометрии реп засчитывается при возвращении в HIGH после LOW;
* **COMPLETE** — достигнута цель (goal reps): FSM уходит в состояние
  завершения и больше не считает (контур завершён, DONE отправлен).

Класс намеренно примитивен (конкретный, без ABC) — одна реализация,
анти-оверабстракция.
"""
from __future__ import annotations

from typing import Optional

STATE_HIGH = "HIGH"
STATE_LOW = "LOW"
STATE_PAUSE = "PAUSE"      # informational: нет валидного угла
STATE_COMPLETE = "COMPLETE"
STATE_UNKNOWN = "UNKNOWN"  # старт сессии: ждём первое валидное наблюдение


class AngleCycleFSM:
    """Цикл по углу с гистерезисом, удержанием и счётчиком репов.

    :param name:          «squat» | «pushup» (для подписей и событий)
    :param high_label:    человекочитаемое имя HIGH (СТОЯ / ВВЕРХ)
    :param low_label:     ... LOW (СЕД / ВНИЗ)
    :param high_thresh:   угол > high_thresh => HIGH
    :param low_thresh:    угол < low_thresh => LOW
    :param hold_ms:       мин. время удержания порога перед подтверждением перехода, мс
    :param goal:          цель по репам (0 — без цели)
    :param max_pause_ms:  пауза дольше этого сбрасывает переход в работе
                          (человек ушёл с камеры); короткие «мигания» сигнала
                          модельного происхождения переход переживает
    """

    def __init__(self, name: str, high_label: str, low_label: str,
                 high_thresh: float, low_thresh: float,
                 hold_ms: float = 200.0, goal: int = 0,
                 max_pause_ms: float = 2500.0) -> None:
        self.name = name
        self.high_label = high_label
        self.low_label = low_label
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh)
        self.hold_ms = float(hold_ms)
        self.goal = int(goal)
        self.max_pause_ms = float(max_pause_ms)

        self.state: str = STATE_UNKNOWN
        self.count: int = 0
        self._pending: Optional[str] = None   # состояние, «докурящееся»
        self._pending_since: Optional[float] = None  # t (мс) начала удержания
        self._pause_since: Optional[float] = None    # t (мс) начала текущей паузы

    # ------------------------------------------------------------------ API
    def reset(self) -> None:
        """Новая сессия: обнулить счётчик и состояние."""
        self.state = STATE_UNKNOWN
        self.count = 0
        self._pending = None
        self._pending_since = None
        self._pause_since = None

    @property
    def complete(self) -> bool:
        return self.state == STATE_COMPLETE

    def display_state(self, paused: bool) -> str:
        """Подпись для GUI."""
        if self.state == STATE_COMPLETE:
            return "ГОТОВО"
        if paused:
            return "ПАУЗА"
        if self.state == STATE_HIGH:
            return self.high_label
        if self.state == STATE_LOW:
            return self.low_label
        return "—"

    def update(self, angle: Optional[float], t_ms: float) -> Optional[bool]:
        """Шаг FSM.

        :param angle: текущий (уже сглаженный) угол в градусах, либо None = пауза
                      (человек/точки не найдены);
        :param t_ms:  время кадра, мс (монотонный таймер воркера);
        :return:      True, если засчитано повторение (полный цикл LOW->HIGH);
                      None в остальных случаях.
        """
        if self.state == STATE_COMPLETE:
            return None

        # --- пауза: замораживаем, не сбрасываем --------------------------------
        # Короткие «мигания» сигнала (модель периодически теряет сустав на
        # сложной позе) не должны убивать переход в работе: pending держим,
        # пока пауза короче max_pause_ms. Более длинная пауза — сброс
        # (человек ушёл с камеры; старое pending применить нельзя).
        if angle is None:
            if self._pause_since is None:
                self._pause_since = t_ms
            if (self._pending is not None
                    and t_ms - self._pause_since > self.max_pause_ms):
                self._pending = None
                self._pending_since = None
            return None
        self._pause_since = None

        # --- определяем целевое состояние по порогу ----------------------------
        if angle > self.high_thresh:
            target = STATE_HIGH
        elif angle < self.low_thresh:
            target = STATE_LOW
        else:
            return None  # мёртвая зона: держим текущее состояние

        # --- первый валидный замер: фиксируем стартовую позу без репа ----------
        if self.state == STATE_UNKNOWN:
            self.state = target
            self._pending = None
            return None

        if target == self.state:
            self._pending = None
            self._pending_since = None
            return None

        # --- удержание: подтверждаем переход через hold_ms ---------------------
        # (при hold_ms == 0 переход подтверждается в том же кадре)
        if self._pending != target:
            self._pending = target
            self._pending_since = t_ms

        if self._pending_since is None:
            return None
        if t_ms - self._pending_since < self.hold_ms:
            return None

        # переход подтверждён
        self._pending = None
        self._pending_since = None
        rep = False
        if target == STATE_HIGH and self.state == STATE_LOW:
            # полный цикл LOW->HIGH: засчитали повторение
            self.count += 1
            rep = True
        self.state = target

        # цель достигнута -> COMPLETE (один раз за сессию)
        if self.goal > 0 and self.count >= self.goal:
            self.state = STATE_COMPLETE
        return rep if rep else None