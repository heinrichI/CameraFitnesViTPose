"""One-Euro filter — жесткое сглаживание координат ключевых точек.

Правило 3 ТЗ: «модель галлюцинирует координаты на скрытых точках (за
фиксаторами)» — One-Euro гасит высокочастотный шум/рычание, не внося
заметной задержки на реальных движениях.

Реализация — классическая (Casiez et al., 2012): low-pass фильтрация
производной + low-pass значения с адаптивным срезом:
    alpha(cutoff, dt) = 1 / (1 + tau/dt),  tau = 1 / (2*pi*cutoff)
    cutoff_eff = min_cutoff + beta * |dx/dt|
Чем быстрее движение — тем «прозрачнее» фильтр (меньше сглаживания).

Здесь фильтр скалярный; для пары (x, y) создаются два экземпляра.
Модуль чистый (только math) — полностью покрывается юнит-тестами на CPU.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

TWO_PI = 2.0 * math.pi


class OneEuroFilter:
    """Скалярный One-Euro фильтр.

    :param min_cutoff: минимальная частота среза (Гц). Меньше — «липче».
    :param beta:      коэффициент скорости: больше — меньше лага на резких
                      движениях (цена — больший шум на покое).
    :param d_cutoff:  частота среза для производной.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.5, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: Optional[float] = None   # предыдущее НАБЛЮДЕНИЕ (для производной)
        self._x_hat: Optional[float] = None    # предыдущее СГЛАЖЕННОЕ (память фильтра)
        self._xd_prev: float = 0.0             # сглаженная производная
        self._t_prev: Optional[float] = None

    # --- математика -------------------------------------------------------
    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (TWO_PI * max(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / dt)

    # --- API --------------------------------------------------------------
    def reset(self) -> None:
        self._x_prev = None
        self._x_hat = None
        self._xd_prev = 0.0
        self._t_prev = None

    def update(self, x: float, t: float) -> float:
        """Пропустить новое наблюдение x (в момент t, сек). Возвращает сглаженное.

        Первый вызов «обнуляет» фильтр и возвращает x как есть (фильтру нечего
        сглаживать). Отрицательные/нулевые dt (скачок таймера) защищены.
        """
        x = float(x)
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x
            self._x_hat = x
            self._xd_prev = 0.0
            self._t_prev = t
            return x

        dt = t - self._t_prev
        if dt <= 0.0:
            # Повторный кадр с тем же таймстампом: возвращаем текущее сглаженное
            if self._x_hat is None:
                self._x_hat = x
                self._x_prev = x
            return self._x_hat

        dx = (x - self._x_prev) / dt
        # 1) сглаживаем производную
        a_d = self._alpha(self.d_cutoff, dt)
        self._xd_prev = a_d * dx + (1.0 - a_d) * self._xd_prev
        # 2) адаптивный срез для значения: IIR low-pass от ПРЕДЫДУЩЕГО ВЫХОДА
        a = self._alpha(self.min_cutoff + self.beta * abs(self._xd_prev), dt)
        x_hat = a * x + (1.0 - a) * self._x_hat

        self._x_prev = x
        self._x_hat = x_hat
        self._t_prev = t
        return x_hat

    @property
    def last(self) -> Optional[float]:
        """Последнее сглаженное значение (None, если фильтр не получал данных)."""
        return self._x_hat


class KeypointSmoother:
    """Пары One-Euro-фильтров (x, y) для каждого имени ключевой точки.

    Правило 3: сглаживаем ВСЕ используемые суставы, включая лодыжки —
    на скрытых точках модель «рычит», и именно этот шум гасим.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.5, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._filters: Dict[str, tuple] = {}  # name -> (filter_x, filter_y)

    def _pair(self, name: str) -> tuple:
        pair = self._filters.get(name)
        if pair is None:
            pair = (OneEuroFilter(self.min_cutoff, self.beta, self.d_cutoff),
                    OneEuroFilter(self.min_cutoff, self.beta, self.d_cutoff))
            self._filters[name] = pair
        return pair

    def reset(self) -> None:
        self._filters.clear()

    def smooth_xy(self, name: str, x: float, y: float, t: float) -> Optional[tuple]:
        """Сгладить координаты; (x_hat, y_hat). None, если точка не получала данных."""
        fx, fy = self._pair(name)
        xh = fx.update(x, t)
        yh = fy.update(y, t)
        return xh, yh