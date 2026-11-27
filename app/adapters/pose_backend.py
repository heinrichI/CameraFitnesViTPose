"""Input Port для распознавания поз (чистый Python, без torch).

Слой domain и GUI знают только этот интерфейс (DIP): конкретный бэкенд
(variant A — transformers) собирается в composition root (main.py) и
инжектится в VideoWorker. Замена бэкенда — одна строка в main.py.

Контракт:
* detect(frame_bgr) -> list[PersonPose] (отсортировано по убыванию area;
  человек один — берём [0]);
* все координаты — в пикселях ИСХОДНОГО кадра (1080p);
* ошибки инференса НЕ выбрасываются наружу: возвращается [] (worker
  продолжит работать, человек просто «не найден» на этом кадре).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

import numpy as np

from ..domain.dto import PersonPose


class PoseBackend(ABC):
    """Рассчитывает позы людей на кадре BGR (numpy)."""

    def warmup(self) -> None:
        """Разогрев (аллокации CUDA, JIT). Вызывается один раз в потоке воркера.
        По умолчанию — noop."""

    @abstractmethod
    def detect(self, frame_bgr: np.ndarray) -> List[PersonPose]:
        """Один кадр -> список поз (пусто, если человек не найден или ошибка)."""

    def close(self) -> None:
        """Освобождение ресурсов (по умолчанию — noop)."""