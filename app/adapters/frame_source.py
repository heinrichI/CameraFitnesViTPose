"""Источники кадров: камера (MJPG-режим) или MP4-файл (loop).

Абстракция нужна для отладки FSM без камеры: пользователь снимает MP4,
приложение проигрывает его по кругу. Интерфейс один — read_frame().

Почему здесь «режим» (fourcc), а не только разрешение
-------------------------------------------------------
Драйвер выбирает режим сам, и без явного FOURCC на c922 получается YUY2:
1280x720 -> 10 fps, 1920x1080 -> 5 fps (замерено в этом venv, OpenCV 5.0.0).
С явным MJPG те же разрешения дают 25-30 fps, а открытие занимает 0.5 с
вместо ~12 с. Порядок задаётся в camera_names.open_capture(): W/H/FOURCC
одним списком параметров open(), потому что последовательные set() в DirectShow
пересобирают поток и сбрасывают MJPG на YUY2 (opencv/opencv#9084).

Порядок бэкендов (Windows): DSHOW, затем MSMF. Раньше была обратная
очерёдность («MSMF даёт правильную ориентацию»), но на этой машине MSMF для
c922 бесполезен: isOpened()=True, а каждый read() блокируется на ~10 с и не
отдаёт кадров — отсюда и «чёрный экран» на 10-20 с при старте. Ориентацию
кадра по-прежнему можно получить, выбрав в настройках backend=msmf.

Все открытия/чтения/закрытия камер идут через camera_names.CAMERA_LOCK: две
нити, одновременно открывающие камеры в одном процессе, роняют его access
violation'ом внутри OpenCV/DirectShow (проверено дампом потоков).
"""
from __future__ import annotations

import logging
import platform
import threading
import time
from abc import ABC, abstractmethod
from typing import Optional

import cv2
import numpy as np

from ..domain.dto import AppConfig
from . import camera_names as cn
from .camera_names import CAMERA_LOCK, open_capture

_FRAME_BUDGET_S = 3.0   # сколько ждать (открытие + первый кадр) от бэкенда

log = logging.getLogger("frame_source")

_BACKEND_NAMES = {cv2.CAP_DSHOW: "DSHOW", cv2.CAP_MSMF: "MSMF"}
_BACKEND_IDS = {v: k for k, v in _BACKEND_NAMES.items()}


def _backends_for(preference: str = "auto",
                  hint: Optional[str] = None) -> list:
    """Порядок бэкендов: измеренный порядок, подсказка — ПОСЛЕДНЕЙ.

    Подсказку (какой бэкенд «сработал в прошлой сессии») раньше ставили первым.
    На этой машине это стоило 10 секунд старта: для c922 MSMF открывается, но
    read() блокируется ровно на 10 с и не отдаёт кадров, то есть подсказка из
    прошлой сессии только гарантировала пустое ожидание. Теперь hint — это
    запасной вариант в конце списка (на машинах, где DSHOW не работает).
    """
    if platform.system() != "Windows":
        return [-1]
    pref = (preference or "auto").strip().upper()   # ключи — "DSHOW"/"MSMF"
    if pref in _BACKEND_IDS:
        # явный выбор = только этот бэкенд. Тихий откат на другой дал бы кадр с
        # другой ориентацией/качеством, а пользователь выбирал осознанно
        return [_BACKEND_IDS[pref]]
    order = cn.probe_backends()              # DSHOW, затем MSMF (см. docstring)
    hint_id = _BACKEND_IDS.get((hint or "").strip().upper())
    if hint_id is not None and hint_id not in order:
        order.append(hint_id)
    return order


_COINIT_MULTITHREADED = 0x00000002


def _ensure_com_mta() -> None:
    """Инициализировать COM (MTA) в текущем потоке.

    MSMF-бэкенд OpenCV на Windows требует инициализированного COM-апартмента в
    потоке, где создаётся VideoCapture; без этого cv2 «тихо» не использует MSMF.
    Вызывать в том потоке, где открытая камера будет читать кадры.
    """
    if platform.system() != "Windows":
        return
    try:
        import ctypes
        ctypes.windll.ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
    except Exception:  # noqa: BLE001 — уже инициализирован/не критично
        pass


def _open_one(index: int, backend: int, width: int, height: int, fps: int,
              box: dict) -> bool:
    """Один бэкенд: открыться в режиме W/H/MJPG и дождаться первого кадра.

    Вызывается внутри CAMERA_LOCK и внутри daemon-потока с бюджетом (см.
    _try_open_camera). Возвращает True, если бэкенд отдал кадр.
    """
    _ensure_com_mta()
    cap, fourcc = open_capture(index, backend, width, height, fps=fps)
    if not cap.isOpened():
        try:
            cap.release()
        except Exception:  # noqa: BLE001
            pass
        return False
    box["opened"] = True
    # Камеру считаем открытой только после ПЕРВОГО РЕАЛЬНОГО КАДРА: «фантомные»
    # фильтры (OBS/ChromaCam/отключённые вебки) открываются и молчат.
    ok, frame = cap.read()
    if not ok or frame is None:
        box["cap_silent"] = cap      # открылась, но кадров пока нет
        return False
    box["cap"] = cap
    box["frame"] = frame
    box["fourcc"] = fourcc or cn.fourcc_name(cap)
    return True


def _try_open_camera(index: int, backends: list, width: int, height: int,
                     frame_budget_s: float = _FRAME_BUDGET_S,
                     fps: int = 30) -> dict:
    """Открыть камеру (по очереди бэкенды) и получить первый кадр за бюджет.

    На «фантомных» камерах и конструктор VideoCapture, и read() блокируются на
    десятки секунд — поэтому всё в daemon-потоке с тайм-аутом. Если не успели,
    поток остаётся «сидеть» в OpenCV со своим VideoCapture; процесс выход не
    блокирует (ждём его через camera_names.wait_pending_probes()).

    Возвращает box: opened, cap, frame, fourcc, cap_silent, backend.
    """
    box: dict = {"opened": False, "cap": None, "frame": None, "fourcc": "?",
                 "cap_silent": None, "backend": ""}

    def _opener() -> None:
        CAMERA_LOCK.acquire()      # одна «камерная» нить в процессе — за раз
        try:
            for backend in backends:
                if _open_one(index, backend, width, height, fps, box):
                    box["backend"] = _BACKEND_NAMES.get(backend, "default")
                    return
        except Exception:  # noqa: BLE001 — бэкенд мог и бросить
            pass
        finally:
            CAMERA_LOCK.release()

    t = threading.Thread(target=_opener, daemon=True)
    t.start()
    t.join(frame_budget_s)
    if t.is_alive():
        cn._register_thread(t)     # иначе зависший в DSHOW поток не даст выйти
        return box
    return box


class FrameSource(ABC):
    """Источник кадров: read_frame() -> BGR-кадр или None (источник иссяк/ошибка)."""

    @abstractmethod
    def read_frame(self) -> Optional[np.ndarray]:
        ...

    @abstractmethod
    def release(self) -> None:
        ...

    def is_file_loop(self) -> bool:
        return False


class CameraFrameSource(FrameSource):
    """Вебкамера: 1280x720 MJPG по умолчанию.

    Почему MJPG: без явного FOURCC драйвер берёт YUY2 — 720p это 10 fps,
    1080p 5 fps (пропускать движения счётом именно из-за этого). MJPG на c922:
    720p до 60 fps, 1080p 30 fps; модель работает на 256x192-кропах, поэтому
    разрешение важнее, чем точность сжатия.

    Камера считается открытой только после первого реального кадра; бэкенды
    пробуются по очереди (см. _backends_for). Если камера замолчала (её заняло
    другое приложение / драйвер перезапустился), revive_if_silent() открывает её
    заново — раньше это выглядело как «приложение показывает чёрный экран».
    """

    STALL_WARN_S = 2.0     # дольше — read() блокируется (признак мёртвого бэкенда)
    MISS_READS_LIMIT = 15  # сколько read() подряд без кадра = «камера молчит»

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720,
                 frame_budget_s: float = 10.0,
                 backend_hint: str | None = None,
                 backend: str = "auto", fps: int = 30) -> None:
        self._index = int(index)
        self.requested_size = (int(width), int(height))
        self._fps = int(fps)
        self._budget_s = float(frame_budget_s)
        self._backends = _backends_for(backend, backend_hint)
        self._cap = None
        self._last_frame = None
        self._backend_name = None   # бэкенд, который реально отдал кадр
        self._fourcc = "?"
        self.opened = False
        self.stall_s = 0.0          # сколько длился последний неудачный read()
        self._miss_reads = 0        # read() подряд без кадра (молчание потока)
        self._t_last_frame = time.monotonic()
        self._reopen_attempted = False
        self._open()

    # ------------------------------------------------------------- открытие
    def _open(self) -> None:
        box = _try_open_camera(self._index, self._backends,
                               self.requested_size[0], self.requested_size[1],
                               frame_budget_s=self._budget_s, fps=self._fps)
        silent = box.get("cap_silent")
        if silent is not None:          # открылась, но молчит — не держим
            try:
                with CAMERA_LOCK:
                    silent.release()
            except Exception:  # noqa: BLE001
                pass
        if box["cap"] is None:
            return
        self._cap = box["cap"]
        self._last_frame = box["frame"]
        self._backend_name = box["backend"]
        self._fourcc = box["fourcc"]
        self.opened = True
        self._miss_reads = 0
        self._t_last_frame = time.monotonic()
        log.info("камера %d: ok (%s, %sx%s, %s)", self._index,
                 self._backend_name, *self.actual_size(), self._fourcc)

    def revive_if_silent(self, after_s: float = 0.0,
                         warmup_s: float = 10.0) -> bool:
        """Открыть камеру заново, если поток перестал отдавать кадры.

        Возвращает True, если поток вернулся. Повторяется не более одного раза
        на источник: бесконечные переоткрытия только мешают (каждое — до
        warmup_s секунд).
        """
        if self._cap is None or self._reopen_attempted:
            return False
        if self._miss_reads < self.MISS_READS_LIMIT:
            return False
        self._reopen_attempted = True
        log.warning("камера %d не отдаёт кадры (%d read() подряд) — перекрываю "
                    "устройство", self._index, self._miss_reads)
        self._close_cap()
        self.opened = False
        box = _try_open_camera(self._index, self._backends,
                               self.requested_size[0], self.requested_size[1],
                               frame_budget_s=warmup_s, fps=self._fps)
        if box["cap"] is None:
            return False
        self._cap = box["cap"]
        self._last_frame = box["frame"]
        self._backend_name = box["backend"]
        self._fourcc = box["fourcc"]
        self.opened = True
        self._miss_reads = 0
        self._t_last_frame = time.monotonic()
        log.info("камера %d ожила (%s, %s)", self._index, self._backend_name,
                 self._fourcc)
        return True

    def _close_cap(self) -> None:
        if self._cap is not None:
            with CAMERA_LOCK:
                try:
                    self._cap.release()
                except Exception:  # noqa: BLE001
                    pass
            self._cap = None

    # ------------------------------------------------------------------ API
    @property
    def backend_used(self) -> str | None:
        """Имя бэкенда (DSHOW/MSMF/...), которым открыта камера (или None)."""
        return self._backend_name

    @property
    def fourcc(self) -> str:
        """Реальный кодек потока (MJPG/YUY2/...) — '?' пока не открылись."""
        return self._fourcc

    @property
    def silent(self) -> bool:
        """Открылась, но кадров не даёт (занята другим приложением / мёртвый
        бэкенд / «фантомный» фильтр).

        Молчание считается по ПУСТЫМ ПОПЫТКАМ ЧТЕНИЯ, а не по «давнего не было
        кадра»: пока грузятся модели (до ~120 с) кадры никто не запрашивает, и
        по часам это выглядело бы как смерть камеры — приложение зря перекрывало
        устройство прямо перед счётом (проверено живым прогоном).
        """
        return self._cap is not None and self._miss_reads >= self.MISS_READS_LIMIT

    def actual_size(self) -> tuple:
        if self._cap is None:
            return (0, 0)
        return (int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
                int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))

    def status_text(self) -> str:
        """Что написать в статусе: «камера 1: DSHOW, 1280x720, MJPG»."""
        if not self.opened:
            return f"камера {self._index}: не открылась"
        w, h = self.actual_size()
        return (f"камера {self._index}: {self._backend_name}, "
                f"{w}x{h}, {self._fourcc}")

    def read_frame(self) -> Optional[np.ndarray]:
        # первый вызов: отдаём кадр warmup'а, если он был
        if self._last_frame is not None:
            f = self._last_frame
            self._last_frame = None
            self._t_last_frame = time.monotonic()
            return f
        if self._cap is None:
            return None
        t0 = time.monotonic()
        ok, frame = self._cap.read()
        self.stall_s = time.monotonic() - t0
        if ok and frame is not None:
            self._miss_reads = 0
            self._t_last_frame = time.monotonic()
            return frame
        self._miss_reads += 1
        if self.stall_s >= self.STALL_WARN_S:
            # MSMF на некоторых камерах «не даёт кадр» именно так: read()
            # висит ровно 10 с. Без этой строки выглядит, что приложение зависло.
            log.warning("камера %d: read() блокировался %.1f с (%s) — "
                        "бэкенд, скорее всего, мёртв для этого устройства",
                        self._index, self.stall_s, self._backend_name)
        return None

    def release(self) -> None:
        self._close_cap()
        self.opened = False


class FileFrameSource(FrameSource):
    """MP4-файл с зацикливанием (для отладки позы по записи пользователя)."""

    def __init__(self, path: str) -> None:
        self._path = path
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise FileNotFoundError(f"Не удалось открыть видео: {path}")

    def is_file_loop(self) -> bool:
        return True

    def read_frame(self) -> Optional[np.ndarray]:
        ok, frame = self._cap.read()
        if not ok:
            # конец файла — перемотка в начало (loop)
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
            if not ok:
                return None
        return frame

    def release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None


def probe_cameras(max_index: int = 8, width: int = 1280, height: int = 720,
                  frame_budget_s: float = 4.0,
                  skip_index: int | None = None,
                  should_stop=None) -> list:
    """Перечислить камеры: имена/пути DirectShow + что реально дают кадры.

    Индексы НЕ «вслепую 0..7»: количество берётся из DirectShow-перечисления
    (+1 запас), иначеOpenCV орёт «can't be used to capture by index» и
    «raised unknown C++ exception» на несуществующих индексах, а скан длится
    минуты.

    ``skip_index`` — индекс камеры, которой сейчас владеет конвейер (UVC —
    эксклюзивный доступ: если проба откроет её, конвейер перестанет получать
    кадры — классическая причина «тёмного экрана» при старте).

    Возвращает list[dict]: index, ok, seen, width, height, backend, fourcc, fps,
    dark, stale, preview, name, path, vid, pid. Идентичность (name/path/vid/pid)
    — из DirectShow: порядок moniker'ов категории VideoInput совпадает с
    порядком индексов cv2.VideoCapture(..., CAP_DSHOW), поэтому имя привязано к
    индексу позиционно, а не «по количеству рабочих камер» (как это было с
    WinRT, где порядок и состав расходятся).
    """
    devices = cn._dshow_devices()
    results = cn.probe_cameras(max_index=max_index, budget_s=frame_budget_s,
                               width=width, height=height, devices=devices,
                               should_stop=should_stop)
    if skip_index is not None:
        results = [r for r in results if r["index"] != skip_index]
    return results


def identify_cameras_by_motion(indices: list,
                              budget_s: float = 2.5) -> dict:
    """«Показать, какая камера»: какой индекс реагирует на движение.

    Работает независимо от того, как ОС подписала устройство: открытие, 10
    кадров, сравнение. Индекс, где картинка двигается, и есть та камера, в
    которую смотрит пользователь.
    """
    return cn.identify_by_motion(indices, budget_s=budget_s)


def create_frame_source(cfg: AppConfig, backend_hints: dict | None = None) -> FrameSource:
    """Фабрика: источник кадров из конфигурации.

    ``backend_hints`` — {index: имя_бэкенда} из последней пробы (какой бэкенд
    реально работал для каждого индекса).
    """
    if cfg.source_type == "file":
        if not cfg.video_path:
            raise ValueError("source_type == 'file', но video_path не задан")
        return FileFrameSource(cfg.video_path)
    hint = (backend_hints or {}).get(cfg.camera_index)
    return CameraFrameSource(cfg.camera_index,
                             cfg.camera_width, cfg.camera_height,
                             backend_hint=hint,
                             backend=getattr(cfg, "camera_backend", "auto"),
                             fps=int(getattr(cfg, "camera_fps", 30)))
