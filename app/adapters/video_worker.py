"""VideoWorker — QThread-«насос» (адаптер, не домен).

Цикл: FrameSource -> PoseBackend.detect -> tracker.process (ДОМЕН) ->
drawing -> Qt-сигнал в GUI. Воркер НЕ знает, какие углы и какие FSM —
всю логику считает RestrictedExerciseTracker (app/domain/tracker.py).

Поточность:
* модели (torch/CUDA) создаются и живут в этом потоке (CUDA-контекст
  привязан к потоку создания);
* GUI получает только numpy-кадр и dataclass FrameStats (безопасно через
  Qt-сигналы);
* backpressure: пока GUI не «потребил» предыдущий кадр, новые не шлём
  (но обработку продолжаем — счётчики не отстают);
* сессия (Старт/Стоп): до Старт — предпросмотр без подсчёта.

Событие DONE (Arduino): GUI реагирует на переход stats.goal_achieved
в True (однократно за сессию) — см. MainWindow.
"""
from __future__ import annotations

import logging
import time

from PySide6.QtCore import QThread, Signal

from ..domain.dto import AppConfig, EVENT_REP, FrameStats
from ..domain.tracker import RestrictedExerciseTracker
from .drawing import draw
from .frame_source import CameraFrameSource, create_frame_source
from .pose_backend import PoseBackend
from .transformers_backend import TransformersPoseBackend

log = logging.getLogger(__name__)

# Сколько секунд тишины в потоке камеры считаются фатальными. Раньше лимит был
# «30 пустых read() подряд»: при молчащем MSMF это ~30×10 с блокировок, а при
# живом, но переклинившем USB — мгновенная смерть сессии с текстом «Камера
# перестала отдавать кадры» (и приложение стояло с чёрным экраном).
_CAMERA_GIVEUP_S = 10.0
_NO_PERSON_HINT_S = 4.0   # через сколько секунд пустого кадра подсказать про кадр


def _backend_hints_from_cfg(cfg) -> dict:
    """{index: "MSMF"|"DSHOW"} из конфига (последняя проба камер)."""
    s = getattr(cfg, "camera_backend_hints", "") or ""
    if not s:
        return {}
    try:
        import json
        d = json.loads(s)
        return {int(k): v for k, v in d.items() if isinstance(v, str)}
    except Exception:  # noqa: BLE001
        return {}


def _default_backend_factory(cfg: AppConfig) -> PoseBackend:
    """Дефолт: вариант A (transformers). main.py может передать свой."""
    return TransformersPoseBackend(cfg)


class VideoWorker(QThread):
    frame_ready = Signal(object, object)   # (drawn_frame_bgr, FrameStats)
    status_changed = Signal(str)           # текст статуса (загрузка моделей...)
    fatal = Signal(str)                    # необратимая ошибка -> стоп
    cam_backend = Signal(int, str)         # (index, имя_бэкенда) — открылась
    rep_event = Signal(str, int)           # (имя_упражнения, счётчик) — повтор

    def __init__(self, cfg: AppConfig,
                 backend_factory=None) -> None:
        super().__init__()
        self.cfg = cfg
        self._backend_factory = backend_factory or _default_backend_factory
        self._running = False
        self._session_active = False
        self._reset_requested = False
        self._gui_ready = True
        self._fps_ema = 0.0
        self._t_diag = 0.0

    # ------------------------------------------------------------------ API
    def begin_session(self) -> None:
        """Старт: сессия активна, счётчики и FSM обнуляются."""
        self._session_active = True
        self._reset_requested = True

    def stop_session(self) -> None:
        """Стоп: подсчёт приостановлен (предпросмотр идёт)."""
        self._session_active = False

    @property
    def session_active(self) -> bool:
        return self._session_active

    def ack_frame(self) -> None:
        """GUI обработал кадр: можно слать следующий."""
        self._gui_ready = True

    def _start(self) -> None:
        self._running = True
        super().start()

    def start(self) -> None:  # noqa: A003 - API QThread
        self._start()

    def stop(self, timeout_ms: int = 5000) -> None:
        self._running = False
        self.wait(timeout_ms)

    # ------------------------------------------------------------------ цикл
    def _preview_burst(self, source, seconds: float = 2.0) -> None:
        """Несколько секунд живых кадров ДО загрузки моделей.

        Порядок «модели -> камера» (и долгая загрузка) оставлял окно чёрным на
        6-25 с: непонятно, камера молчит или приложение ещё думает. Кадры идут в
        тот же сигнал frame_ready, но без скелета и без подсчёта.
        """
        if not isinstance(source, CameraFrameSource):
            return
        end = time.monotonic() + seconds
        while self._running and time.monotonic() < end:
            frame = source.read_frame()
            if frame is None:
                break
            if self._gui_ready:
                self._gui_ready = False
                self.frame_ready.emit(frame, None)
            time.sleep(0.06)

    def run(self) -> None:
        try:
            self.status_changed.emit("Открываю источник кадров...")
            source = create_frame_source(self.cfg,
                                         _backend_hints_from_cfg(self.cfg))
            if isinstance(source, CameraFrameSource) and not source.opened:
                self.fatal.emit("Не удалось открыть камеру (индекс "
                                f"{self.cfg.camera_index}). Выберите другую камеру в "
                                f"панели «Камера» (кнопка «Превью» — посмотреть, "
                                f"какая за каким индексом).")
                return
            if isinstance(source, CameraFrameSource):
                # запоминаем бэкенд, который реально сработал: следующий
                # запуск не будет ждать 10 с на сломанный бэкенд
                self.cam_backend.emit(self.cfg.camera_index,
                                      source.backend_used or "")

            # Кадры ещё до моделей: пользователь сразу видит, что камера жива
            # (модели грузятся 6-25 с, и всё это время окно было чёрным).
            self._preview_burst(source)

            self.status_changed.emit("Загружаю модели (RT-DETR + ViTPose)...")
            backend = self._backend_factory(self.cfg)
            backend.warmup()
            tracker = RestrictedExerciseTracker(self.cfg)
            self.status_changed.emit("Готово: работаю")

            t0 = time.monotonic()
            last_t = t0
            silent_since: float | None = None
            no_person_since: float | None = None
            no_person_hint_t = 0.0

            while self._running:
                frame = source.read_frame()
                if frame is None:
                    now = time.monotonic()
                    if silent_since is None:
                        silent_since = now
                    revive = getattr(source, "revive_if_silent", None)
                    if revive is not None and revive():
                        silent_since = None
                        self.status_changed.emit("Камера снова отдаёт кадры")
                        continue
                    if now - silent_since >= _CAMERA_GIVEUP_S:
                        self.fatal.emit(
                            "Камера не отдаёт кадры. Частые причины: её заняло "
                            "другое приложение (Zoom / OBS / «Камера» Windows), "
                            "это виртуальный фильтр без потока или «фантомный» "
                            "указатель от отключённой веб-камеры. Выберите другую "
                            "камеру в панели «Камера» (кнопка «Обновить»).")
                        break
                    continue
                silent_since = None

                now = time.monotonic()
                dt = now - last_t
                last_t = now
                if dt > 0:
                    inst = 1.0 / dt
                    self._fps_ema = inst if self._fps_ema == 0 \
                        else 0.9 * self._fps_ema + 0.1 * inst
                t_ms = (now - t0) * 1000.0

                if self._reset_requested:
                    self._reset_requested = False
                    tracker.reset()

                pose = backend.detect(frame)
                person = pose[0] if pose else None
                if person is None and self._session_active:
                    # «скелета нет» неотличимо от «приложение сломалось», если
                    # молчать: говорим прямо, что в кадре никого не нашли
                    now = time.monotonic()
                    if no_person_since is None:
                        no_person_since = now
                    elif (now - no_person_since >= _NO_PERSON_HINT_S
                          and now - no_person_hint_t >= 10.0):
                        no_person_hint_t = now
                        self.status_changed.emit(
                            "В кадре ни одного человека: впишитесь в кадр так, "
                            "чтобы были видны бёдра и колени (приседания) или "
                            "руки и плечи (отжимания)")
                elif person is not None:
                    no_person_since = None

                if self._session_active:
                    events = tracker.process(person, frame.shape[0], t_ms)
                    for ev in events:
                        if ev.kind == EVENT_REP:
                            self.rep_event.emit(ev.exercise, ev.count)
                stats = tracker.stats_snapshot(person, self._fps_ema)
                # раз в 5 с — в лог: без этой строки «скелета нет» невозможно
                # отличить «модель не видит человека» от «кадры не приходят»
                if now - self._t_diag >= 5.0:
                    self._t_diag = now
                    log.info("поток: %.1f fps, людей в кадре: %d, режим: %s",
                             self._fps_ema, len(pose),
                             getattr(source, "status_text", lambda: "?")())

                drawn = draw(frame, person, stats, self.cfg)
                if self._gui_ready:
                    self._gui_ready = False
                    self.frame_ready.emit(drawn, stats)
        except Exception as e:  # noqa: BLE001
            log.exception("VideoWorker: fatal")
            self.fatal.emit(str(e))
        finally:
            try:
                source.release()
            except Exception:  # noqa: BLE001
                pass
