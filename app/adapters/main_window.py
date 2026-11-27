"""MainWindow: только GUI (Main Thread не делает тяжёлой работы).

* QLabel с видео (воркер присылает готовый BGR-кадр со скелетом и HUD);
* панель: статус источника/Arduino/сессии, кнопки Старт/Стоп/Настройки,
  журнал Arduino;
* на переход stats.goal_achieved -> True (однократно за сессию) шлёт
  Arduino DONE\n (плата зажигает LED на 5 секунд).
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import cv2
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QGroupBox, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
    QPlainTextEdit, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from ..domain.dto import AppConfig, FrameStats
from . import camera_names as cn
from .arduino import ArduinoManager
from .camera_preview import CameraPreviewDialog
from .frame_source import probe_cameras
from .settings_dialog import SettingsDialog
from .video_worker import VideoWorker


# Поток, не уложившийся в ожидание: ссылка нужна, чтобы PySide6 не удалил
# C++-объект работающего QThread (обвал процесса без трейсбека).
_ORPHAN_THREADS = []


def _drop_orphan(thread) -> None:
    try:
        _ORPHAN_THREADS.remove(thread)
    except ValueError:
        pass
    thread.deleteLater()


class CameraProbeWorker(QThread):
    """Фоновое перечисление камер (не блокировать GUI-поток).

    ``skip_index`` — индекс камеры, которую держит конвейер: UVC-камеры
    эксклюзивные, и если проба откроет её, живой поток конвейера оборвётся
    (fatal «Камера перестала отдавать кадры»).
    """

    finished_probe = Signal(object)   # list[dict]

    def __init__(self, max_index: int = 8,
                 skip_index: int | None = None) -> None:
        super().__init__()
        self._max_index = max_index
        self._skip_index = skip_index
        self._stop = threading.Event()

    def stop(self, timeout_ms: int = 8000) -> None:
        """Просьба прерваться: проверяется между индексами пробы."""
        self._stop.set()
        self.wait(timeout_ms)

    def run(self) -> None:
        self.finished_probe.emit(probe_cameras(self._max_index,
                                               skip_index=self._skip_index,
                                               should_stop=self._stop.is_set))


class MainWindow(QMainWindow):
    def __init__(self, cfg: AppConfig, config_path: Path,
                 rebuild_cb=None) -> None:
        super().__init__()
        self.cfg = cfg
        self._config_path = config_path
        self._worker: VideoWorker | None = None
        self._arduino: ArduinoManager | None = None
        self._done_sent_gui = False
        self._session_running = False
        self._rebuild_cb = None
        self._cam_list: list = []          # результаты пробы камер (как в combo)
        self._probe_worker: CameraProbeWorker | None = None
        self._probe_skip_index: int | None = None
        self._cam_probe_done = False
        self._video_shown = False      # хоть один кадр был на экране?
        self._closing = False          # окно умирает: новые QThread нельзя

        self.setWindowTitle("Подсчёт упражнений (ViTPose + RT-DETR) — "
                            "CameraFitnes")
        self.resize(1280, 800)
        self._build_ui()
        self._update_session_buttons()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        central = QWidget()
        root = QHBoxLayout(central)

        # --- видео ---------------------------------------------------------
        self.lbl_video = QLabel("Нет изображения")
        self.lbl_video.setAlignment(Qt.AlignCenter)
        self.lbl_video.setMinimumSize(720, 405)
        self.lbl_video.setStyleSheet("background:#101010; color:#888;")
        self.lbl_video.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        root.addWidget(self.lbl_video, 1)

        # --- панель ----------------------------------------------------------
        panel = QVBoxLayout()
        self.lbl_status_src = QLabel("Источник: —")
        self.lbl_status_ar = QLabel("Arduino: —")
        self.lbl_status_sess = QLabel("Сессия: ожидает")
        panel.addWidget(self.lbl_status_src)
        panel.addWidget(self.lbl_status_ar)
        panel.addWidget(self.lbl_status_sess)

        # --- выбор камеры (только для source_type == "camera") ---------
        self.gb_camera = QGroupBox("Камера")
        cgl = QVBoxLayout(self.gb_camera)
        cam_row = QHBoxLayout()
        self.cb_camera = QComboBox()
        self.btn_cam_refresh = QPushButton("Обновить")
        cam_row.addWidget(self.cb_camera, 1)
        cam_row.addWidget(self.btn_cam_refresh)
        cgl.addLayout(cam_row)
        self.btn_cam_preview = QPushButton("Превью (какая камера какая)")
        cgl.addWidget(self.btn_cam_preview)
        self.btn_cam_refresh.clicked.connect(self._on_cam_refresh)
        self.btn_cam_preview.clicked.connect(self._on_cam_preview)
        self.cb_camera.currentIndexChanged.connect(self._on_cam_changed)
        panel.addWidget(self.gb_camera)

        self.btn_start = QPushButton("Старт")
        self.btn_stop = QPushButton("Стоп")
        self.btn_settings = QPushButton("Настройки...")
        self.btn_start.clicked.connect(self._on_start)
        self.btn_stop.clicked.connect(self._on_stop)
        self.btn_settings.clicked.connect(self._on_settings)
        for b in (self.btn_start, self.btn_stop, self.btn_settings):
            panel.addWidget(b)
        self.btn_stop.setEnabled(False)

        panel.addWidget(QLabel("Журнал Arduino:"))
        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumBlockCount(500)
        panel.addWidget(self.txt_log, 1)
        root.addLayout(panel, 0)

        self.setCentralWidget(central)
        self._update_source_ui()

    # ------------------------------------------------------- композиция (main)
    def set_rebuild_cb(self, cb) -> None:
        self._rebuild_cb = cb

    def _update_source_ui(self) -> None:
        """Видимость панели камеры зависит от типа источника (настройки)."""
        is_cam = self.cfg.source_type == "camera"
        self.gb_camera.setVisible(is_cam)
        if is_cam and not self._cam_probe_done and self.cb_camera.count() == 0:
            # старт: одна запись по текущему индексу, до фоновой пробы
            self._cam_list = [{"index": self.cfg.camera_index, "ok": True,
                               "width": 0, "height": 0, "preview": None,
                               "name": (self.cfg.camera_name or "").strip()}]
            self._populate_camera_combo(self.cfg.camera_index,
                                        self.cfg.camera_name)

    # ------------------------------------------------------- композиция (main)
    def set_rebuild_cb(self, cb) -> None:
        self._rebuild_cb = cb

    def detach(self) -> None:
        """Остановить и отпустить текущие потоки (перед rebuild из main.py)."""
        self._shutdown_thread(self._worker, 3000)
        self._shutdown_thread(self._arduino, 3000)
        self._worker = None
        self._arduino = None
        self._done_sent_gui = False
        self._session_running = False
        self._update_session_buttons()

    def attach(self, worker: VideoWorker, arduino: ArduinoManager | None) -> None:
        """Composition root (main.py) вешает живые потоки на окно."""
        self._worker = worker
        self._arduino = arduino
        self._update_source_ui()
        if worker is not None:
            worker.frame_ready.connect(self._on_frame)
            worker.status_changed.connect(self._on_status)
            worker.fatal.connect(self._on_fatal)
            worker.cam_backend.connect(self._on_cam_backend)
            worker.rep_event.connect(self._on_rep)
            worker.ack_frame()
        if arduino is not None:
            arduino.ready_received.connect(self._on_ready)
            arduino.port_state.connect(self._on_port_state)
            arduino.log.connect(self._append_log)
            arduino.upload_finished.connect(self._on_upload_finished)

    # ------------------------------------------------------------ слоты (GUI)
    def _on_frame(self, frame_bgr, stats: FrameStats | None) -> None:
        """Кадр из конвейера. stats=None — превью до загрузки моделей."""
        pixmap = self._to_pixmap(frame_bgr)
        if pixmap is not None:
            self._video_shown = True
            self.lbl_video.setPixmap(pixmap)
        if stats is None:
            if self._worker is not None:
                self._worker.ack_frame()
            return
        # сессия: DONE на Arduino — один раз за сессию
        if stats.goal_achieved and not self._done_sent_gui:
            self._done_sent_gui = True
            self.lbl_status_sess.setText("Сессия: ЦЕЛЬ ДОСТИГНУТА — DONE")
            if self._arduino is not None:
                self._arduino.send_done()
                self._append_log("Python -> Arduino: DONE (LED 5 c)")
        # GUI обработал кадр — воркеру можно слать следующий
        if self._worker is not None:
            self._worker.ack_frame()

    def _to_pixmap(self, frame_bgr) -> QPixmap | None:
        try:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
            pix = QPixmap.fromImage(qimg)
            target = self.lbl_video.size()
            if target.width() < 50 or target.height() < 50:
                return pix
            return pix.scaled(target, Qt.KeepAspectRatio,
                              Qt.SmoothTransformation)
        except Exception:  # noqa: BLE001
            return None

    def _on_rep(self, exercise: str, count: int) -> None:
        """Засчитано повторение: beep (если включён) + строка в журнале."""
        title = {"squat": "Приседания", "pushup": "Отжимания"}.get(
            exercise, exercise)
        self._append_log(f"✓ {title}: {count}")
        if self.cfg.beep_enabled:
            # winsound.Beep блокирует на длительность звука — в поток
            threading.Thread(target=self._beep, daemon=True).start()

    @staticmethod
    def _beep() -> None:
        try:
            import winsound  # только Windows (целевая ОС приложения)
            winsound.Beep(880, 120)
        except Exception:  # noqa: BLE001 — звук не критичен
            pass

    def _on_cam_backend(self, index: int, backend: str) -> None:
        """Конвейер сообщил, каким бэкендом открылась камера — в подсказки.

        Проба активную камеру не открывает (эксклюзивный доступ), так что
        это единственный источник правды о её бэкенде. Следующий запуск
        сразу попросит этот бэкенд и не будет ждать сломанный.
        """
        if not backend:
            return
        try:
            hints = {}
            if self.cfg.camera_backend_hints:
                hints = json.loads(self.cfg.camera_backend_hints)
            hints[str(index)] = backend
            self.cfg.camera_backend_hints = json.dumps(hints)
            self.cfg.save(self._config_path)
        except Exception:  # noqa: BLE001 — подсказки не критичны
            pass

    def _on_status(self, text: str) -> None:
        self.lbl_status_src.setText(text)
        if not self._video_shown:
            # пока ни одного кадра нет, пустая чёрная область неотличима от
            # «камера сломалась»: пишем туда, что сейчас происходит
            self.lbl_video.setText("\n\n".join(
                [text, self._camera_label_text()]))

    def _on_ready(self) -> None:
        self.lbl_status_ar.setText("Arduino: READY (готов)")

    def _on_port_state(self, state: str) -> None:
        if state == "connected":
            self.lbl_status_ar.setText(f"Arduino: подключен")
        elif state == "lost":
            self.lbl_status_ar.setText("Arduino: ОТКЛЮЧЕН")
        elif state == "disabled":
            self.lbl_status_ar.setText("Arduino: отключен (настройки)")

    def _on_fatal(self, msg: str) -> None:
        self.lbl_status_sess.setText("Сессия: ОШИБКА")
        self._shutdown_thread(self._worker, 3000)
        self._worker = None
        # причину пишем и в область видео: модальное окно закрывают, а
        # «чёрный экран без объяснений» потом не восстановить
        self.lbl_video.setText("\n\n".join(
            ["Камера/конвейер остановлен", msg]))
        QMessageBox.critical(self, "Ошибка", msg)

    def _append_log(self, line: str) -> None:
        self.txt_log.appendPlainText(line)

    def _on_upload_finished(self, ok: bool, msg: str) -> None:
        self._append_log(("UPLOAD OK: " if ok else "UPLOAD ERROR: ") + msg[:200])
        # диалог настроек, если открыт
        for child in self.findChildren(SettingsDialog):
            child.notify_upload(ok, msg)

    # ------------------------------------------------------- выбор камеры
    def _camera_label_text(self) -> str:
        """Подпись настроенной камеры для пустой области видео/статуса."""
        name = (self.cfg.camera_name or "").strip()
        vid, pid = "", ""
        for r in self._cam_list:
            if r["index"] == self.cfg.camera_index:
                name = name or (r.get("name") or "").strip()
                vid, pid = r.get("vid") or "", r.get("pid") or ""
                break
        tag = f" [{vid}:{pid}]" if vid and pid else ""
        return (f"Камера {self.cfg.camera_index}"
                + (f": {name}{tag}" if name else "")
                + f" · {self.cfg.camera_width}x{self.cfg.camera_height}"
                + f" · backend={self.cfg.camera_backend}")

    def _populate_camera_combo(self, select_index: int | None = None,
                               select_name: str | None = None) -> None:
        self.cb_camera.blockSignals(True)
        self.cb_camera.clear()
        for r in self._cam_list:
            name = (r.get("name") or "").strip()
            label = f"{r['index']}: {name}" if name else f"Камера {r['index']}"
            extra = []
            if r.get("width") and r.get("height"):
                extra.append(f"{r['width']}x{r['height']}")
            fourcc = (r.get("fourcc") or "").strip()
            if fourcc and fourcc != "?":
                extra.append(fourcc)          # MJPG/YUY2 — видно, что реально даст
            if r.get("fps"):
                extra.append(f"{float(r['fps']):.0f} fps")
            if r.get("backend"):
                extra.append(r["backend"])
            if extra:
                label += "  (" + ", ".join(extra) + ")"
            problem = cn.camera_problem(r)
            if problem:
                label += f"  [{problem}]"
            elif not r.get("ok", False):
                label += "  [нет сигнала]"
            self.cb_camera.addItem(label)
        # приоритет: выбранное ранее ИМЯ (стабильно), затем индекс
        if select_name:
            for i, r in enumerate(self._cam_list):
                if (r.get("name") or "").strip() == select_name:
                    self.cb_camera.setCurrentIndex(i)
                    break
        if select_index is not None:
            for i, r in enumerate(self._cam_list):
                if r["index"] == select_index:
                    self.cb_camera.setCurrentIndex(i)
                    break
        self.cb_camera.blockSignals(False)

    def _on_cam_refresh(self) -> None:
        if self._probe_worker is not None or self._closing:
            return                      # на умирающем окне QThread не создаём
        self.btn_cam_refresh.setEnabled(False)
        self.btn_cam_refresh.setText("Сканирую...")
        # активную камеру конвейера не трогаем (эксклюзивный доступ UVC)
        skip = (self.cfg.camera_index
                if self.cfg.source_type == "camera" else None)
        self._probe_skip_index = skip
        self._probe_worker = CameraProbeWorker(8, skip_index=skip)
        self._probe_worker.finished_probe.connect(self._on_cam_probe_done)
        self._probe_worker.start()

    def _on_cam_probe_done(self, results: list) -> None:
        # сигнал пришёл ИЗ потока пробы, когда он ещё «running»: сбросить
        # ссылку нельзя — PySide6 удалит C++-объект живого QThread (qFatal)
        probe, self._probe_worker = self._probe_worker, None
        self._shutdown_thread(probe, 8000)
        self._cam_probe_done = True
        self.btn_cam_refresh.setEnabled(True)
        self.btn_cam_refresh.setText("Обновить")
        # проба пропускала индекс конвейера — возвращаем её в список
        # (предыдущая запись, если была, иначе заглушка «ок»)
        skip = self._probe_skip_index
        self._probe_skip_index = None
        if skip is not None and not any(r["index"] == skip for r in results):
            prev = next((r for r in self._cam_list if r["index"] == skip), None)
            stub = dict(prev) if prev else {
                "index": skip, "ok": True, "width": 0, "height": 0,
                "preview": None, "backend": None,
                "name": (self.cfg.camera_name or "").strip()}
            stub["index"] = skip
            pos = next((i for i, r in enumerate(results)
                        if r["index"] > skip), len(results))
            results.insert(pos, stub)
        self._cam_list = results
        # запомнить, какой бэкенд реально работал для каждого индекса:
        # при следующем запуске конвейер не будет ждать 10 с на сломанный
        # (например, MSMF), а сразу откроет рабочую камеру
        try:
            hints = {}
            if self.cfg.camera_backend_hints:
                hints = json.loads(self.cfg.camera_backend_hints)
            for r in self._cam_list:
                if r.get("backend"):
                    hints[str(r["index"])] = r["backend"]
            self.cfg.camera_backend_hints = json.dumps(hints)
            self.cfg.save(self._config_path)
        except Exception:  # noqa: BLE001 — подсказки не критичны
            pass
        index_before = self.cfg.camera_index
        # имя из конфига — стабильнее индекса: если камера сменила индекс,
        # выбираем её снова и пересобираем конвейер под новый индекс
        from .camera_names import resolve_camera_index
        remembered = self.cfg.camera_name
        if remembered:
            new_index = resolve_camera_index(self.cfg, results)
            if new_index is not None and new_index != self.cfg.camera_index:
                self._append_log(f"Камера {remembered!r}: индекс сменился "
                                 f"{self.cfg.camera_index} -> {new_index}")
                self.cfg.camera_index = new_index
                hit = next((r for r in results if r["index"] == new_index), None)
                if hit and hit.get("path"):
                    self.cfg.camera_path = hit["path"]
                    self.cfg.camera_name = (hit.get("name")
                                            or self.cfg.camera_name)
                try:
                    self.cfg.save(self._config_path)
                except Exception:  # noqa: BLE001
                    pass
        self._populate_camera_combo(self.cfg.camera_index, self.cfg.camera_name)
        has_names = any((r.get("name") or "").strip() for r in results)
        if has_names and remembered:
            found = any((r.get("name") or "").strip() == remembered
                        for r in results)
            if not found and next(
                    (r for r in results
                     if r["index"] == self.cfg.camera_index), None) is not None:
                self._append_log(
                    f"Камера {remembered!r} в списке не нашлась — "
                    "проверьте по «Превью»")
        for r in results:
            if r.get("seen"):
                self._append_log(f"  {r['index']}: {cn.describe(r) or '—'}")
        detail = ", ".join(
            f"{r['index']}:{(r.get('name') or '?').strip() or '?'}"
            f"({r.get('backend') or '?'})"
            for r in results if r.get("ok"))
        self._append_log("Камеры: " + (detail if detail else "не найдены"))
        if not any(r.get("ok") for r in results):
            QMessageBox.warning(self, "Камеры",
                                "Ни одна камера не найдена. Подключите камеру "
                                "и нажмите «Обновить».")
        # пересобираем конвейер только если индекс реально поменялся
        # (иначе лишний перезапуск = лишняя загрузка моделей 20-30 с)
        if (self._rebuild_cb is not None
                and self.cfg.camera_index != index_before):
            self._rebuild_cb(self.cfg)

    def _on_cam_changed(self, idx: int) -> None:
        """Пользователь выбрал другую камеру — пересобираем конвейер."""
        if idx < 0 or idx >= len(self._cam_list):
            return
        r = self._cam_list[idx]
        new_index = r["index"]
        new_name = (r.get("name") or "").strip()
        new_path = (r.get("path") or "").strip()
        if (new_index == self.cfg.camera_index
                and new_name == (self.cfg.camera_name or "")
                and new_path == (self.cfg.camera_path or "")):
            return
        self.cfg.camera_index = new_index
        self.cfg.camera_name = new_name
        # PnP-путь — стабильный идентификатор: после перетыкания USB или
        # появления OBS-камеры индекс/имя могут измениться, путь — нет
        self.cfg.camera_path = new_path
        self.lbl_status_src.setText(
            f"Источник: камера {new_index}"
            + (f" ({new_name})" if new_name else "")
            + " (перезапуск)...")
        self._append_log(f"Камера: {new_index} -> перезапуск конвейера")
        try:
            self.cfg.save(self._config_path)   # запомнить на следующий запуск
        except Exception:  # noqa: BLE001
            pass
        if self._rebuild_cb is not None:
            self._rebuild_cb(self.cfg)

    def _on_cam_preview(self) -> None:
        i = self.cb_camera.currentIndex()
        r = (self._cam_list[i]
             if 0 <= i < len(self._cam_list) else None)
        idx = r["index"] if r else self.cfg.camera_index
        # активную камеру конвейера не открываем: UVC-доступ эксклюзивный,
        # превью «вырвет» поток из-под конвейера (fatal в главном окне)
        if (r is not None and idx == self.cfg.camera_index
                and self.cfg.source_type == "camera"
                and self._worker is not None
                and self._worker.isRunning()):
            QMessageBox.information(
                self, "Превью",
                "Эта камера сейчас используется в главном окне — "
                "там и виден её кадр. Превью доступно для других камер.")
            return
        hint = (r.get("backend") if r else None) or None
        CameraPreviewDialog(self, idx, backend_hint=hint,
                            backend=self.cfg.camera_backend,
                            fps=int(self.cfg.camera_fps)).exec()

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        # первый показ: фоновой список камер (чтобы сразу видеть варианты)
        if (self.cfg.source_type == "camera" and not self._cam_probe_done
                and self._probe_worker is None):
            self._on_cam_refresh()

    # ------------------------------------------------------------ сессия
    def _on_start(self) -> None:
        if self._worker is None:
            return
        self._session_running = True
        self._done_sent_gui = False
        self._worker.begin_session()
        if self._arduino is not None:
            self._arduino.start_session()
            self._append_log("Python -> Arduino: START")
        self.lbl_status_sess.setText("Сессия: идёт подсчёт")
        self._update_session_buttons()

    def _on_stop(self) -> None:
        if self._worker is not None:
            self._worker.stop_session()
        self._session_running = False
        self.lbl_status_sess.setText("Сессия: остановлена")
        self._update_session_buttons()

    def _update_session_buttons(self) -> None:
        self.btn_start.setEnabled(not self._session_running)
        self.btn_stop.setEnabled(self._session_running)

    # ------------------------------------------------------------ настройки
    def _on_settings(self) -> None:
        dlg = SettingsDialog(self, self.cfg, self._arduino, self._config_path)
        if dlg.exec() == SettingsDialog.Accepted and self._rebuild_cb is not None:
            new_cfg = dlg.cfg
            self.cfg = new_cfg
            self._append_log("Настройки применены — перезапуск конвейера")
            self._rebuild_cb(new_cfg)

    # ------------------------------------------------------------ служебное
    def _shutdown_thread(self, th, wait_ms: int = 5000) -> bool:
        """Остановить поток так, чтобы живой QThread не был уничтожен вместе с окном.

        PySide6 удаляет C++-объект QThread вместе с Python-обёрткой и зовёт
        qFatal («QThread: Destroyed while thread is still running») — процесс
        обрывается без трейсбека. Снимаем родительство, ждём, а если поток не
        уложился — держим ссылку до finished.
        """
        if th is None:
            return True
        if not all(hasattr(th, a) for a in ("setParent", "wait", "deleteLater")):
            return True             # заглушка в тесте — не трогаем
        stop = getattr(th, "stop", None)
        if callable(stop):
            try:
                stop()
            except Exception:  # noqa: BLE001
                pass
        th.setParent(None)
        if th.wait(wait_ms):
            th.deleteLater()
            return True
        _ORPHAN_THREADS.append(th)
        th.finished.connect(lambda t=th: _drop_orphan(t))
        return False

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        self._closing = True
        self._shutdown_thread(self._probe_worker, 8000)
        self._probe_worker = None
        self._shutdown_thread(self._worker, 5000)
        self._shutdown_thread(self._arduino, 3000)
        event.accept()