"""Точка входа / composition root приложения.

Единственное место, где конкретные классы соединяются в приложение:
    MainWindow (PySide6)  +  VideoWorker (QThread)  +  ArduinoManager (QThread)

Домен (app/domain) здесь не упоминается напрямую: окно получает
конфигурацию AppConfig (DTO) и «знает» только адаптеры.
Порядок сборки: QApplication -> окно -> конвейер (модели грузятся
в потоке воркера) -> attach -> show.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT / "config.json"
LOG_DIR = PROJECT / "logs"


def _apply_camera_env_from_config() -> dict:
    """env-переменные для OpenCV ДО импорта cv2.

    OpenCV читает OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS при загрузке модуля
    videoio, поэтому выставить его нужно до любого `import cv2` (в т.ч. до
    импорта адаптеров). Значение — из config.json (настройка msmf_hw_transforms);
    см. opencv/opencv#17687, #27917 про очень долгий первый кадр на MSMF.
    """
    applied = {}
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return applied
    if data.get("msmf_hw_transforms", True) is False:
        os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
        applied["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"
    return applied


_ENV_CAMERA = _apply_camera_env_from_config()

from PySide6.QtWidgets import QApplication  # noqa: E402

from app.adapters import crash_guard  # noqa: E402
from app.adapters.arduino import ArduinoManager  # noqa: E402
from app.adapters.main_window import MainWindow  # noqa: E402
from app.adapters.video_worker import VideoWorker  # noqa: E402
from app.domain.dto import AppConfig  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("main")


def load_cfg() -> AppConfig:
    if CONFIG_PATH.exists():
        try:
            cfg = AppConfig.load(CONFIG_PATH)
        except Exception as e:  # noqa: BLE001
            log.warning("config.json повреждён (%s) — беру значения по умолчанию", e)
            cfg = AppConfig()
        # подсказки бэкендов — только для жизни текущей сессии: при старте
        # конвейер ВСЕГДА пробует MSMF первым (он даёт правильную ориентацию
        # кадра), даже если в прошлой сессии MSMF «лежал» и камера работала
        # через DSHOW. Иначе после переподключения/перезагрузки app вечно
        # останется на DSHOW.
        cfg.camera_backend_hints = ""
        return cfg
    return AppConfig()


def create_pipeline(cfg: AppConfig) -> tuple[VideoWorker, ArduinoManager | None]:
    """Создаёт и запускает потоки конвейера (новый экземпляр под конфиг)."""
    worker = VideoWorker(cfg)
    worker.start()
    arduino = ArduinoManager(cfg) if cfg.arduino_enabled else None
    if arduino is not None:
        arduino.start()
    return worker, arduino


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("CameraFitnes")

    # лог в файл + дампы при жёстких падениях (иначе «приложение закрылось»
    # невозможно разобрать: консоль start.bat закрывается вместе с окном)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    crash_guard.install(log_path=LOG_DIR / "app.log",
                        fault_path=LOG_DIR / "fault.log")
    crash_guard.install_qt_handler()
    try:
        import cv2
        log.info("cv2 %s from %s | env: %s", cv2.__version__, cv2.__file__,
                 _ENV_CAMERA or "-")
    except Exception:  # noqa: BLE001
        pass

    cfg = load_cfg()
    window = MainWindow(cfg, CONFIG_PATH)
    crash_guard.register_window(window)

    def rebuild(new_cfg: AppConfig) -> None:
        """Применение настроек: останавливаем старые потоки, строим новые."""
        window.detach()
        worker, arduino = create_pipeline(new_cfg)
        window.attach(worker, arduino)

    window.set_rebuild_cb(rebuild)

    worker, arduino = create_pipeline(cfg)
    window.attach(worker, arduino)
    window.show()
    rc = app.exec()

    # Поток пробы камер может остаться внутри DirectShow-вызова: пока он там,
    # интерпретатор не завершится (проверено — процесс висел навсегда). Даём
    # дочитать и отпустить устройство, иначе выходим жёстко.
    try:
        from app.adapters.camera_names import wait_pending_probes
        if wait_pending_probes():
            log.warning("потоки камеры не отпустили устройство — os._exit")
            for h in logging.getLogger().handlers:
                try:
                    h.flush()
                except Exception:  # noqa: BLE001
                    pass
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(rc)
    except Exception:  # noqa: BLE001
        pass
    return rc


if __name__ == "__main__":
    sys.exit(main())