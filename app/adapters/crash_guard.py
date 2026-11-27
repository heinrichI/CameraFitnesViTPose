"""crash_guard: причина сбоя — в лог, приложение живёт дальше.

По умолчанию в этом приложении логи идут только в консоль, а при запуске через
start.bat консоль закрывается вместе с окном: «приложение закрылось» и ничего не
найти. Плюс Qt-сообщения (в т.ч. фаталы вида «QThread: Destroyed while thread is
still running») уходят в stderr и теряются.

Что ставится:
  * logging в logs/app.log (+ консоль);
  * sys.excepthook / sys.unraisablehook — необработанное исключение пишется в лог;
  * faulthandler — трейсбеки всех потоков в logs/fault.log при segfault/abort
    (падение внутри OpenCV/DirectShow иначе выглядит как «просто исчезло»);
  * qInstallMessageHandler — сообщения Qt в тот же лог.
"""
from __future__ import annotations

import logging
import sys

log = logging.getLogger("crash_guard")

_window = None
_seen: set[str] = set()


def register_window(window) -> None:
    """Окно, которому показывать причину сбоя (может быть None)."""
    global _window
    _window = window


def _show_on_window(text: str) -> None:
    try:
        if _window is None:
            return
        lbl = getattr(_window, "lbl_video", None)
        if lbl is not None:
            lbl.setText("\n\n".join([lbl.text() or "", text]))
    except Exception:  # noqa: BLE001
        pass


def excepthook(etype, value, tb) -> None:
    """sys.excepthook: пишем причину и НЕ роняем процесс."""
    try:
        key = f"{etype.__name__}:{value}"
        if key not in _seen:
            _seen.add(key)
            log.error("необработанное исключение:", exc_info=(etype, value, tb))
        else:
            log.warning("повтор необработанного исключения: %s", key)
        _show_on_window(f"Ошибка интерфейса: {etype.__name__}: {value}")
    except Exception:  # noqa: BLE001
        pass


def _unraisablehook(unraisable) -> None:
    """Исключения вне стека (__del__, финализаторы Qt-обёрток)."""
    try:
        log.error("исключение вне стека (%s): %s", unraisable.stage,
                  unraisable.exc_value)
    except Exception:  # noqa: BLE001
        pass


def install_qt_handler() -> None:
    """Сообщения самого Qt (фаталы про QThread и пр.) — в наш лог."""
    try:
        from PySide6.QtCore import qInstallMessageHandler

        def _handler(mode, context, message):
            key = str(getattr(mode, "name", mode))
            lvl = {"DebugMsg": logging.DEBUG, "InfoMsg": logging.INFO,
                   "WarningMsg": logging.WARNING, "CriticalMsg": logging.ERROR,
                   "FatalMsg": logging.CRITICAL}.get(key, logging.WARNING)
            logging.getLogger("qt").log(lvl, "%s", message)

        qInstallMessageHandler(_handler)
    except Exception:  # noqa: BLE001
        log.debug("qInstallMessageHandler не установлен")


def install(log_path=None, fault_path=None) -> None:
    """Перехватчики + логирование в файл. Вызывать из main.py (до окон)."""
    root = logging.getLogger()
    if not any(getattr(h, "_crash_guard_file", False)
               for h in root.handlers):
        if log_path is not None:
            h = logging.FileHandler(log_path, encoding="utf-8")
            h._crash_guard_file = True          # не дублировать при rebuild
            h.setFormatter(logging.Formatter(
                "%(asctime)s %(levelname)s %(name)s: %(message)s"))
            root.addHandler(h)
    sys.excepthook = excepthook
    try:
        sys.unraisablehook = _unraisablehook        # Python 3.4+
    except AttributeError:
        pass
    if fault_path is not None:
        try:
            import faulthandler
            fault_file = open(fault_path, "a", encoding="utf-8")
            faulthandler.enable(file=fault_file, all_threads=True)
        except Exception:  # noqa: BLE001
            log.debug("faulthandler не включён")
