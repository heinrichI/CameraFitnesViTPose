"""ArduinoManager (QThread): транспорт для платы.

* pyserial: читает порт (очередью), пишет START\n / DONE\n (генерируются
  доменным ArduinoProtocol), на READY\n -> сигнал в GUI;
* обрыв USB -> сигнал port_state("lost"), GUI показывает «Arduino
  отключен», поток мягко переподключается раз в 2-3 с;
* сборка/загрузка скетча: arduino-cli (subprocess) — порты при этом
  закрыты (Windows не отдаёт COM-порт дважды).

Логика протокола (разбор/генерация строк) — в app/domain/protocol.py.
"""
from __future__ import annotations

import logging
import os
import queue
import subprocess
import time

from PySide6.QtCore import QThread, Signal

import serial
import serial.tools.list_ports

from ..domain.dto import AppConfig
from ..domain.protocol import ArduinoProtocol, MSG_READY

log = logging.getLogger(__name__)

_READ_CHUNK = 64
_RETRY_LOST_MS = 3000
_RETRY_DEAD_MS = 2000
_UPLOAD_TIMEOUT_S = 180


class ArduinoManager(QThread):
    ready_received = Signal()        # скетч: READY
    port_state = Signal(str)         # "connected" | "lost"
    log = Signal(str)                # строка в журнал GUI
    upload_finished = Signal(bool, str)  # (ok, сообщение)

    def __init__(self, cfg: AppConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self._running = False
        self._proto = ArduinoProtocol()
        self._tx: "queue.Queue[str]" = queue.Queue()
        self._upload_req = False
        self._ser: "serial.Serial | None" = None

    # ------------------------------------------------------------------ API
    def start_session(self) -> None:
        """Сессия началась: просим плату (START\\n -> ждём READY\\n)."""
        self._tx.put(ArduinoProtocol.cmd_start())

    def send_done(self) -> None:
        """Контур завершён: DONE\\n (плата зажигает LED на 5 с)."""
        self._tx.put(ArduinoProtocol.cmd_done())

    def request_upload(self) -> None:
        """Собрать и загрузить скетч (аргументы из cfg)."""
        self._upload_req = True

    def _start(self) -> None:
        self._running = True
        super().start()

    def start(self) -> None:  # noqa: A003 - API QThread
        if self.cfg.arduino_enabled:
            self._start()
        else:
            self.port_state.emit("disabled")

    def stop(self, timeout_ms: int = 3000) -> None:
        self._running = False
        self.wait(timeout_ms)

    # ------------------------------------------------------------------ цикл
    def run(self) -> None:
        try:
            self.log.emit(f"Arduino: порт {self.cfg.arduino_port}, "
                          f"{self.cfg.arduino_baud} bps")
            while self._running:
                if self._upload_req:
                    self._upload_req = False
                    self._close_ser()
                    ok, msg = self._do_upload()
                    self.upload_finished.emit(ok, msg)

                if not self._is_open():
                    self._try_connect()
                    if not self._is_open():
                        self._sleep_ms(_RETRY_LOST_MS)
                        continue

                try:
                    data = self._ser.read(_READ_CHUNK)  # timeout=0.05
                    if data:
                        for msg in self._proto.feed(
                                data.decode("ascii", "ignore")):
                            if msg == MSG_READY:
                                self.log.emit("Arduino: READY")
                                self.ready_received.emit()
                    while True:
                        try:
                            cmd = self._tx.get_nowait()
                        except queue.Empty:
                            break
                        self._ser.write(cmd.encode("ascii"))
                        self.log.emit(f"Arduino <- {cmd.strip()}")
                except (serial.SerialException, OSError) as e:
                    self.log.emit(f"Arduino: потеря связи: {e}")
                    self._close_ser()
                    self.port_state.emit("lost")
                    self._sleep_ms(_RETRY_DEAD_MS)
        finally:
            self._close_ser()

    # ------------------------------------------------------------------ связь
    def _is_open(self) -> bool:
        return self._ser is not None and self._ser.is_open

    def _try_connect(self) -> None:
        try:
            self._ser = serial.Serial(
                port=self.cfg.arduino_port, baudrate=self.cfg.arduino_baud,
                timeout=0.05)
            self._proto.reset()
            self.port_state.emit("connected")
            self.log.emit(f"Arduino: подключен ({self.cfg.arduino_port})")
        except (serial.SerialException, Exception) as e:  # noqa: BLE001
            self.port_state.emit("lost")
            self.log.emit(f"Arduino: нет устройства: {e} "
                          f"(повтор через {_RETRY_LOST_MS // 1000} с)")

    def _close_ser(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:  # noqa: BLE001
                pass
            self._ser = None

    def _sleep_ms(self, ms: int) -> None:
        t_end = time.time() + ms / 1000.0
        while self._running and time.time() < t_end:
            time.sleep(0.05)

    # ------------------------------------------------------------- arduino-cli
    def _do_upload(self) -> tuple:
        """Сборка + загрузка скетча через arduino-cli. (ok, сообщение)."""
        sketch = (os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))), "arduino", "exercise_led"))
        cli = self.cfg.arduino_cli
        if not os.path.exists(cli):
            return False, f"arduino-cli не найден: {cli}"
        if not os.path.exists(sketch):
            return False, f"Скетч не найден: {sketch}"
        steps = [
            [cli, "compile", "--fqbn", self.cfg.arduino_fqbn, sketch],
            [cli, "upload", "--fqbn", self.cfg.arduino_fqbn,
             "-p", self.cfg.arduino_port, sketch],
        ]
        self.log.emit(f"Сборка: {sketch} (FQBN {self.cfg.arduino_fqbn})")
        for step in steps:
            ok, out = self._run_cli(step)
            if not ok:
                return False, out.strip()[-800:] or "сбой (см. журнал)"
        self.log.emit("Скетч загружен")
        return True, "Скетч собран и загружен"

    def _run_cli(self, cmd: list) -> tuple:
        """subprocess с потоком вывода в self.log и защитой от зависания."""
        t0 = time.time()
        try:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT,
                                 text=True, bufsize=1)
        except OSError as e:
            return False, f"Не удалось запустить arduino-cli: {e}"
        assert p.stdout is not None
        for line in p.stdout:
            line = line.rstrip()
            if line:
                self.log.emit(line)
            if time.time() - t0 > _UPLOAD_TIMEOUT_S:
                p.kill()
                return False, "Таймаут arduino-cli (> %d с)" % _UPLOAD_TIMEOUT_S
        rc = p.wait()
        if rc != 0:
            return False, f"arduino-cli завершился с кодом {rc}"
        return True, ""


def list_com_ports() -> list:
    """Список COM-портов для диалога настроек."""
    try:
        return [p.device for p in serial.tools.list_ports.comports()
                if p.device.startswith("COM")]
    except Exception:  # noqa: BLE001
        return []