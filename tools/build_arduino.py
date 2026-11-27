"""Сборка/загрузка скетча exercise_led.ino через arduino-cli (обертка).

Используется кнопкой в диалоге настроек (ArduinoManager._do_upload),
но работает и standalone:
    .venv/Scripts/python tools/build_arduino.py [COM-порт]
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
CLI = r"I:\Arduino\arduino-cli_1.5.2-rc.1_Windows_64bit\arduino-cli.exe"
FQBN = "arduino:avr:uno"
SKETCH = PROJECT / "arduino" / "exercise_led"


def build_and_upload(port: str = "COM3", cli: str = CLI,
                     fqbn: str = FQBN) -> tuple:
    """(ok, сообщение). Компилирует и загружает скетч."""
    steps = [
        [cli, "compile", "--fqbn", fqbn, str(SKETCH)],
        [cli, "upload", "--fqbn", fqbn, "-p", port, str(SKETCH)],
    ]
    for cmd in steps:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if p.returncode != 0:
            return False, (p.stdout or "") + (p.stderr or "")
    return True, f"Скетч загружен на {port}"


if __name__ == "__main__":
    port = sys.argv[1] if len(sys.argv) > 1 else "COM3"
    ok, msg = build_and_upload(port)
    print(msg)
    sys.exit(0 if ok else 1)