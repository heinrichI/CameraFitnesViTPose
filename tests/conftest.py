"""conftest: корень проекта в sys.path + страховка на «зависшие» потоки камеры.

Поток пробы камер может остаться внутри DirectShow-вызова (открытие/чтение на
«фантомном» фильтре). Пока он там, интерпретатор не завершится — прогон pytest
будет висеть навсегда (именно так и было в парном проекте: 48 минут). Поэтому
в конце сессии ждём освобождения устройства, а если не дождались — выходим жёстко
(результаты тестов к этому моменту уже записаны).
"""
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def pytest_sessionfinish(session, exitstatus):
    try:
        from app.adapters.camera_names import wait_pending_probes
    except Exception:  # noqa: BLE001
        return
    left = wait_pending_probes(grace_s=15.0)
    if left:
        print("[conftest] " + str(left) + " поток(ов) камеры всё ещё внутри "
              "DirectShow — завершаемся жёстко (результаты уже записаны)")
        for h in logging.getLogger().handlers:
            try:
                h.flush()
            except Exception:  # noqa: BLE001
                pass
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(int(exitstatus))
