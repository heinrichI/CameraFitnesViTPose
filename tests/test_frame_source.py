"""Тесты источника кадров (app/adapters/frame_source.py) — без железа.

Что проверяется (всё это были реальные поломки «чёрного экрана» и «счёт
отстаёт»):
  * порядок бэкендов: DSHOW первым, подсказка прошлой сессии — НЕ первой
    (MSMF для c922 открывается и молчит: read() блокируется на 10 с);
  * камера считается открытой только с первым реальным кадром;
  * статус говорит реальный режим (DSHOW / 1280x720 / MJPG);
  * молчаливая камера переоткрывается один раз (занята другим приложением);
  * проба не лезет в индекс, который держит конвейер (UVC — эксклюзивный доступ).
"""
import cv2
import numpy as np

from app.adapters import frame_source as fs


def test_auto_order_is_dshow_first():
    assert fs._backends_for("auto") == [cv2.CAP_DSHOW, cv2.CAP_MSMF]


def test_hint_from_last_session_is_not_first():
    """Подсказка «в прошлый раз работал MSMF» не должна снова ставить MSMF первым.

    На измеренной машине это стоило 10 с пустого ожидания при каждом старте:
    MSMF открывается, но read() блокируется ровно на 10 с и не отдаёт кадров.
    """
    order = fs._backends_for("auto", hint="MSMF")
    assert order[0] == cv2.CAP_DSHOW, order
    assert cv2.CAP_MSMF in order                 # подсказка осталась запасной


def test_explicit_backend_is_exclusive():
    assert fs._backends_for("msmf") == [cv2.CAP_MSMF]
    assert fs._backends_for("dshow", hint="MSMF") == [cv2.CAP_DSHOW]


class FakeCap:
    def __init__(self, frames=3):
        self.frames = frames
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return 1280
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return 720
        if prop == cv2.CAP_PROP_FOURCC:
            return cv2.VideoWriter_fourcc(*"MJPG")
        return 0

    def read(self):
        if self.frames <= 0:
            return False, None
        self.frames -= 1
        return True, np.zeros((4, 4, 3), dtype=np.uint8)

    def release(self):
        self.released = True


def _box(frames=3):
    return {"opened": True, "cap": FakeCap(frames),
            "frame": np.zeros((4, 4, 3), dtype=np.uint8),
            "fourcc": "MJPG", "cap_silent": None, "backend": "DSHOW"}


def test_open_reports_real_mode(monkeypatch):
    calls = []

    def fake(index, backends, w, h, frame_budget_s=3.0, fps=30):
        calls.append({"backends": backends, "size": (w, h), "fps": fps})
        return _box()

    monkeypatch.setattr(fs, "_try_open_camera", fake)
    src = fs.CameraFrameSource(1, 1280, 720, backend="auto", fps=30)
    assert src.opened and src.fourcc == "MJPG"
    assert calls[0]["backends"][0] == cv2.CAP_DSHOW
    text = src.status_text()
    assert "DSHOW" in text and "MJPG" in text and "1280x720" in text, text
    assert src.read_frame() is not None, "warmup-кадр должен отдаваться сразу"
    src.release()


def test_silent_camera_is_not_left_holding_the_device(monkeypatch):
    """«Открылась, но молчит» — устройство отпускаем, opened остаётся False."""
    box = {"opened": True, "cap": None, "frame": None, "fourcc": "?",
           "cap_silent": FakeCap(), "backend": ""}
    monkeypatch.setattr(fs, "_try_open_camera",
                        lambda *a, **k: dict(box, cap_silent=FakeCap()))
    src = fs.CameraFrameSource(3, 640, 480)
    assert not src.opened
    assert box["cap_silent"] is not None
    assert "не открылась" in src.status_text()


def test_revive_if_silent_reopens_only_once(monkeypatch):
    opens = []

    def fake(*a, **k):
        opens.append(1)
        return _box()

    monkeypatch.setattr(fs, "_try_open_camera", fake)
    src = fs.CameraFrameSource(1, 1280, 720)
    assert len(opens) == 1
    src._miss_reads = fs.CameraFrameSource.MISS_READS_LIMIT   # «замолчала»
    assert src.revive_if_silent() is True
    assert len(opens) == 2
    assert src.revive_if_silent() is False          # зацикливать нельзя
    assert len(opens) == 2
    src.release()


def test_probe_skips_index_held_by_pipeline(monkeypatch):
    def fake_probe(max_index=8, budget_s=4.0, should_stop=None, devices=None,
                   width=1280, height=720):
        return [{"index": i, "ok": True, "name": "", "path": "", "vid": "",
                 "pid": "", "fps": 30.0, "dark": False, "stale": False,
                 "mean": 10.0, "width": 1280, "height": 720, "fourcc": "MJPG",
                 "backend": "DSHOW", "preview": None, "seen": True}
                for i in range(3)]

    monkeypatch.setattr(fs.cn, "_dshow_devices", lambda timeout_s=6.0: [])
    monkeypatch.setattr(fs.cn, "probe_cameras", fake_probe)
    got = [r["index"] for r in fs.probe_cameras(skip_index=1)]
    assert got == [0, 2], "индекс активной камеры конвейера открывать нельзя"
