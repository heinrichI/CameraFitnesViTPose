"""Тесты согласования режима камеры (camera_names.open_capture/mode_params).

Смысл: режим (разрешение + MJPG) запрашивается ОДНИМ вызовом open(index, api,
params) — бэкенд DSHOW применяет параметры ДО открытия. Серия `set()` после
открытия опасна: `set(FOURCC)` перезаписывает ожидающие W/H текущим размером,
а `set(FPS)` пересобирает поток без fourcc (opencv/opencv#9084). Здесь это
проверяется на фейковом VideoCapture — без железа.
"""
import cv2

from app.adapters import camera_names as cn


class FakeCap:
    """Минимальный cv2.VideoCapture: помнит params и порядок set().

    accept_at_open — камера приняла режим, запрошенный при открытии;
    accept_set_fourcc — принимает MJPG только через set() (старые сборки);
    fps_breaks_mode — set(FPS) роняет режим обратно в YUY2 (как на Windows).
    """

    def __init__(self, index, api, params=None, *, accept_at_open=True,
                 accept_set_fourcc=True, fps_breaks_mode=False):
        self.index, self.api, self.params = index, api, list(params or [])
        self.sets = []
        self.released = False
        mjpg = cv2.VideoWriter_fourcc(*"MJPG")
        want_mjpg = mjpg in self.params
        if accept_at_open and want_mjpg:
            self.fourcc = "MJPG"
        else:
            self.fourcc = "YUY2"
        self._accept_set_fourcc = accept_set_fourcc
        self._fps_breaks_mode = fps_breaks_mode

    def isOpened(self):
        return True

    def set(self, prop, value):
        self.sets.append(prop)
        if prop == cv2.CAP_PROP_FOURCC:
            if self._accept_set_fourcc:
                self.fourcc = "MJPG"
        elif prop == cv2.CAP_PROP_FPS and self._fps_breaks_mode:
            self.fourcc = "YUY2"
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FOURCC:
            return cv2.VideoWriter_fourcc(*self.fourcc)
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return 1280
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return 720
        return 0

    def release(self):
        self.released = True


def _factory(monkeypatch, **kwargs):
    made = []

    def factory(index, api, params=None):
        cap = FakeCap(index, api, params, **kwargs)
        made.append(cap)
        return cap

    monkeypatch.setattr(cn.cv2, "VideoCapture", factory)
    return made


def test_mode_params_requests_w_h_fourcc():
    mjpg = cv2.VideoWriter_fourcc(*"MJPG")
    p = cn.mode_params(1920, 1080, mjpg)
    assert p == [cv2.CAP_PROP_FRAME_WIDTH, 1920, cv2.CAP_PROP_FRAME_HEIGHT, 1080,
                 cv2.CAP_PROP_FOURCC, mjpg]


def test_mode_params_without_fourcc():
    p = cn.mode_params(640, 480, None)
    assert cv2.CAP_PROP_FOURCC not in p


def test_mode_is_negotiated_at_open_without_set_calls(monkeypatch):
    """Камера приняла режим при открытии → никаких set() (порядок не важен)."""
    made = _factory(monkeypatch, accept_at_open=True)
    cap, fourcc = cn.open_capture(0, cv2.CAP_DSHOW, 1280, 720, fps=30)
    assert fourcc == "MJPG"
    assert made[0].params and cv2.CAP_PROP_FOURCC in made[0].params
    assert cv2.CAP_PROP_FOURCC not in made[0].sets
    # FPS не просим вообще: запрос уже согласован при открытии, а set(FPS) в
    # DSHOW пересобирает поток без fourcc. Замер на живой c922 (1920x1080):
    # после set(FPS=30) кодек стал YUY2, а fps — 5 вместо 30 («чёрный экран»).
    assert made[0].sets == []


def test_corrective_pass_only_when_asked(monkeypatch):
    """Режим не принят при открытии: с correct=True делаем проход set(),
    без него — нет (пробе камер лишняя перенастройка стоит ~2 с)."""
    made = _factory(monkeypatch, accept_at_open=False)
    cap, fourcc = cn.open_capture(1, cv2.CAP_DSHOW, 1280, 720)
    assert fourcc == "MJPG"
    assert cv2.CAP_PROP_FOURCC in made[0].sets
    # ширина шла ДО fourcc — иначе бэкенд потеряет запрошенное разрешение
    assert made[0].sets.index(cv2.CAP_PROP_FRAME_WIDTH) < \
        made[0].sets.index(cv2.CAP_PROP_FOURCC)

    made2 = _factory(monkeypatch, accept_at_open=False)
    cap2, fourcc2 = cn.open_capture(1, cv2.CAP_DSHOW, 1280, 720,
                                    correct_if_not_mjpeg=False)
    assert made2[0].sets == []
    assert fourcc2 == "YUY2"


def test_fps_not_requested_while_mode_is_uncompressed(monkeypatch):
    """Пока FOURCC не MJPG, FPS не трогаем: set(FPS) пересобирает поток."""
    made = _factory(monkeypatch, accept_at_open=False)
    cn.open_capture(0, cv2.CAP_DSHOW, 1280, 720, fps=30,
                    correct_if_not_mjpeg=False)
    assert cv2.CAP_PROP_FPS not in made[0].sets


def test_negotiate_fps_reports_broken_mode(monkeypatch):
    """Если FPS-запрос сломал режим — это видно по возврату (в лог и в GUI)."""
    cap = FakeCap(0, cv2.CAP_DSHOW, fps_breaks_mode=True)
    cap.fourcc = "MJPG"
    assert cn.negotiate_fps(cap, 30) == "YUY2"


def test_buffersize_is_not_claimed_for_dshow(monkeypatch):
    """В cap_dshow.cpp CAP_PROP_BUFFERSIZE нет: set() не вызываем и не врём."""
    made = _factory(monkeypatch)
    cap, _ = cn.open_capture(0, cv2.CAP_DSHOW, 1280, 720)
    assert cv2.CAP_PROP_BUFFERSIZE not in made[0].sets

    made2 = _factory(monkeypatch)
    cap2, _ = cn.open_capture(0, cv2.CAP_MSMF, 1280, 720)
    assert cv2.CAP_PROP_BUFFERSIZE in made2[0].sets


def test_params_rejected_entirely_falls_back_to_plain_open(monkeypatch):
    """Замерено tools/camera_bench.py: MSMF отвечает «can't set property 6» на
    FOURCC в параметрах open() и камера не открывается ВОВСЕ. Значит нужен
    откат: открыться без параметров, режим потом попросить через set()."""
    made = []

    class _ClosedWithParams(FakeCap):
        """Открыться с параметрами нельзя (MSMF-отказ), без параметров — можно."""

        def __init__(self, index, api, params=None, **kw):
            super().__init__(index, api, params, **kw)
            self._asked_params = bool(params)

        def isOpened(self):
            return not self._asked_params

    def factory(index, api, params=None):
        cap = _ClosedWithParams(index, api, params, accept_at_open=False)
        made.append(cap)
        return cap

    monkeypatch.setattr(cn.cv2, "VideoCapture", factory)
    cap, fourcc = cn.open_capture(0, cv2.CAP_MSMF, 1280, 720)
    assert cap.isOpened(), "второе (без параметров) открытие должно сработать"
    assert made[-1].params == []          # откатился на VideoCapture(index, api)
    assert fourcc == "MJPG"               # режим добились через set()
    assert cv2.CAP_PROP_FOURCC in made[-1].sets


def test_fps_on_fallback_path_is_reverted_if_codec_breaks(monkeypatch):
    """Fallback (бэкенд отверг params при открытии): FPS просим, но режим бережём.

    Если set(FPS) всё-таки сломал кодек — режим восстанавливается, иначе
    камера уезжает в несжатый YUY2 и на 1080p выдаёт 5 кадров/с.
    """
    made = []

    class FallbackCap(FakeCap):
        """Открытие с параметрами не открывается (MSMF-отказ) → open_capture
        откатывается на plain-open, где режим ставится через set(); но set(FPS)
        ломает кодек обратно в YUY2 — ровно то, что делает DSHOW на Windows."""

        def __init__(self, index, api, params=None, **kw):
            super().__init__(index, api, params, accept_set_fourcc=True,
                             fps_breaks_mode=True, **kw)
            self._asked_params = bool(params)

        def isOpened(self):
            return not self._asked_params

    def factory(index, api, params=None):
        cap = FallbackCap(index, api, params)
        made.append(cap)
        return cap

    monkeypatch.setattr(cn.cv2, "VideoCapture", factory)
    cap, fourcc = cn.open_capture(0, cv2.CAP_MSMF, 1920, 1080, fps=30)
    sets = made[-1].sets
    assert cv2.CAP_PROP_FPS in sets, f"запрос FPS на fallback-пути был: {sets}"
    assert fourcc == "MJPG", f"режим должен быть восстановлен, получилось {fourcc}"
    assert sets.count(cv2.CAP_PROP_FOURCC) >= 2, f"откат режима не вызван: {sets}"
