"""Тесты подсистемы имён камер (infra/camera_names.py).

Чистая логика (match_names / resolve_camera_index) тестируется без железа;
WinRT-перечисление и проба — «мягко»: проверяется структура и корректное
поведение при недоступности (не-Windows / нет пакета winrt -> пустые списки).
"""
import types

import cv2
import numpy as np

from app.adapters import camera_names as cn


class _Cfg(types.SimpleNamespace):
    camera_name = ""


def _probe(index, ok=True, seen=None):
    return {"index": index, "ok": ok, "seen": seen if seen is not None else ok}


# ---------------------------------------------------------------------- #
# match_names — чистая логика сопоставления                               #
# ---------------------------------------------------------------------- #

def test_match_names_pairs_by_order(monkeypatch):
    """Рабочие индексы (в порядке индекса) <-> имена из WinRT (в порядке списка)."""
    monkeypatch.setattr(cn, "_winrt_device_names", lambda timeout_s=6.0:
                        ["Cam A", "Cam B"])
    results = [_probe(0, ok=True), _probe(1, ok=False), _probe(2, ok=True),
               _probe(3, ok=False, seen=True)]
    assert cn.match_names(results) == {0: "Cam A", 2: "Cam B"}


def test_match_names_unsorted_input(monkeypatch):
    """Порядок списка пробы не важен — сопоставление по сортировке индексов."""
    monkeypatch.setattr(cn, "_winrt_device_names", lambda timeout_s=6.0:
                        ["Cam A", "Cam B"])
    results = [_probe(2, ok=True), _probe(0, ok=True), _probe(5, ok=False)]
    assert cn.match_names(results) == {0: "Cam A", 2: "Cam B"}


def test_match_names_count_mismatch_returns_empty(monkeypatch):
    """Количества не совпали (камера занята, PnP-сбой) -> без имён вообще:
    лучше «Камера N», чем НЕ ТО ИМЯ."""
    monkeypatch.setattr(cn, "_winrt_device_names", lambda timeout_s=6.0:
                        ["Cam A", "Cam B", "Cam C"])
    results = [_probe(0, ok=True), _probe(1, ok=True)]
    assert cn.match_names(results) == {}


def test_match_names_no_winrt_returns_empty(monkeypatch):
    """WinRT недоступен (нет пакета / не Windows) -> {} — GUI работает без имён."""
    monkeypatch.setattr(cn, "_winrt_device_names", lambda timeout_s=6.0: [])
    assert cn.match_names([_probe(0, ok=True)]) == {}


# ---------------------------------------------------------------------- #
# resolve_camera_index                                                    #
# ---------------------------------------------------------------------- #

def test_resolve_camera_index_found(monkeypatch):
    monkeypatch.setattr(cn, "_winrt_device_names", lambda timeout_s=6.0:
                        ["Laptop Cam", "Monitor Cam"])
    results = [_probe(0, ok=True), _probe(2, ok=True)]
    cfg = _Cfg(camera_name="Monitor Cam")
    assert cn.resolve_camera_index(cfg, results) == 2


def test_resolve_camera_index_not_found():
    cfg = _Cfg(camera_name="No Such Cam")
    assert cn.resolve_camera_index(cfg, [{}]) is None


def test_resolve_camera_index_empty_name(monkeypatch):
    """Имя не сохранено ("" ) -> None, WinRT даже не запрашиваем."""
    called = []
    monkeypatch.setattr(cn, "_winrt_device_names",
                        lambda timeout_s=6.0: called.append(1) or ["x"])
    assert cn.resolve_camera_index(_Cfg(camera_name=""), [{}]) is None
    assert not called


# ---------------------------------------------------------------------- #
# _winrt_device_names / probe_cameras — «мягко», без жёстких ожиданий     #
# ---------------------------------------------------------------------- #

def test_winrt_names_returns_list():
    """На Windows с пакетом winrt — список (возможно, пустой); без него — []."""
    names = cn._winrt_device_names(timeout_s=8.0)
    assert isinstance(names, list)
    assert all(isinstance(n, str) for n in names)


def test_probe_cameras_structure(monkeypatch):
    """Структура результата: по одному dict на индекс, обязательные поля."""
    monkeypatch.setattr(cn, "_dshow_devices", lambda timeout_s=6.0: [])
    results = cn.probe_cameras(max_index=2, budget_s=2.0)
    assert [r["index"] for r in results] == [0, 1]
    for r in results:
        # схема этого проекта: плюс backend (какой бэкенд отдал кадр — подсказка
        # конвейеру) и preview (миниатюра для GUI; сейчас не заполняется)
        assert set(r) == {"index", "ok", "seen", "name", "path", "vid", "pid",
                          "fps", "dark", "stale", "mean", "width", "height",
                          "fourcc", "backend", "preview"}
        assert isinstance(r["ok"], bool)
        assert isinstance(r["name"], str)


# ---------------------------------------------------------------------- #
# attach_identity — привязка имени/пути к индексу ПО ПОЗИЦИИ              #
# ---------------------------------------------------------------------- #

def _dev(index, name, path="", vid="", pid=""):
    return {"index": index, "name": name, "path": path, "vid": vid, "pid": pid}


def test_attach_identity_is_positional_not_count_based():
    """Имена берутся из DirectShow-перечисления по индексу.

    Раньше при несовпадении «рабочих индексов» и «имён» имена терялись
    полностью. Теперь индекс i = i-тый фильтр категории, поэтому лишние
    виртуальные фильтры и молчащие индексы имена не сбивают.
    """
    devs = [_dev(0, "ChromaCam", r"\\?\root#image#0000#{guid}\global"),
            _dev(1, "c922 Pro Stream Webcam",
                 r"\\?\usb#vid_046d&pid_08e2&mi_00#{guid}\global", "046d", "08e2"),
            _dev(2, "OBS Virtual Camera")]
    results = [{"index": 0, "ok": False}, {"index": 1, "ok": True},
               {"index": 2, "ok": True}]
    cn.attach_identity(results, devices=devs)
    assert results[1]["name"] == "c922 Pro Stream Webcam"
    assert results[1]["vid"] == "046d" and results[1]["pid"] == "08e2"
    assert results[2]["name"] == "OBS Virtual Camera"


def test_attach_identity_falls_back_to_winrt(monkeypatch):
    """DirectShow недоступно (нет comtypes/ffmpeg) — работаем по WinRT."""
    monkeypatch.setattr(cn, "_dshow_devices", lambda timeout_s=6.0: [])
    monkeypatch.setattr(cn, "_winrt_device_names", lambda timeout_s=6.0:
                        ["Cam A", "Cam B"])
    results = [_probe(0, ok=True), _probe(1, ok=True)]
    cn.attach_identity(results)
    assert [r["name"] for r in results] == ["Cam A", "Cam B"]


def test_resolve_camera_index_by_path_wins_over_name(monkeypatch):
    """Путь устройства — главный признак: имя могло повториться/исчезнуть."""
    monkeypatch.setattr(cn, "_dshow_devices", lambda timeout_s=6.0: [])
    results = [
        {"index": 0, "ok": True, "name": "c922 Pro Stream Webcam",
         "path": r"@device_pnp_\\?\usb#vid_046d&pid_08e2#{g}\global"},
        {"index": 3, "ok": True, "name": "c922 Pro Stream Webcam",
         "path": r"\\?\usb#vid_046d&pid_08e2&mi_00#{g}\global"},
    ]
    cfg = _Cfg(camera_name="c922 Pro Stream Webcam",
               camera_path=r"\\?\usb#vid_046d&pid_08e2&mi_00#{g}\global")
    assert cn.resolve_camera_index(cfg, results) == 3


def test_resolve_camera_index_by_name_from_probe(monkeypatch):
    """Пути нет — берём имя, которое уже пришло из DirectShow-пробы."""
    monkeypatch.setattr(cn, "_dshow_devices", lambda timeout_s=6.0: [])
    results = [{"index": 1, "ok": True, "name": "ChromaCam", "path": ""},
               {"index": 2, "ok": True, "name": "c922", "path": ""}]
    assert cn.resolve_camera_index(_Cfg(camera_name="c922"), results) == 2


# ---------------------------------------------------------------------- #
# _frame_stats — «камера работает, но бесполезна»                          #
# ---------------------------------------------------------------------- #

def _frames(n, value=100.0, step=0.0):
    return [np.full((8, 8, 3), value + i * step, dtype=np.uint8)
            for i in range(n)]


def test_frame_stats_live_camera():
    st = cn._frame_stats(_frames(4, step=20.0), span_s=1.0)
    assert st["fps"] == 3.0 and not st["dark"] and not st["stale"]


def test_frame_stats_frozen_virtual_camera():
    """ChromaCam без стрима: 60 «кадров/с» одной и той же картинки -> stale."""
    st = cn._frame_stats(_frames(4), span_s=0.06)
    assert st["fps"] > 30 and st["stale"]


def test_frame_stats_black_camera():
    st = cn._frame_stats(_frames(2, value=0.0, step=1.0), span_s=1.0)
    assert st["dark"] and not st["stale"]


def test_frame_stats_no_frames():
    st = cn._frame_stats([], span_s=3.0)
    assert st == {"fps": 0.0, "dark": True, "stale": True, "mean": 0.0}


def test_frame_stats_single_frame_is_not_stale():
    """Один кадр за бюджет — про «stale» ничего не известно: не вешаем ярлык."""
    st = cn._frame_stats(_frames(1, step=0.0), span_s=1.0)
    assert st["fps"] == 1.0 and not st["dark"]


# ---------------------------------------------------------------------- #
# pick_live_camera — выбор живой камеры (реальный баг: ChromaCam 64 fps    #
# «быстрее» живой c922 4 fps, но картинка стоит)                          #
# ---------------------------------------------------------------------- #

def _res(index, ok=True, fps=1.0, dark=False, stale=False, name="",
         w=1280, h=720, mean=100.0):
    return {"index": index, "ok": ok, "seen": ok, "name": name, "fps": fps,
            "dark": dark, "stale": stale, "mean": mean, "width": w, "height": h}


def test_pick_live_beats_fast_frozen_camera():
    live = _res(1, fps=3.9, name="c922 Pro Stream Webcam")
    frozen = _res(2, fps=64.0, stale=True, name="ChromaCam")
    assert cn.pick_live_camera([frozen, live], current_index=2) == 1


def test_pick_live_ignores_black_camera():
    black = _res(0, fps=30.0, dark=True)
    dim = _res(1, fps=4.0, mean=80.0)
    assert cn.pick_live_camera([black, dim]) == 1


def test_pick_live_all_frozen_takes_fastest():
    """Явно разрешаем застывшие («покажи хоть что-нибудь») -> берём быстрый."""
    a, b = _res(1, fps=5.0, stale=True), _res(2, fps=60.0, stale=True)
    assert cn.pick_live_camera([a, b], allow_stale=True) == 2


def test_pick_live_skips_frozen_by_default():
    """Регресс: «открылась виртуальная камера вместо живой».

    Если живых камер в пробе нет — авто-выбор обязан вернуть None
    (остаёмся на выборе пользователя + предупреждение в статус-баре),
    а НЕ переключаться на ChromaCam с застывшей картинкой.
    """
    frozen = _res(2, fps=60.0, stale=True, name="ChromaCam")
    black = _res(3, fps=30.0, dark=True, name="OBS Virtual Camera")
    assert cn.pick_live_camera([frozen, black], current_index=1) is None


def test_pick_live_tie_keeps_current():
    """При равных качествах выбор пользователя не прыгает."""
    a, b = _res(1, fps=30.0), _res(2, fps=30.0)
    assert cn.pick_live_camera([a, b], current_index=2) == 2


def test_pick_live_none_when_no_frames():
    assert cn.pick_live_camera([_res(0, ok=False), _res(1, ok=False)]) is None


# ---------------------------------------------------------------------- #
# describe — подпись в списках GUI                                        #
# ---------------------------------------------------------------------- #

def test_describe_shows_name_fps_and_warning():
    r = _res(2, fps=64.0, stale=True, name="ChromaCam")
    txt = cn.describe(r)
    assert "ChromaCam" in txt and "64 fps" in txt and "1280x720" in txt
    assert "неподвижный" in txt


def test_describe_dead_index():
    assert "кадр не получен" in cn.describe(_res(0, ok=False))

# ---------------------------------------------------------------------- #
# camera_problem — «настроенная камера бесполезна» (решение GUI)          #
# ---------------------------------------------------------------------- #

def test_camera_problem_ok_camera():
    assert cn.camera_problem(_res(1, fps=30.0)) is None


def test_camera_problem_dead_index():
    assert cn.camera_problem(_res(1, ok=False)) == "не отдала ни одного кадра"
    assert cn.camera_problem(None) == "не отдала ни одного кадра"


def test_camera_problem_black_frames():
    assert cn.camera_problem(_res(1, fps=5.0, dark=True)) == \
        "кадры чёрные — потока нет"


def test_camera_problem_frozen_is_not_fatal():
    """Стоящая картинка — подсказка, а не повод переключать камеру."""
    assert cn.camera_problem(_res(1, fps=30.0, stale=True)) is None


# ---------------------------------------------------------------------- #
# fourcc — что камера РЕАЛЬНО выбрала (set() может молча не сработать)     #
# ---------------------------------------------------------------------- #

class _FakeFourccCap:
    def __init__(self, value, accept=True):
        self.value, self.accept, self.order = value, accept, []

    def set(self, prop, v):
        self.order.append(prop)
        if prop == cv2.CAP_PROP_FOURCC and self.accept:
            self.value = int(v)
        return True

    def get(self, prop):
        return self.value if prop == cv2.CAP_PROP_FOURCC else 0


def test_fourcc_name_decodes_what_camera_chose():
    assert cn.fourcc_name(_FakeFourccCap(cv2.VideoWriter_fourcc(*"YUY2"))) == "YUY2"
    assert cn.fourcc_name(_FakeFourccCap(0)) == "?"


def test_setup_capture_tries_resolution_first_then_fourcc():
    """Замерено на c922/OpenCV 4.11: MJPG принимается только так (20 fps вместо 4)."""
    cap = _FakeFourccCap(cv2.VideoWriter_fourcc(*"YUY2"))
    assert cn.setup_capture(cap, 1920, 1080, fps=30) == "MJPG"
    o = cap.order
    assert o.index(cv2.CAP_PROP_FRAME_WIDTH) < o.index(cv2.CAP_PROP_FOURCC)


def test_setup_capture_falls_back_to_fourcc_first():
    """Камеры из рецепта opencv/opencv#9084 принимают MJPG только при FOURCC первым.

    Фейк СБРАСЫВАЕТ состояние на get(): каждая попытка setup_capture — это
    новая перенастройка фильтра, «память» о set(WIDTH) из предыдущей попытки
    отношения к ней не имеет (без этого тест проверял не откат, а историю
    вызовов — и падал даже на прежней реализации).
    """
    class _OnlyFourccFirst:
        def __init__(self):
            self.value = cv2.VideoWriter_fourcc(*"YUY2")
            self.width_set = False

        def set(self, prop, v):
            if prop == cv2.CAP_PROP_FOURCC and not self.width_set:
                self.value = int(v)      # принимает, только если разрешение ещё не ставили
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                self.width_set = True
            return True

        def get(self, prop):
            self.width_set = False       # конец текущей перенастройки
            return self.value if prop == cv2.CAP_PROP_FOURCC else 0

    cap = _OnlyFourccFirst()
    assert cn.setup_capture(cap, 1920, 1080, fps=30) == "MJPG"


def test_setup_capture_reports_refusal():
    """Камера не приняла MJPG -> fourcc остаётся YUY2 (и это видно в GUI)."""
    cap = _FakeFourccCap(cv2.VideoWriter_fourcc(*"YUY2"), accept=False)
    assert cn.setup_capture(cap, 1920, 1080, fps=30) == "YUY2"


# ---------------------------------------------------------------------- #
# Физическая идентификация: «покажи, какая камера твоя»                   #
# ---------------------------------------------------------------------- #

def _frames_moving(n, step=30.0):
    return [np.full((6, 6, 3), i * step, dtype=np.uint8) for i in range(n)]


def test_motion_score_zero_for_single_frame():
    assert cn.motion_score(_frames_moving(1)) == 0.0
    assert cn.motion_score([]) == 0.0


def test_motion_score_sees_hand_and_ignores_jpeg_noise():
    still = [np.full((6, 6, 3), 100, dtype=np.uint8) for _ in range(4)]
    assert cn.motion_score(still) == 0.0
    assert cn.motion_score(_frames_moving(4)) > 10


def test_pick_by_motion_picks_moving_camera():
    res = [{"index": 0, "motion": 0.2, "dark": False},
           {"index": 1, "motion": 42.0, "dark": False},
           {"index": 2, "motion": 15.0, "dark": False}]
    assert cn.pick_by_motion(res) == 1


def test_pick_by_motion_none_when_nothing_moved():
    res = [{"index": 0, "motion": 0.4, "dark": False},
           {"index": 1, "motion": 0.1, "dark": False}]
    assert cn.pick_by_motion(res) is None


def test_pick_by_motion_ignores_black_frames():
    """«Движение» в чёрном кадре — шум, а не камера."""
    res = [{"index": 0, "motion": 60.0, "dark": True},
           {"index": 1, "motion": 9.0, "dark": False}]
    assert cn.pick_by_motion(res) == 1


# ---------------------------------------------------------------------- #
# Потоки пробы: выход процесса не должен зависать (реальный баг)          #
# ---------------------------------------------------------------------- #

def test_wait_pending_probes_returns_zero_when_clean():
    assert cn.wait_pending_probes(grace_s=0.5) == 0


def test_describe_silent_device_is_not_called_black():
    """Открылась и молчит → «кадр не получен», а не «чёрный»: считать нечего.

    Замер MSMF на c922 (0 кадров за бюджет) показал, что подписи «чёрный» и
    «неподвижный» для молчащего устройства только путают: mean=0 там потому,
    что кадра нет вовсе.
    """
    silent = {"index": 1, "name": "c922 Pro Stream Webcam", "ok": False,
              "seen": False, "fps": 0.0, "dark": True, "stale": True,
              "mean": 0.0}
    got = cn.describe(silent)
    assert got == "c922 Pro Stream Webcam · кадр не получен", got
    assert "чёрный" not in got and "неподвижный" not in got
    black = {"index": 1, "name": "ChromaCam", "ok": True, "seen": True,
             "fps": 60.0, "dark": True, "stale": False, "mean": 0.4,
             "width": 1280, "height": 720, "fourcc": "MJPG"}
    assert "кадр чёрный" in cn.describe(black)
