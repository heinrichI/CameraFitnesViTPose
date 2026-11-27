"""Тест DirectShow-перечисления (infra/dshow_names.py).

Парсинг и сопоставление — чистые функции, железа не требуют. Реальное
перечисление проверяется «мягко»: оно может быть недоступно (не Windows,
нет comtypes/ffmpeg) и тогда обязано вернуть [].
"""
import pathlib

import pytest

from app.adapters import dshow_names as dn

FF_LIST = r'''
Input #0, dshow, from 'dummy':
[dshow @ 000001a5] DirectShow video devices (some may be both video and audio devices)
[dshow @ 000001a5]  "ChromaCam"
[dshow @ 000001a5]     Alternative name "@device_pnp_\\?\root#image#0000#{65e8773d-8f56-11d0-a3b9-00a0c9223196}\global"
[dshow @ 000001a5]  "Logitech c922 Pro Stream Webcam"
[dshow @ 000001a5]     Alternative name "@device_pnp_\\?\usb#vid_046d&pid_08e2&mi_00#6&2f3f6ea&0&0000#{65e8773d-8f56-11d0-a3b9-00a0c9223196}\global"
[dshow @ 000001a5]  "OBS Virtual Camera"
[dshow @ 000001a5]     Alternative name "@device_sw_{860BB310-5D01-11D0-BD3B-00A0C911CE86}\{A3FCE0F5-3493-419F-958A-ABA1250EC20B}"
[dshow @ 000001a5] DirectShow audio devices
[dshow @ 000001a5] Could not enumerate audio only devices (or none found).
'''


def test_parse_ffmpeg_devices_order_is_index_order():
    """Индексы = позиция в перечислении = индексы cv2.VideoCapture(i, CAP_DSHOW)."""
    devs = dn.parse_ffmpeg_devices(FF_LIST)
    assert [d["index"] for d in devs] == [0, 1, 2]
    assert [d["name"] for d in devs] == ["ChromaCam",
                                         "Logitech c922 Pro Stream Webcam",
                                         "OBS Virtual Camera"]


def test_parse_ffmpeg_devices_path_attached_to_right_camera():
    """Alternative name относится к СВОЕЙ камере (ошибка на ровном месте)."""
    devs = dn.parse_ffmpeg_devices(FF_LIST)
    assert "usb#vid_046d" in devs[1]["path"]
    assert "root#image" in devs[0]["path"]
    assert devs[2]["path"].startswith("@device_sw_")


def test_parse_ffmpeg_devices_vid_pid():
    devs = dn.parse_ffmpeg_devices(FF_LIST)
    assert (devs[1]["vid"], devs[1]["pid"]) == ("046d", "08e2")
    assert devs[0]["vid"] == ""          # виртуальный фильтр — не USB


def test_parse_ffmpeg_devices_stops_at_audio():
    assert all("audio" not in d["name"].lower()
               for d in dn.parse_ffmpeg_devices(FF_LIST))


def test_parse_ffmpeg_devices_name_without_alt_name():
    """У части фильтров Alternative name нет — индекс от этого не съезжает."""
    txt = ('[dshow @ 1] DirectShow video devices\n'
           '[dshow @ 1]  "Cam A"\n'
           '[dshow @ 1]  "Cam B"\n'
           '[dshow @ 1]     Alternative name "@device_sw_{x}"\n')
    devs = dn.parse_ffmpeg_devices(txt)
    assert [(d["index"], d["name"], d["path"]) for d in devs] == \
        [(0, "Cam A", ""), (1, "Cam B", "@device_sw_{x}")]


def test_normalize_path_unifies_com_and_ffmpeg():
    """COM даёт DevicePath, ffmpeg — moniker с префиксом: сравнение сходится."""
    com = r"\\?\usb#vid_046d&pid_08e2&mi_00#6&2F3F6EA&0&0000#{GUID}\global"
    ff = r"@device_pnp_\\?\USB#VID_046D&PID_08E2&MI_00#6&2f3f6ea&0&0000#{guid}\global"
    assert dn.normalize_path(com) == dn.normalize_path(ff)


def test_find_by_path_and_name():
    devs = dn.parse_ffmpeg_devices(FF_LIST)
    hit = dn.find_by_path(devs, r"\\?\USB#vid_046d&pid_08e2&mi_00#6&2f3f6ea&0&0000#{g}\global"
                           .replace("{g}", "{65e8773d-8f56-11d0-a3b9-00a0c9223196}"))
    assert hit and hit["name"] == "Logitech c922 Pro Stream Webcam"
    assert dn.find_by_path(devs, "") is None
    assert dn.find_by_name(devs, "chromacam")["index"] == 0
    assert dn.find_by_name(devs, "нет такой") is None


def test_describe_identity_shows_vid_pid():
    d = {"name": "c922", "vid": "046d", "pid": "08e2"}
    assert dn.describe_identity(d) == "c922 [046d:08e2]"
    assert dn.describe_identity(None) == ""


def test_enumerate_devices_returns_list_without_exploding():
    """Не Windows / нет comtypes и ffmpeg -> [] (приложение живёт без имён)."""
    assert isinstance(dn.enumerate_devices(timeout_s=8.0), list)


def test_parse_device_path_tolerates_garbage():
    assert dn.parse_device_path("") == {"vid": "", "pid": ""}
    assert dn.parse_device_path("@device_sw_{860BB310-...}") == {"vid": "", "pid": ""}


FFMPEG_OPTIONS = """
[dshow @ 0000023a] DirectShow video device options (from video devices)
[dshow @ 0000023a]  Pin "Запись" (alternative pin name "0")
[dshow @ 0000023a]   pixel_format=yuyv422  min s=640x480 fps=5 max s=640x480 fps=30
[dshow @ 0000023a]   pixel_format=yuyv422  min s=640x480 fps=5 max s=640x480 fps=30
[dshow @ 0000023a]   pixel_format=yuyv422  min s=1920x1080 fps=5 max s=1920x1080 fps=5
[dshow @ 0000023a]   vcodec=mjpeg  min s=1920x1080 fps=5 max s=1920x1080 fps=30
[dshow @ 0000023a]   vcodec=mjpeg  min s=1280x720 fps=5 max s=1280x720 fps=60.0002
"""


def test_parse_ffmpeg_options_declared_modes():
    """Режимы камеры = то, что она заявляет через IAMStreamConfig.

    Разбор нужен, чтобы не «угадывать» разрешение: OpenCV не может выбрать
    режим, которого нет в этом списке (замер: YUY2@1080p у c922 предельно
    5 fps — ровно столько и измеряется).
    """
    got = dn.parse_ffmpeg_options(FFMPEG_OPTIONS)
    assert len(got) == 4, got            # дубликаты схлопнуты
    assert {(m["format"], m["width"], m["height"], m["max_fps"])
            for m in got} == {
        ("YUY2", 640, 480, 30.0), ("YUY2", 1920, 1080, 5.0),
        ("MJPG", 1920, 1080, 30.0), ("MJPG", 1280, 720, 60.0)}
    # сортировка по возрастанию разрешения, формат — вторым ключом
    assert got[0]["width"] * got[0]["height"] < got[-1]["width"] * got[-1]["height"]
    assert dn.parse_ffmpeg_options("") == []
    assert dn.parse_ffmpeg_options("совсем другой вывод") == []


def test_enumerate_twice_in_one_process_does_not_crash(tmp_path):
    """comtypes отпускает интерфейс в __del__ → Release().

    Если COM-ссылки доживают до CoUninitialize, Release() попадает в разрушенный
    апартамент: это access violation в потоке, т.е. сегфолт всего процесса, а не
    исключение (поймано вторым enumerate_devices() в tools/camera_bench.py).
    Проверяем в дочернем процессе — свой сегфолт pytest не переживёт.
    """
    import importlib.util
    import subprocess
    import sys

    if sys.platform != "win32" or importlib.util.find_spec("comtypes") is None:
        pytest.skip("нужны Windows и comtypes")
    root = pathlib.Path(__file__).resolve().parents[1]
    code = ("from app.adapters import dshow_names as dn\n"
            "for _ in range(4):\n"
            "    dn.enumerate_devices()\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(root),
                       capture_output=True, text=True, timeout=90)
    assert r.returncode == 0, f"rc={r.returncode}\n{r.stderr[-600:]}"
