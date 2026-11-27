"""DirectShow-перечисление видео-устройств (только Windows): индекс + имя + путь.

Зачем это нужно
--------------
OpenCV открывает камеру **только по индексу**, и этот индекс — позиция в
перечислении категории `CLSID_VideoInputDeviceCategory`
(`cap_dshow.cpp`, `videoInput::listDevices` → `getDevice(..., deviceId)`).
Открыть камеру по имени OpenCV не умеет ни одним бэкендом (сам и сообщает:
«backend is generally available but can't be used to capture by name»).

Поэтому, чтобы не гадать, какая строка «c922 Pro Stream Webcam» какому индексу
принадлежит, нужно перечислить **ту же самую категорию тем же механизмом**,
которым пользуется OpenCV. Здесь так и делаем: `CLSID_SystemDeviceEnum` +
`CreateClassEnumerator(CLSID_VideoInputDeviceCategory)` + свойства moniker'а
`FriendlyName` / `DevicePath`. Порядок moniker'ов тот же → индекс из этого
списка совпадает с `cv2.VideoCapture(index, cv2.CAP_DSHOW)` позиционно.

Для сравнения: WinRT (`DeviceInformation.FindAll`) перечисляет устройства в
СВОЁМ порядке, и на машине, где часть устройств — виртуальные фильтры,
числа и порядок расходятся (было: WinRT 1 устройство, рабочих DSHOW-индексов
2 → имена терялись). WinRT оставлен как запасной вариант.

`DevicePath` (он же «Alternative name» moniker'а у ffmpeg, он же
`DeviceInformation.Id` у WinRT) — стабильный идентификатор устройства:
в нём зашиты VID/PID и экземпляр PnP. Его и надо хранить в settings.json,
а имя — только показывать пользователю.

Два независимых источника, оба опциональны:
  1. COM напрямую (`comtypes`) — основной;
  2. `ffmpeg -f dshow -list_devices` — тот же порядок категории; если ffmpeg
     есть в PATH, имена и пути получаем без новых зависимостей.

Нет ни одного (не Windows / нет comtypes / нет ffmpeg) → `[]`: приложение
работает как раньше, просто без имён.

COM-описание интерфейсов — по образцу MIT-проекта
`JohnHardy/pyUSBCameraIndex` (src/pyusbcameraindex/directshow.py).
"""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
import sys
import threading
from typing import Dict, List, Optional

log = logging.getLogger("dshow_names")

IS_WINDOWS = sys.platform == "win32"

# CLSID/IID (strmif.h / objidl.h)
CLSID_SYSTEM_DEVICE_ENUM = "{62BE5D10-60EB-11d0-BD3B-00A0C911CE86}"
CLSID_VIDEO_INPUT_DEVICE_CATEGORY = "{860BB310-5D01-11d0-BD3B-00A0C911CE86}"

_VID_PID_RE = re.compile(r"vid_([0-9A-Fa-f]{4})&pid_([0-9A-Fa-f]{4})")
# ffmpeg: '[dshow @ 0x..]  "ChromaCam"' и следующей строкой Alternative name
_FF_NAME_RE = re.compile(r'"(?P<name>[^"]+)"\s*$')
_FF_ALT_RE = re.compile(r'Alternative name\s+"(?P<path>[^"]+)"')


# ---------------------------------------------------------------------- #
# Чистые функции (парсинг/нормализация) — тестируются без железа          #
# ---------------------------------------------------------------------- #

def normalize_path(path: str) -> str:
    r"""Ключ для сравнения DevicePath.

    Один и тот же путь приходит в трёх видах:
      COM/DevicePath      \?\usb#vid_046d&pid_08e2&mi_00#6&1a&0&0000#{guid}\global
      ffmpeg dshow        @device_pnp_\?\usb#vid_...{guid}\global
      «софт»-фильтры      @device_sw_{clsid}\{instance}
    Приводим к нижнему регистру и снимаем префикс `@device_*_`, чтобы сравнение
    работало между источниками (COM и ffmpeg).
    """
    p = (path or "").strip().lower()
    m = re.match(r"^@device_(?:pnp|sw|cm)_", p)
    if m:
        p = p[m.end():]
    return p


def parse_device_path(path: str) -> Dict[str, str]:
    """VID/PID из DevicePath ('' если это не USB-PnP устройство).

    Фильтры типа OBS Virtual Camera / ChromaCam пути вида PnP не имеют.
    """
    m = _VID_PID_RE.search(path or "")
    if not m:
        return {"vid": "", "pid": ""}
    return {"vid": m.group(1).lower(), "pid": m.group(2).lower()}


def parse_ffmpeg_devices(text: str) -> List[dict]:
    """Разобрать вывод `ffmpeg -f dshow -list_devices true -i dummy`.

    Берём только блок «DirectShow video devices» (секция аудио обрывает
    перечисление). Индексы — позиция в списке = порядок категории DSHOW =
    порядок индексов `cv2.VideoCapture(..., CAP_DSHOW)`.

    Формат (после префикса `[dshow @ 0x..] `):
        "ChromaCam"
            Alternative name "@device_pnp_\\?\\root#image#...\\global"
    """
    out: List[dict] = []
    in_video = False
    pending: Optional[str] = None      # имя, для которого ещё не было пути

    def flush(path: str = "") -> None:
        entry = {"index": len(out), "name": pending or "", "path": path,
                 "vid": "", "pid": ""}
        entry.update(parse_device_path(path))
        out.append(entry)

    for line in (text or "").splitlines():
        if "DirectShow video devices" in line:
            in_video = True
            continue
        if "DirectShow audio devices" in line:
            break
        if not in_video:
            continue
        m = _FF_ALT_RE.search(line)
        if m:
            path = m.group("path")
            if pending is not None:
                flush(path)
                pending = None
            elif out and not out[-1]["path"]:
                out[-1]["path"] = path
                out[-1].update(parse_device_path(path))
            continue
        m = _FF_NAME_RE.search(line)
        if m:
            if pending is not None:      # у предыдущей камеры пути не было
                flush()
            pending = m.group("name")
    if pending is not None:
        flush()
    for i, d in enumerate(out):
        d["index"] = i
    return out


def describe_identity(dev: Optional[dict]) -> str:
    """«c922 Pro Stream Webcam [046d:08e2]» — для логов и статус-бара."""
    if not dev:
        return ""
    name = (dev.get("name") or "").strip() or "?"
    vid, pid = dev.get("vid") or "", dev.get("pid") or ""
    return f"{name} [{vid}:{pid}]" if vid and pid else name


# ---------------------------------------------------------------------- #
# Источник 1: COM напрямую (comtypes)                                     #
# ---------------------------------------------------------------------- #

def _com_interfaces():
    """COM-описания ICreateDevEnum / IEnumMoniker / IMoniker (минимум нужное).

    Отдельно, чтобы ошибка «нет comtypes» не ломала импорт модуля.
    """
    from comtypes import (COMMETHOD, GUID, HRESULT, IPersist, IUnknown,
                          POINTER, c_int, c_ulong)
    from comtypes.persist import IPropertyBag
    from ctypes.wintypes import _ULARGE_INTEGER

    class IBindCtx(IUnknown):
        _case_insensitive_ = True
        _iid_ = GUID("{0000000E-0000-0000-C000-000000460000}")
        _idlflags_ = []

    class IStream(IUnknown):
        _case_insensitive_ = True
        _iid_ = GUID("{0000000C-0000-0000-C000-000000000046}")
        _idlflags_ = []

    class IPersistStream(IPersist):
        _case_insensitive_ = True
        _iid_ = GUID("{00000109-0000-0000-C000-000000460000}")
        _idlflags_ = []

    IPersistStream._methods_ = [
        COMMETHOD([], HRESULT, "IsDirty"),
        COMMETHOD([], HRESULT, "Load", (["in"], POINTER(IStream), "pstm")),
        COMMETHOD([], HRESULT, "Save", (["in"], POINTER(IStream), "pstm"),
                  (["in"], c_int, "fClearDirty")),
        # GetSizeMax ОБЯЗАТЕЛЕН: без него vtable-смещения всех методов IMoniker
        # съезжают на один слот, и BindToStorage вызывает чужой метод
        COMMETHOD([], HRESULT, "GetSizeMax",
                  (["out"], POINTER(_ULARGE_INTEGER), "pcbSize")),
    ]

    class IMoniker(IPersistStream):
        _case_insensitive_ = True
        _iid_ = GUID("{0000000F-0000-0000-C000-000000460000}")
        _idlflags_ = []

    # первые два метода IMoniker после IPersistStream — vtable-смещения важны
    IMoniker._methods_ = [
        COMMETHOD([], HRESULT, "BindToObject",
                  (["in"], POINTER(IBindCtx), "pbc"),
                  (["in"], POINTER(IMoniker), "pmkToLeft"),
                  (["in"], POINTER(GUID), "riidResult"),
                  (["out"], POINTER(POINTER(IUnknown)), "ppvResult")),
        COMMETHOD([], HRESULT, "BindToStorage",
                  (["in"], POINTER(IBindCtx), "pbc"),
                  (["in"], POINTER(IMoniker), "pmkToLeft"),
                  (["in"], POINTER(GUID), "riid"),
                  (["out"], POINTER(POINTER(IUnknown)), "ppvObj")),
    ]

    class IEnumMoniker(IUnknown):
        _case_insensitive_ = True
        _iid_ = GUID("{00000102-0000-0000-C000-000000460000}")
        _idlflags_ = []

    IEnumMoniker._methods_ = [
        COMMETHOD([], HRESULT, "Next",
                  (["in"], c_ulong, "celt"),
                  (["out"], POINTER(POINTER(IMoniker)), "rgelt"),
                  (["out"], POINTER(c_ulong), "pceltFetched")),
        COMMETHOD([], HRESULT, "Skip", (["in"], c_ulong, "celt")),
        COMMETHOD([], HRESULT, "Reset"),
    ]

    class ICreateDevEnum(IUnknown):
        _case_insensitive_ = True
        _iid_ = GUID("{29840822-5B84-11D0-BD3B-00A0C911CE86}")
        _idlflags_ = []

    ICreateDevEnum._methods_ = [
        COMMETHOD([], HRESULT, "CreateClassEnumerator",
                  (["in"], POINTER(GUID), "clsidDeviceClass"),
                  (["out"], POINTER(POINTER(IEnumMoniker)), "ppEnumMoniker"),
                  (["in"], c_int, "dwFlags")),
    ]

    return ICreateDevEnum, IEnumMoniker, IMoniker, IPropertyBag


def _property_read(moniker, bag, name: str) -> str:
    """Прочитать свойство moniker'а (FriendlyName / DevicePath); '' если нет."""
    try:
        obj = moniker.BindToStorage(0, 0, bag._iid_)
        prop = obj.QueryInterface(bag)
        return str(prop.Read(name, pErrorLog=None) or "")
    except Exception as e:  # noqa: BLE001 — у части фильтров свойств просто нет
        log.debug("свойство %s не прочитано: %s: %s", name, type(e).__name__, e)
        return ""


def _enumerate_com(timeout_s: float = 8.0) -> List[dict]:
    """Перечисление категории VideoInputDevice через COM (порядок = индексы OpenCV).

    COM требует CoInitialize в потоке, который вызывает; перечисление крутим в
    daemon-потоке с тайм-аутом, чтобы подвешенный фильтр не вешал GUI.
    """
    box: dict = {}

    def _collect() -> List[dict]:
        """Тело перечисления. Все COM-ссылки обязаны умереть ДО CoUninitialize.

        comtypes отпускает интерфейс в __del__ (IUnknown.__del__ → Release),
        поэтому ссылки гасим явно и здесь же: если они доживут до
        CoUninitialize (а вложенный `finally` отрабатывает раньше выхода из
        функции), Release() попадёт по уже разрушенному апартаменту — это
        access violation в потоке, т.е. тихий сегфолт процесса. Воспроизводилось
        при повторном enumerate_devices() в tools/camera_bench.py.
        """
        import comtypes
        from comtypes import GUID, client
        ICreateDevEnum, _IEnumMoniker, _IMoniker, IPropertyBag = _com_interfaces()

        dev_enum = enum_moniker = moniker = None
        try:
            dev_enum = client.CreateObject(
                GUID(CLSID_SYSTEM_DEVICE_ENUM),
                clsctx=comtypes.CLSCTX_INPROC_SERVER,
                interface=ICreateDevEnum)
            enum_moniker = dev_enum.CreateClassEnumerator(
                GUID(CLSID_VIDEO_INPUT_DEVICE_CATEGORY), 0)
            if enum_moniker is None:
                return []
            out: List[dict] = []
            while True:
                # фильтр без FriendlyName всё равно занимает позицию в
                # перечислении: пропускать его нельзя, иначе у всех
                # последующих камер индекс съедет относительно OpenCV
                try:
                    moniker, fetched = enum_moniker.Next(1)
                except ValueError:
                    break
                if not fetched:
                    break
                name = _property_read(moniker, IPropertyBag, "FriendlyName")
                path = _property_read(moniker, IPropertyBag, "DevicePath")
                entry = {"index": len(out),
                         "name": name or f"<фильтр {len(out)}>",
                         "path": path, "vid": "", "pid": ""}
                entry.update(parse_device_path(path))
                out.append(entry)
                moniker = None            # не копим моникеры в цикле
            return out
        finally:
            moniker = enum_moniker = dev_enum = None

    def _worker() -> None:
        try:
            import comtypes
            # MTA: поток фоновый, UI здесь нет. CoInitializeEx бросает OSError,
            # если апартамент уже инициализирован иначе (RPC_E_CHANGED_MODE) —
            # тогда и CoUninitialize нам вызывать нельзя.
            try:
                hr = comtypes.CoInitializeEx(None, comtypes.COINIT_MULTITHREADED)
            except OSError as e:  # noqa: PER1001
                log.debug("COM-апартамент не наш: %s", e)
                box["devices"] = []
                return
            try:
                box["devices"] = _collect()
            finally:
                if hr in (0, 1):              # S_OK / S_FALSE — наш вызов
                    comtypes.CoUninitialize()
        except Exception as e:  # noqa: BLE001 — нет comtypes / COM-сбой
            log.debug("COM-перечисление камер недоступно: %s", e)
            box["devices"] = []

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout_s)
    return list(box.get("devices") or [])


# ---------------------------------------------------------------------- #
# Источник 2: ffmpeg -f dshow (тот же порядок категории)                  #
# ---------------------------------------------------------------------- #

def _ffmpeg_binary() -> str:
    """Путь к ffmpeg ('' если не ищем/не найден)."""
    return shutil.which("ffmpeg") or ""


def _enumerate_ffmpeg(timeout_s: float = 12.0) -> List[dict]:
    exe = _ffmpeg_binary()
    if not exe:
        return []
    try:
        p = subprocess.run(
            [exe, "-hide_banner", "-loglevel", "info", "-f", "dshow",
             "-list_devices", "true", "-i", "dummy"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout_s)
        # ffmpeg для -list_devices завершается с ошибкой — это нормально
        return parse_ffmpeg_devices((p.stderr or "") + "\n" + (p.stdout or ""))
    except Exception as e:  # noqa: BLE001 — нет ffmpeg / тайм-аут
        log.debug("ffmpeg-перечисление камер недоступно: %s", e)
        return []


# ---------------------------------------------------------------------- #

def enumerate_devices(timeout_s: float = 8.0) -> List[dict]:
    """Список видео-устройств: [{index, name, path, vid, pid}, ...].

    `index` — позиция в перечислении DSHOW-категории, т.е. индекс для
    `cv2.VideoCapture(index, cv2.CAP_DSHOW)`. Пустой список — не Windows или
    перечисление недоступно (тогда GUI работает по индексам, как раньше).
    """
    if not IS_WINDOWS:
        return []
    devices = _enumerate_com(timeout_s=timeout_s)
    if not devices:
        devices = _enumerate_ffmpeg(timeout_s=max(timeout_s, 12.0))
    return devices


# --------------------------------------------------------------------------- #
# Что камера заявляет (режимы: формат × размер × fps)
# --------------------------------------------------------------------------- #

_FMT_ALIAS = {"yuyv422": "YUY2", "mjpeg": "MJPG", "nv12": "NV12",
              "nv21": "NV21", "yuv420p": "I420", "bgr0": "BGRA",
              "bgr24": "BGR24", "rgb24": "RGB24", "y800": "Y8",
              "h264": "H264", "av1": "AV1"}

_OPT_RE = re.compile(
    r"(?:pixel_format|vcodec)=(?P<fmt>\w+)\s+min s=(?P<mw>\d+)x(?P<mh>\d+)\s+"
    r"fps=(?P<minfps>[\d.]+)\s+max s=(?P<w>\d+)x(?P<h>\d+)\s+fps=(?P<fps>[\d.]+)")


def parse_ffmpeg_options(text: str) -> List[dict]:
    """Разбор вывода `ffmpeg -f dshow -list_options true -i video="Имя"`.

    Это дословно то, что камера сообщает через IAMStreamConfig::GetStreamCaps,
    т.е. предельные возможности устройства — из них OpenCV не может выбрать
    ничего, чего в списке нет. Строки выглядят так:

        pixel_format=yuyv422  min s=1920x1080 fps=5 max s=1920x1080 fps=5
        vcodec=mjpeg          min s=1920x1080 fps=5 max s=1920x1080 fps=30

    → [{"format": "MJPG", "width": 1920, "height": 1080, "max_fps": 30.0}, ...],
    уникальные и отсортированные по (пиксели, формат).
    """
    seen: Dict[tuple, dict] = {}
    for m in _OPT_RE.finditer(text or ""):
        fmt = _FMT_ALIAS.get(m.group("fmt").lower(), m.group("fmt").upper())
        w, h = int(m.group("w")), int(m.group("h"))
        fps = float(m.group("fps"))
        key = (fmt, w, h)
        if key not in seen or fps > seen[key]["max_fps"]:
            seen[key] = {"format": fmt, "width": w, "height": h,
                         "max_fps": round(fps, 2)}
    return sorted(seen.values(), key=lambda d: (d["width"] * d["height"],
                                                d["format"]))


def list_modes(name: str, timeout_s: float = 8.0) -> List[dict]:
    """Режимы камеры по имени через ffmpeg (пусто, если ffmpeg нет/сбой)."""
    exe = _ffmpeg_binary()
    if not exe or not name:
        return []
    try:
        out = subprocess.run(
            [exe, "-hide_banner", "-f", "dshow", "-list_options", "true",
             "-i", f"video={name}"],
            capture_output=True, text=True, errors="replace",
            timeout=timeout_s)
        return parse_ffmpeg_options((out.stdout or "") + (out.stderr or ""))
    except Exception:  # noqa: BLE001 — справка, не критично
        return []


def find_by_path(devices: List[dict], path: str) -> Optional[dict]:
    """Устройство с таким DevicePath (сравнение нормализованное)."""
    want = normalize_path(path)
    if not want:
        return None
    for d in devices:
        if normalize_path(d.get("path", "")) == want:
            return d
    return None


def find_by_name(devices: List[dict], name: str) -> Optional[dict]:
    want = (name or "").strip().lower()
    if not want:
        return None
    for d in devices:
        if (d.get("name") or "").strip().lower() == want:
            return d
    return None


if __name__ == "__main__":  # быстрая проверка: python -m app.infra.dshow_names
    for d in enumerate_devices():
        print(f"{d['index']:>2} = {describe_identity(d):45} {d['path']}")
