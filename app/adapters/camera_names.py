"""«Человеческие» имена камер для панели выбора (только Windows).

Почему имена: индексы камер в Windows нестабильны (порядок USB-перечисления,
«фантомные» интерфейсы, виртуальные камеры вроде OBS/ChromaCam). Имя
устройства («c922 Pro Stream Webcam») — стабильный признак: конфиг хранит его
в ``AppConfig.camera_name``, и даже если Windows поменяла индексы, при старте
``resolve_camera_index`` снова найдёт ту же камеру по имени.

Как (только Windows):
1. **DirectShow** (`dshow_names.enumerate_devices`) перечисляет ТУ ЖЕ категорию
   `CLSID_VideoInputDeviceCategory`, которой пользуется бэкенд CAP_DSHOW
   (cap_dshow.cpp: videoInput::listDevices → getDevice(deviceId)). Порядок
   moniker'ов тот же → индекс из перечисления совпадает с индексом
   `cv2.VideoCapture(i, CAP_DSHOW)` **позиционно**, без угадывания.
   Заодно получаем `DevicePath` (стабильный PnP-путь с VID/PID) — его и надо
   хранить в settings.json вместо имени.
2. `probe_cameras` открывает индексы по порядку (с тайм-бюджетом на
   daemon-потоке — «фантомные» камеры, чьи open()/read() блокируются на
   десятки секунд, не вешают GUI); рабочие (реально дали кадр) — ok=True.
3. Запасной вариант — WinRT (пакет winrt-windows.devices.Enumeration) +
   `match_names`: сопоставление СПИСКОМ ПО ПОРЯДКУ, только если количества
   совпали. Это эвристика (у WinRT свой порядок перечисления), поэтому она
   вторая, а не первая: DirectShow-перечисление даёт то же множество
   устройств, что видит OpenCV.
4. Каждая проба смотрит не только «открылась/не открылась», но и КАЧЕСТВО
   картинки: измеренный fps, «чёрный кадр» (виртуальная камера без потока),
   «кадр стоит» (зависший/фантомный фильтр). Индекс может «работать» и при
   этом быть бесполезным — по этим признакам ``pick_live_camera`` находит
   живую камеру, когда сохранённый индекс оказался пустышкой.
5. Если ни один источник имён не помог, есть ``identify_by_motion``:
   камеру определяют физически (движение перед объективом), без имён и
   без порядка перечисления.

Любой сбой (не-Windows, нет пакета winrt/comtypes/ffmpeg) -> пустые имена:
приложение работает как раньше, просто без имён.
Порт подсистемы из парного проекта CameraFitnesRTMPose, адаптировано под
этот проект: DSHOW-first, схема результата пробы с backend/preview.
"""
from __future__ import annotations

import asyncio
import logging
import platform
import sys
import threading
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

from . import dshow_names

log = logging.getLogger("camera_names")

IS_WINDOWS = sys.platform == "win32"

# Пороги признаков «рабочая, но бесполезная» камера (см. _frame_stats).
DARK_MEAN_MAX = 5.0     # средняя яркость < 5.0 из 255 — почти чёрный кадр
STALE_DIFF_MAX = 0.5    # кадры не отличаются — поток стоит (завис/фантом)
# Порог «перед камерой двигались» для identify_by_motion (средняя разность
# кадров 0..255): шум сжатия на статичной сцене — доли единицы.
MOTION_MIN = 3.0

# Внутрипотоковый бюджет съёмки = budget_s * READ_FRACTION: поток обязан
# закончить read() ЗАРАНЕЕ внешнего join, иначе он остаётся застрявшим
# внутри нативного DSHOW-вызова.
READ_FRACTION = 0.6
# Сколько ещё позволяем потоку недочитать, прежде чем признать его зависшим.
READ_FAIL_STOP = 4   # неудачных read() подряд после первого кадра — стоп
THREAD_GRACE_S = 5.0

_live_threads: List[threading.Thread] = []


def _register_thread(t: threading.Thread) -> None:
    """Запомнить поток пробы, который не уложился в бюджет."""
    global _live_threads
    _live_threads = [x for x in _live_threads if x.is_alive()]
    _live_threads.append(t)


def wait_pending_probes(grace_s: float = THREAD_GRACE_S) -> int:
    """Дать «недочитавшим» потокам пробы завершиться; вернуть число живых.

    КРИТИЧНО при выходе из процесса: daemon-поток, заблокированный внутри
    cv2.VideoCapture.read()/release() (DirectShow), не даёт интерпретатору
    завершиться — GIL не освобождается, и приложение/тест «висит» вечно
    (воспроизведено: проба отработала за 4 с, а процесс не вышел).
    Поэтому потоки, не уложившиеся в бюджет, регистрируются, и перед выходом
    им дают grace_s дочитать и отпустить устройство.
    """
    for t in list(_live_threads):
        t.join(grace_s)
    _live_threads[:] = [x for x in _live_threads if x.is_alive()]
    if _live_threads:
        log.warning("%d поток(ов) пробы всё ещё внутри OpenCV — выход может "
                    "зависнуть", len(_live_threads))
    return len(_live_threads)


def _dshow_devices(timeout_s: float = 6.0) -> List[dict]:
    """DirectShow-перечисление: [{index, name, path, vid, pid}] (см. dshow_names)."""
    return dshow_names.enumerate_devices(timeout_s=timeout_s)


def _winrt_device_names(timeout_s: float = 6.0) -> List[str]:
    """Имена видео-устройств в порядке системы (WinRT). [] если недоступны."""
    if not IS_WINDOWS:
        return []
    box: dict = {}

    def _worker() -> None:
        try:
            from winrt.windows.devices.enumeration import (
                DeviceClass, DeviceInformation)

            async def _run():
                devs = await DeviceInformation.find_all_async_device_class(
                    DeviceClass.VIDEO_CAPTURE)
                return [d.name for d in devs if d.is_enabled]

            box["names"] = asyncio.run(_run())
        except Exception as e:  # noqa: BLE001 — нет winrt / сбой перечисления
            log.debug("winrt-имена недоступны: %s", e)
            box["names"] = []

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout_s)
    return list(box.get("names") or [])


def match_names(probe_results: List[dict]) -> Dict[int, str]:
    """Запасной вариант: {индекс OpenCV: имя} по WinRT-перечислению.

    Эвристика (порядок WinRT ≠ порядок DSHOW), поэтому используется только
    когда DirectShow-перечисление недоступно: оно даёт ровно тот же список
    устройств и в том же порядке, что видит CAP_DSHOW (см. dshow_names).

    Возвращает {индекс OpenCV: имя} для камер, реально дающих кадр
    (ok=True), в порядке индекса <-> имена в порядке WinRT-перечисления.
    «Фантомные» устройства кадров не дают — в сопоставление не попадают.

    ``probe_results`` — list[dict] от ``probe_cameras`` (поля: index, ok).
    Если количества не совпали (занятая камера, PnP-сбой) — возвращает {}
    (безопасно: лучше «Камера N», чем НЕ ТО ИМЯ).
    """
    names = _winrt_device_names()
    if not names:
        return {}
    # ВАЖНО: сортировка по индексу — порядок списка probe-результатов может
    # отличаться от порядка индексов, а WinRT-имена идут по порядку устройств.
    ok_indices = sorted(r["index"] for r in probe_results if r.get("ok"))
    if len(ok_indices) != len(names):
        # состояния не совпали (занятая камера, PnP-сбой) — без имён
        log.debug("имена: рабочих камер %d, в WinRT %d — не сопоставляю",
                  len(ok_indices), len(names))
        return {}
    return dict(zip(ok_indices, names))


def attach_identity(probe_results: List[dict],
                    devices: Optional[List[dict]] = None) -> List[dict]:
    """Дополнить результаты пробы полями name / path / vid / pid (по индексу).

    Основной источник — DirectShow-перечисление: индекс i = i-тый moniker
    категории VideoInputDevice = то же, что открывает
    ``cv2.VideoCapture(i, CAP_DSHOW)``. Совпадение позиционное, а не «по
    количеству», поэтому лишние виртуальные фильтры и занятые камеры не
    сбивают имена (раньше при несовпадении количеств имена терялись).

    Если DirectShow недоступен — откат на WinRT (``match_names``).
    Модифицирует и возвращает ``probe_results``.
    """
    for r in probe_results:
        r.setdefault("name", "")
        r.setdefault("path", "")
        r.setdefault("vid", "")
        r.setdefault("pid", "")
    devs = _dshow_devices() if devices is None else devices
    if devs:
        by_index = {int(d["index"]): d for d in devs}
        for r in probe_results:
            d = by_index.get(int(r["index"]))
            if d:
                r["name"] = d.get("name") or ""
                r["path"] = d.get("path") or ""
                r["vid"] = d.get("vid") or ""
                r["pid"] = d.get("pid") or ""
    if not any(r["name"] for r in probe_results):
        for i, n in match_names(probe_results).items():
            for r in probe_results:
                if r["index"] == i:
                    r["name"] = n
    return probe_results


def resolve_camera_index(cfg, probe_results: List[dict]) -> Optional[int]:
    """Индекс камеры, настроенной в ``cfg``; None — если не нашли.

    Порядок (от самого надёжного к худшему):
      1. ``cfg.camera_path`` — PnP-путь устройства (DevicePath): не зависит
         ни от имени, ни от порядка перечисления;
      2. ``cfg.camera_name`` среди имён, которые дало DirectShow-перечисление
         (они уже в ``probe_results``);
      3. WinRT-сопоставление по порядку (``match_names``) — эвристика.
    """
    path = (getattr(cfg, "camera_path", "") or "").strip()
    if path:
        want = dshow_names.normalize_path(path)
        for r in probe_results:
            if want and dshow_names.normalize_path(r.get("path", "")) == want:
                return int(r["index"])
    name = (getattr(cfg, "camera_name", "") or "").strip()
    if not name:
        return None
    low = name.lower()
    hit = next((int(r["index"]) for r in probe_results
                if (r.get("name") or "").strip().lower() == low), None)
    if hit is not None:
        return hit
    return next((i for i, n in match_names(probe_results).items()
                 if n == name), None)


def fourcc_name(cap) -> str:
    """Четырёхбуквенный код формата, который камера РЕАЛЬНО выбрала.

    Проверять надо именно get(), а не верить set(): DirectShow принимает MJPG
    молча или молча отказывает (opencv/opencv#9084: «get(CAP_PROP_FOURCC)
    остаётся YUY2, что бы я ни ставил»). У виртуальных камер код мусорный
    (opencv/opencv#19746).
    """
    try:
        v = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    except Exception:  # noqa: BLE001
        return "?"
    if not v:
        return "?"
    name = "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))
    clean = "".join(c for c in name if 32 <= ord(c) < 127)
    # ровно 4 печатных символа — иначе это не fourcc, а мусор фильтра
    # (ChromaCam рапортовал «}6»: два символа из четырёх байт)
    return clean if len(clean) == 4 else "?"


def mode_params(width: int, height: int, fourcc: Optional[int] = None) -> List[int]:
    """Список параметров режима для `cv2.VideoCapture(index, api, params)`.

    Бэкенд DSHOW читает их **до** открытия (cap_dshow.cpp: конструктор
    VideoCapture_DShow вызывает `setupDeviceFourcc(index, W, H, FOURCC)`),
    то есть режим согласуется одним запросом, а не серией `set()` после
    открытия — в этом разница (см. setup_capture/negotiate_fps).
    """
    p = [cv2.CAP_PROP_FRAME_WIDTH, int(width),
         cv2.CAP_PROP_FRAME_HEIGHT, int(height)]
    if fourcc:
        p += [cv2.CAP_PROP_FOURCC, int(fourcc)]
    return p


def apply_buffersize(cap, api: int, buffer_size: int = 1) -> bool:
    """Попросить минимальную очередь кадров. False — если бэкенд это не понимает.

    `CAP_PROP_BUFFERSIZE` реализован в MSMF (cap_msmf.cpp), но в DSHOW его нет
    вовсе (в cap_dshow.cpp это имя не встречается) — `set()` возвращает False и
    ничего не происходит. Молча обещать «самый свежий кадр» в этом случае
    нельзя, поэтому результат возвращаем наружу (WebcamSource buffer_ok).
    """
    if api == cv2.CAP_DSHOW:
        return False
    try:
        return bool(cap.set(cv2.CAP_PROP_BUFFERSIZE, int(buffer_size)))
    except Exception:  # noqa: BLE001
        return False


def negotiate_fps(cap, fps: float) -> str:
    """Попросить FPS, но только КОГДА режим (MJPG) уже получен; вернуть fourcc.

    В DSHOW `set(CAP_PROP_FPS)` делает stopDevice() + setupDevice(...) без
    fourcc, то есть заново пересматривает режим — апстрим прямо советует
    убрать эту строку на Windows (opencv/opencv#9084: «systematicaly breaks
    the webcam mode selection on windows»). Поэтому порядок такой:
    сначала получили MJPG, потом (опционально) FPS, и проверяем, не сломался ли
    fourcc.
    """
    before = fourcc_name(cap)
    ok = cap.set(cv2.CAP_PROP_FPS, float(fps))
    after = fourcc_name(cap)
    if after.upper() != before.upper():
        log.warning("CAP_PROP_FPS=%s сменил режим %s -> %s", fps, before, after)
    elif not ok:
        log.info("камера не приняла CAP_PROP_FPS=%s (fourcc %s не тронут)",
                 fps, after)
    return after


# ── «шина камеры»: все open/read/release — строго по одному потоку ──────────
# Замерено (logs/repro_fault.log): пока одна нить читает камеру, другая открывает
# следующий индекс — access violation внутри OpenCV/DirectShow, процесс умирает
# без трейсбека («нажал „Старт“ — и приложение закрылось»). DirectShow строит
# граф захвата глобально для процесса, поэтому две «камерные» нити одновременно
# работать не могут. Дешевле подождать пару секунд, чем уронить сессию.
CAMERA_LOCK = threading.RLock()


def open_capture(index: int, api: int, width: int, height: int,
                 fps: Optional[float] = None, buffer_size: int = 1,
                 prefer_mjpeg: bool = True, correct_if_not_mjpeg: bool = True):
    """Открыть камеру, эксклюзивно «на шине камеры» (см. CAMERA_LOCK)."""
    with CAMERA_LOCK:
        return _open_capture(index, api, width, height, fps, buffer_size,
                             prefer_mjpeg, correct_if_not_mjpeg)


def _open_capture(index: int, api: int, width: int, height: int,
                 fps: Optional[float] = None, buffer_size: int = 1,
                 prefer_mjpeg: bool = True, correct_if_not_mjpeg: bool = True):
    """Открыть камеру (индекс+бэкенд), согласовав режим; вернуть (cap, fourcc).

    Порядок действий (разобрано по исходникам OpenCV 4.x, см. RESEARCH_camera.md):
      1. W/H/FOURCC одним списком параметров в open() — DSHOW применяет их до
         открытия, одним пересмотром режима; после этого НЕ нужны «эксперименты
         с порядком set()».
      2. Если FOURCC всё же не MJPG (камера не поддержала / бэкенд не принял)
         — один коррегирующий проход setup_capture() (его отключают через
         ``correct_if_not_mjpeg=False`` там, где fourcc нужен лишь для отчёта:
         пробе камер лишняя перенастройка стоит ~2 с). Если же бэкенд отверг
         сами параметры и камера не открылась вовсе — открываемся без них.
      3. FPS — только после подтверждения MJPG (см. negotiate_fps).
    """
    mjpg = cv2.VideoWriter_fourcc(*"MJPG") if prefer_mjpeg else None
    params = mode_params(width, height, mjpg)
    try:
        cap = cv2.VideoCapture(index, api, params)
        at_open = True
    except TypeError:      # VideoCapture без поддержки params (эмульсия в тестах)
        cap = cv2.VideoCapture(index, api)
        at_open = False
    if not cap.isOpened() and params:
        # Бэкенд может отвергнуть САМИ параметры open(): на MSMF запрос FOURCC
        # при открытии даёт «can't set property 6» и камера не открывается вовсе
        # (замерено tools/camera_bench.py). Пробуем открыться без них.
        try:
            cap.release()
        except Exception:  # noqa: BLE001
            pass
        cap = cv2.VideoCapture(index, api)
        at_open = False
    if not cap.isOpened():
        return cap, "?"
    fourcc = fourcc_name(cap)
    if not at_open or (mjpg and fourcc.upper() != "MJPG" and correct_if_not_mjpeg):
        fourcc = setup_capture(cap, width, height) or fourcc
    if fps and fourcc.upper() == "MJPG" and not at_open:
        # set(CAP_PROP_FPS) в DSHOW делает stopDevice()+setupDevice() БЕЗ fourcc.
        # Замерено на живой c922 (1920x1080): MJPG -> YUY2 и 30 fps -> 5 fps,
        # то есть «камера ничего не показывает» при полностью рабочем индексе.
        # Поэтому FPS просим только там, где режим не согласовался при открытии,
        # и обязательно проверяем/откатываем результат.
        got = negotiate_fps(cap, float(fps))
        if got.upper() != "MJPG":
            log.warning("режим испорчен запросом FPS (%s) — восстанавливаю MJPG",
                        got or "?")
            fourcc = setup_capture(cap, width, height, order="wh_plain") or fourcc
        else:
            fourcc = got
    apply_buffersize(cap, api, buffer_size)
    return cap, fourcc


def setup_capture(cap, width: int, height: int, fps: Optional[float] = None,
                  buffer_size: Optional[int] = None, order: str = "auto") -> str:
    """Коррегирующий проход: договориться с камерой про MJPEG; вернуть fourcc.

    Основной путь — open_capture() (режим параметрами open()); этот проход нужен,
    когда бэкенд отверг параметры при открытии (у MSMF это «can't set property
    6»). Порядок `set()` здесь решает, и вот что дали замеры на живой
    Logitech c922 (2026-11-25, tools/camera_bench.py --open-mode, 1920x1080):

        open(i, api, [W, H, MJPG])              MJPG  30.1 fps  1-й кадр 2.36 с
        W → H → FOURCC (без дотягивания)        MJPG  30.1 fps  1-й кадр 2.31 с
        W → H → FOURCC → снова W → H            YUY2   5.0 fps  1-й кадр 3.50 с
        FOURCC → W → H → снова W → H (#9084)    YUY2   5.0 fps  1-й кадр 3.52 с

    т.е. повторный set(WIDTH/HEIGHT) ПОСЛЕ set(FOURCC) пересогласовывает поток и
    сбрасывает MJPEG на несжатый YUY2 — камера «вдруг» даёт 5 кадров/с. Поэтому
    схема по умолчанию — W → H → FOURCC и больше ничего; если MJPEG не получен,
    пробуем рецепт #9084 (он помогает другим камерам: `set(FOURCC)` перезаписывает
    ожидающие W/H текущим размером, cap_dshow.cpp setProperty), а если и он
    провалился — возвращаемся к первой схеме, чтобы не оставить камеру в YUY2.
    Верим get(), а не возвращаемому set() True.

    `order`: "auto" (по умолчанию), "wh_plain", "wh_first", "fourcc_first" —
    ровно одна схема, для замеров.
    """
    mjpg = cv2.VideoWriter_fourcc(*"MJPG")

    def _apply(fourcc_first: bool, reseat: bool = True) -> str:
        # reseat=False: НЕ трогать W/H после FOURCC. На живой c922 повторный
        # set(WIDTH/HEIGHT) после set(FOURCC) сбрасывает поток на YUY2
        # (режим пересогласовывается), и 30 fps превращаются в 5.
        if fourcc_first:
            cap.set(cv2.CAP_PROP_FOURCC, mjpg)
            if fps:
                cap.set(cv2.CAP_PROP_FPS, float(fps))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        else:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fps:
                cap.set(cv2.CAP_PROP_FPS, float(fps))
            cap.set(cv2.CAP_PROP_FOURCC, mjpg)
        if reseat:
            # разрешение могло «уехать» после смены кодека — уточняем
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        return fourcc_name(cap)

    if order == "wh_plain":       # W → H → FOURCC и больше ничего
        fourcc = _apply(fourcc_first=False, reseat=False)
    elif order == "wh_first":
        fourcc = _apply(fourcc_first=False)
    elif order == "fourcc_first":
        fourcc = _apply(fourcc_first=True)
    else:                                   # auto: верим get(), не set()
        fourcc = _apply(fourcc_first=False, reseat=False)
        if fourcc.upper() != "MJPG":
            fourcc = _apply(fourcc_first=True) or fourcc
        if fourcc.upper() != "MJPG":
            # обе схемы мимо — не оставляем камеру в режиме, который они
            # испортили дотягиванием размера
            fourcc = _apply(fourcc_first=False, reseat=False) or fourcc
    if buffer_size is not None:      # только если просят явно (не DSHOW)
        apply_buffersize(cap, cv2.CAP_ANY, buffer_size)
    return fourcc


def _frame_stats(frames: List, span_s: float) -> dict:
    """Чистая функция: что кадры говорят о камере (без железа — тестируется).

    ``span_s`` — время МЕЖДУ первым и последним кадром (задержку первого кадра
    DSHOW в span не кладут: автоэкспозиция «съедает» 0.3–0.7 с и fps вышел бы
    враньём). Для одного кадра это окно всего пробы.

    Возвращает {"fps", "dark", "stale", "mean"}:
      fps   — измеренная частота (n>=2: (n-1)/span; один кадр — 1/span);
      dark  — все кадры почти чёрные: камера «открылась», но потока нет
              (типично для неиспользуемой виртуальной камеры вроде ChromaCam);
      stale — кадры не отличаются друг от друга (поток завис/это фантом);
      mean  — средняя яркость последнего кадра (0..255).
    """
    if not frames:
        return {"fps": 0.0, "dark": True, "stale": True, "mean": 0.0}
    span = max(float(span_s), 1e-3)
    fps = (len(frames) - 1) / span if len(frames) >= 2 else 1.0 / span
    means = [float(np.asarray(f, dtype=np.float32).mean()) for f in frames]
    dark = all(m < DARK_MEAN_MAX for m in means)
    # Один кадр — про «поток стоит» ничего не известно: не вешаем ярлык на
    # медленную, но живую камеру (иначе describe() соврёт про неё).
    stale = True
    if len(frames) < 2:
        stale = False
    prev = frames[0]
    for f in frames[1:]:
        if float(np.abs(f.astype(np.float32) - prev.astype(np.float32)).mean()) \
                > STALE_DIFF_MAX:
            stale = False
            break
        prev = f
    return {"fps": round(fps, 2), "dark": dark, "stale": stale,
            "mean": round(means[-1], 1)}


_API_NAMES = {cv2.CAP_DSHOW: "DSHOW", cv2.CAP_MSMF: "MSMF", cv2.CAP_ANY: "ANY"}


def probe_backends() -> List[int]:
    """Порядок бэкендов: DSHOW, затем MSMF.

    Замерено на этой машине (c922 Pro Stream Webcam, OpenCV 5.0.0): MSMF
    «открывается» (isOpened=True), но каждый неудачный read() блокируется ровно
    на ~10 с и не отдаёт ни одного кадра — даже с
    OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0. DSHOW при этом сразу даёт
    MJPG 1920x1080@30. Поэтому MSMF — второй попыткой, а не первой.
    """
    if platform.system() != "Windows":
        return [cv2.CAP_ANY]
    return [cv2.CAP_DSHOW, cv2.CAP_MSMF]


def _probe_index(index: int, budget_s: float,
                 width: int = 1280, height: int = 720) -> dict:
    """Открыть камеру и снять несколько кадров максимум за budget.

    Всё в daemon-потоке с тайм-аутом: на «фантомных» фильтрах и конструктор
    VideoCapture, и read() могут блокироваться на десятки секунд, а вызывающий
    код (GUI) ждать не должен. Бюджет делится между бэкендами: первый отдавший
    кадр побеждает, и его имя попадает в результат (подсказка для конвейера).

    Шина CAMERA_LOCK держится весь цикл (open -> read -> release): две нити,
    открывающие камеры одновременно, роняют процесс access violation'ом внутри
    OpenCV/DirectShow (проверено дампом потоков в logs/fault.log).
    """
    box: dict = {"opened": False, "framed": False, "fps": 0.0, "dark": True,
                 "stale": True, "mean": 0.0, "width": 0.0, "height": 0.0,
                 "fourcc": "?", "backend": ""}

    def _opener() -> None:
        CAMERA_LOCK.acquire()
        try:
            backends = probe_backends()
            per_s = max(1.0, budget_s * READ_FRACTION / len(backends))
            for api in backends:
                cap, fourcc = open_capture(index, api, width, height,
                                           correct_if_not_mjpeg=False)
                if not cap.isOpened():
                    cap.release()
                    continue
                box["opened"] = True
                frames: List = []
                stamps: List[float] = []
                t0 = time.monotonic()
                deadline = t0 + per_s
                fails = 0
                # Первые секунды камера может отвечать «ok=False»: MSMF поднимает
                # pipeline, USB-камера крутит автоэкспозицию. Рано сдаваться
                # нельзя — иначе живая камера попадёт в список «кадр не получен».
                while time.monotonic() < deadline and len(frames) < 8:
                    ok, f = cap.read()
                    if ok and f is not None:
                        frames.append(f)
                        stamps.append(time.monotonic() - t0)
                        fails = 0
                        continue
                    fails += 1
                    if frames and fails >= READ_FAIL_STOP:
                        break        # кадр был, потом тишина — ждать нечего
                    time.sleep(0.02)
                if frames:
                    box["width"] = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                    box["height"] = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                    box["fourcc"] = fourcc or fourcc_name(cap)
                    box["backend"] = _API_NAMES.get(api, "")
                    if len(stamps) >= 2:
                        # fps — по интервалам МЕЖДУ кадрами: первый кадр реальная
                        # USB-камера отдаёт долго (автоэкспозиция)
                        span = stamps[-1] - stamps[0]
                    else:
                        span = stamps[-1] if stamps else (time.monotonic() - t0)
                    box.update(_frame_stats(frames, span))
                    box["framed"] = True
                    cap.release()
                    return
                cap.release()      # открылась, но кадров нет — пробуем след. бэкенд
        except Exception:  # noqa: BLE001 — сбой пробы не критичен
            pass
        finally:
            CAMERA_LOCK.release()

    t = threading.Thread(target=_opener, daemon=True)
    t.start()
    t.join(budget_s)
    if t.is_alive():
        # поток ещё внутри open()/read(): результат берём тот, что успели
        # записать, а поток помним — его надо дождаться перед выходом из
        # процесса, иначе завершение повиснет (см. wait_pending_probes)
        _register_thread(t)
    return box


def probe_cameras(max_index: int = 8, budget_s: float = 4.0,
                 should_stop: Optional[callable] = None,
                 devices: Optional[List[dict]] = None,
                 width: int = 1280, height: int = 720) -> List[dict]:
    """Перечислить камеры (DSHOW): проба индексов 0..N-1.

    N по умолчанию берётся из DirectShow-перечисления (+1 запас на случай, если
    устройство отключили между перечислением и пробой): слепой обзор 0..7
    тратит время и шумит в консоль («can't be used to capture by index»,
    «raised unknown C++ exception!» в cap.cpp) на индексах, которых нет.
    Если перечень недоступен — как раньше, 0..max_index-1.

    Камера рабочая (ok=True), только если реально пришёл кадр; устройства,
    которые «открылись», но за бюджет не отдали ни кадра, помечаются
    seen=True (их тоже показываем, чтобы можно было выбрать вручную).

    ``should_stop()`` — опциональный флаг прерывания (проверяется между
    индексами): часть результатов — тоже корректный результат.

    ``budget_s`` = 4 с на индекс: столько нужно, чтобы реально открыть USB-камеру
    (DSHOW open ~0.5–3 с) и снять пару кадров для замера fps; пустые индексы
    отсеиваются мгновенно, поэтому полный обзор 0..7 стоит ~10–15 с, а не 8×4.

    Возвращает list[dict]: index, ok, seen, name, path, vid, pid (идентичность
    устройства — см. ``attach_identity``; name "" — если имена недоступны),
    fps, dark, stale, mean, width, height (качество картинки — см.
    ``_frame_stats``). Занимает несколько секунд — вызывать из фонового потока
    (см. gui/camera_probe.py).
    """
    if devices is None:
        devices = _dshow_devices()
    count = min(max_index, len(devices) + 1) if devices else max_index
    results = []
    for i in range(count):
        if should_stop is not None and should_stop():
            break
        st = _probe_index(i, budget_s, width, height)
        results.append({"index": i, "ok": st["framed"],
                        "seen": st["opened"] or st["framed"], "name": "",
                        "path": "", "vid": "", "pid": "",
                        "fps": st["fps"], "dark": st["dark"],
                        "stale": st["stale"], "mean": st["mean"],
                        "width": int(st["width"]), "height": int(st["height"]),
                        "fourcc": st["fourcc"], "backend": st["backend"],
                        "preview": None})
        log.info("камера %d: ok=%s backend=%s fps=%s fourcc=%s dark=%s stale=%s "
                 "mean=%s %sx%s", i, st["framed"], st["backend"] or "?",
                 st["fps"], st["fourcc"], st["dark"], st["stale"], st["mean"],
                 int(st["width"]), int(st["height"]))
    attach_identity(results)
    # освобождаем камеры/потоки ДО того, как вызывающий код уйдёт дальше:
    # зависший в DSHOW поток блокирует завершение процесса
    wait_pending_probes()
    return results


def describe(result: dict) -> str:
    """Подпись камеры для списков GUI: «c922 Pro Stream Webcam · 28 fps · 1920x1080».

    Пустой результат (или без fps) — только имя/«кадр не получен»: список не
    должен выглядеть как «всё хорошо», когда индекс открылся, но кадров нет.
    """
    parts: List[str] = []
    name = (result.get("name") or "").strip()
    if name:
        parts.append(name)
    if not result.get("ok"):
        parts.append("кадр не получен")
        return " · ".join(parts) if parts else ""
    parts.append(f"{float(result.get('fps') or 0.0):.0f} fps")
    w, h = int(result.get("width") or 0), int(result.get("height") or 0)
    if w and h:
        parts.append(f"{w}x{h}")
    fourcc = (result.get("fourcc") or "").strip()
    if fourcc and fourcc != "?":
        parts.append(fourcc)
    if result.get("dark"):
        parts.append("кадр чёрный — камеры нет")
    elif result.get("stale"):
        parts.append("кадр неподвижный")
    return " · ".join(parts)


def camera_problem(result: Optional[dict]) -> Optional[str]:
    """Почему настроенная камера НЕГОДНА (None — годна). Текст для статус-бара.

    Только два признака считаются фатальными: ни одного кадра и полностью
    чёрные кадры. «Кадр неподвижный» — подсказка, а не приговор: статичная
    сцена (или единственная камера с застывшим фоновым изображением) тоже
    бывает рабочей.
    """
    if result is None or not result.get("ok"):
        return "не отдала ни одного кадра"
    if result.get("dark"):
        return "кадры чёрные — потока нет"
    return None


def pick_live_camera(results: List[dict], current_index: Optional[int] = None,
                     allow_stale: bool = False) -> Optional[int]:
    """Индекс самой «живой» камеры (None — если кадровой жизни нет вообще).

    Предпочтения по порядку: не чёрный кадр → кадры ДВИЖУТСЯ → больше
    измеренный fps → при равенстве не трогаем текущий выбор (иначе индекс
    будет прыгать между одинаковыми камерами при каждом сканировании).

    Порядок признаков важен: «кадр стоит» важнее fps. Виртуальная камера
    (ChromaCam без входящего стрима) рапортует 60 «кадров в секунду» одной и
    той же картинки — это не поток, а фантом, и живая камера за 4 fps лучше.

    ``allow_stale=False`` (по умолчанию) — неподвижные и чёрные камеры вообще
    не кандидаты: лучше остаться на текущем выборе с предупреждением, чем
    ВТИХУЮ переключиться на виртуальную камеру и считать приседания по
    застывшей картинке. Для «а что вообще есть?» спрашивай allow_stale=True.

    Нужен потому, что «индекс работает» ≠ «камера даёт картинку»: сохранённый
    индекс вполне может оказаться виртуальной камерой с чёрными кадрами или
    фантомным фильтром от отключённой веб-камеры.
    """
    cands = [r for r in results if r.get("ok")]
    if not allow_stale:
        cands = [r for r in cands if not r.get("stale") and not r.get("dark")]
    if not cands:
        return None

    def score(r: dict) -> tuple:
        return (0 if r.get("dark") else 1,
                0 if r.get("stale") else 1,
                float(r.get("fps") or 0.0),
                1 if current_index is not None and r["index"] == current_index else 0,
                -int(r["index"]))

    return int(max(cands, key=score)["index"])

# ---------------------------------------------------------------------- #
# Физическая идентификация: «покажи, какая из камер твоя»                #
# ---------------------------------------------------------------------- #

def motion_score(frames: List) -> float:
    """Насколько менялась КАРТИНКА между кадрами (0..255), максимум по парам.

    Чистая функция, и это единственный признак, который не зависит ни от имён
    устройств, ни от порядка их перечисления: если перед камерой махнули
    рукой, картинка изменилась. Шум MJPEG-сжатия на статичной сцене — доли
    единицы; рука/ладонь перед объективом — десятки.
    """
    if len(frames) < 2:
        return 0.0
    best = 0.0
    prev = np.asarray(frames[0], dtype=np.float32)
    for f in frames[1:]:
        cur = np.asarray(f, dtype=np.float32)
        d = float(np.abs(cur - prev).mean())
        if d > best:
            best = d
        prev = cur
    return round(best, 2)


def probe_motion(index: int, budget_s: float = 2.5, width: int = 640,
                 height: int = 480, max_frames: int = 10) -> dict:
    """Короткая «двигательная» проба индекса: открыли, поснимали, считали motion.

    Разрешение заведомо низкое: разность кадров считать быстрее, а вывод
    «двигалось или нет» от разрешения не зависит. Как и ``_probe_index``, всё
    в daemon-потоке с бюджетом — «фантомный» фильтр не вешает GUI, но учтите:
    бюджет считается ПОСЛЕ открытия, поэтому полный цикл на индекс —
    open (~0.5–3 с) + budget_s.

    Возвращает {index, ok, motion, frames, dark}.
    """
    box: dict = {"index": int(index), "ok": False, "motion": 0.0,
                 "frames": 0, "dark": True}

    def _worker() -> None:
        CAMERA_LOCK.acquire()   # см. _opener: «камерных» нитей — одна за раз
        try:
            api = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
            cap, _fourcc = open_capture(index, api, width, height)
            if not cap.isOpened():
                cap.release()
                return
            frames: List = []
            t0 = time.monotonic()
            deadline = t0 + budget_s * READ_FRACTION
            while time.monotonic() < deadline and len(frames) < max_frames:
                ok, f = cap.read()
                if not ok or f is None:
                    break
                frames.append(f)
            box["frames"] = len(frames)
            box["ok"] = bool(frames)
            box["motion"] = motion_score(frames)
            if frames:
                box["dark"] = float(np.asarray(frames[-1], dtype=np.float32)
                                    .mean()) < DARK_MEAN_MAX
            cap.release()
        except Exception:  # noqa: BLE001 — сбой пробы не должен ронять GUI
            pass
        finally:
            CAMERA_LOCK.release()

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(budget_s + 1.0)
    if t.is_alive():
        _register_thread(t)
    return box


def identify_by_motion(indices: List[int], budget_s: float = 2.5,
                       should_stop: Optional[callable] = None) -> List[dict]:
    """Пройти по индексам и померить движение (пользователь машет рукой).

    Возвращает list[dict] от ``probe_motion`` — по одному на индекс, пока не
    попросили остановиться. Вызывать из фонового потока.
    """
    out: List[dict] = []
    for i in indices:
        if should_stop is not None and should_stop():
            break
        r = probe_motion(i, budget_s)
        log.info("идентификация: камера %d motion=%s frames=%s dark=%s",
                 i, r["motion"], r["frames"], r["dark"])
        out.append(r)
    wait_pending_probes()
    return out


def pick_by_motion(results: List[dict], min_motion: float = MOTION_MIN
                   ) -> Optional[int]:
    """Индекс камеры, перед которой двигались (None — если ни перед одной).

    Чёрные кадры не кандидаты: «движение в чёрном кадре» — это шум, а не
    камера. Порог ``MOTION_MIN`` отделяет движение от шума сжатия.
    """
    cands = [r for r in results
             if float(r.get("motion") or 0.0) >= min_motion
             and not r.get("dark")]
    if not cands:
        return None
    return int(max(cands, key=lambda r: (float(r["motion"]),
                                         -int(r["index"])))["index"])
