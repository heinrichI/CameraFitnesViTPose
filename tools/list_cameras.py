r"""Аудит камер: что есть, что камера обещает и что реально даёт.

Использование (из venv):
    .venv\Scripts\python tools\list_cameras.py                 # обзор индексов
    .venv\Scripts\python tools\list_cameras.py --modes         # режимы по ffmpeg
    .venv\Scripts\python tools\list_cameras.py --bench 1       # замеры индекса 1
    .venv\Scripts\python tools\list_cameras.py --bench 1 --modes 1280x720,1920x1080

Почему здесь ОДИН поток
----------------------
Прошлая версия сканировала 8 индексов в 8 потоках (ThreadPoolExecutor). Две нити,
одновременно открывающие камеры в одном процессе, — это access violation внутри
OpenCV/DirectShow (строит граф захвата глобально для процесса). Теперь индексы
перебираются по очереди, а сам код открытий общий с приложением
(app/adapters/frame_source), то есть меряется ровно то, что видит пользователь.

Что печатается
--------------
1. DirectShow-перечисление: индекс, имя, VID:PID, DevicePath (это и есть
   стабильный идентификатор, который приложение хранит в config.json).
2. --modes: что камера сама сообщает через IAMStreamConfig (вывод ffmpeg):
   для c922 там только yuyv422 и mjpeg; «современных» кодеков там нет, поэтому
   выбор MJPG — не консерватизм, а единственное, что умеет устройство на
   больших разрешениях.
3. --bench: время открытия, реальный FOURCC/размер, измеренный fps. Сравнивает
   запрос MJPG с режимом «как выберет драйвер» — это и есть причина «счёт
   отстаёт» (YUY2 на 1080p = 5 fps).
"""
from __future__ import annotations

import argparse
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2  # noqa: E402

sys.path.insert(0, ".")

from app.adapters import camera_names as cn  # noqa: E402
from app.adapters import dshow_names as dn   # noqa: E402
from app.adapters.frame_source import _backends_for  # noqa: E402


def show_devices() -> list:
    devs = dn.enumerate_devices()
    print("\nDirectShow-перечисление (порядок = индексы cv2.CAP_DSHOW):")
    for d in devs:
        vid = f"[{d['vid']}:{d['pid']}]" if d["vid"] else "[нет VID/PID]"
        print(f"  {d['index']:>2}  {d['name']!r:38} {vid:14} {d['path'][:60]}")
    if not devs:
        print("  пусто: нет comtypes и ffmpeg недоступен — приложение "
              "работает «Камера N» без имён")
    return devs


def show_modes(devs: list) -> None:
    print("\nЧто обещает камера (IAMStreamConfig через ffmpeg):")
    for d in devs:
        modes = dn.list_modes(d["name"])
        if not modes:
            continue
        print(f"  {d['index']} {d['name']!r}")
        for m in modes:
            print(f"      {m.get('size',''):11} {m.get('codec',''):8} "
                  f"{m.get('fps','')}")


def bench(index: int, sizes: list, prefer_mjpeg: bool = True) -> None:
    print(f"\nЗамеры индекса {index} (бэкенды: "
          f"{', '.join(str(b) for b in _backends_for('auto'))}):")
    print(f"  {'режим':>12} | {'MJPG-запрос':>11} | {'открытие':>8} | "
          f"{'fourcc':>6} | {'реально':>10} | {'fps':>5}")
    for (w, h) in sizes:
        for want_mjpg in (True, False) if prefer_mjpeg else (True,):
            api = cv2.CAP_DSHOW
            t0 = time.monotonic()
            cap, fourcc = cn.open_capture(index, api, w, h,
                                          prefer_mjpeg=want_mjpg,
                                          correct_if_not_mjpeg=want_mjpg)
            open_s = time.monotonic() - t0
            if not cap.isOpened():
                print(f"  {w}x{h:>5} | {str(want_mjpg):>11} | "
                      f"не открылась ({open_s:.2f} с)")
                cap.release()
                continue
            got_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            got_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            frames, stamps = 0, []
            t1 = time.monotonic()
            while time.monotonic() - t1 < 3.0:
                ok, _f = cap.read()
                if ok:
                    frames += 1
                    stamps.append(time.monotonic() - t1)
            dt = (stamps[-1] - stamps[0]) if len(stamps) >= 2 else 3.0
            fps = frames / dt if dt > 0 else 0.0
            print(f"  {w}x{h:>5} | {str(want_mjpg):>11} | {open_s:8.2f} | "
                  f"{(fourcc or cn.fourcc_name(cap) or '?'):>6} | "
                  f"{got_w}x{got_h:>5} | {fps:5.1f}")
            cap.release()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", action="store_true",
                    help="показать режимы, которые объявляет камера (ffmpeg)")
    ap.add_argument("--bench", type=int, default=None,
                    help="замерить конкретный индекс")
    ap.add_argument("--modes-list", default="1280x720,1920x1080",
                    help="разрешения для --bench (через запятую)")
    args = ap.parse_args()

    devs = show_devices()
    if args.modes:
        show_modes(devs)
    if args.bench is not None:
        sizes = []
        for s in args.modes_list.split(","):
            w, _, h = s.partition("x")
            if w.isdigit() and h.isdigit():
                sizes.append((int(w), int(h)))
        bench(args.bench, sizes or [(1280, 720), (1920, 1080)])

    # потоки пробы могли остаться внутри DirectShow — не даём процессу висеть
    if cn.wait_pending_probes():
        print("\nвнимание: поток(а) камеры не отпустили устройство")


if __name__ == "__main__":
    main()
