r"""Калибровка по MP4: прогон видео через конвейер и анализ углов/репов.

Запуск (из папки проекта, в venv):
    .venv\Scripts\python tools\calibrate_video.py <video.mp4> [--ds 0] [--goal 3]

Скрипт:
* проигрывает видео постранично (RT-DETR + ViTPose + One-Euro + FSM);
* печатает углы упражнений по кадрам (выборочно) и события (решения FSM);
* в конце: счётчики, статистика углов и сохранение debug-кадров
  (момент максимального «седа» и средний кадр) в tools\calib_out\.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

# лог в консоль/файл: UTF-8, чтобы «×» и «°» не падали в cp1251
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

from app.adapters.transformers_backend import TransformersPoseBackend  # noqa: E402
from app.adapters.drawing import draw  # noqa: E402
from app.domain.dto import AppConfig  # noqa: E402
from app.domain.tracker import RestrictedExerciseTracker  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "calib_out"


def _gamma_lut(g: float) -> np.ndarray:
    return ((np.arange(256) / 255.0) ** g * 255).astype(np.uint8)


def _apply_gamma(frame, lut) -> "np.ndarray | None":
    return None if frame is None else cv2.LUT(frame, lut)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--ds", type=int, default=None,
                    help="dataset_index (MoE-эксперт ViTPose+; 0=COCO, 5=OCHuman)")
    ap.add_argument("--goal", type=int, default=3)
    ap.add_argument("--kp-conf", type=float, default=0.3)
    ap.add_argument("--person-conf", type=float, default=0.3)
    ap.add_argument("--signal", choices=("descent", "angle"), default="descent",
                    help="сигнал приседа: descent (любая проекция) | angle (боковой ракурс)")
    ap.add_argument("--gamma", type=float, default=1.0,
                    help="гамма-коррекция яркости (0.4-0.6 для тёмных видео)")
    ap.add_argument("--log-every", type=int, default=10,
                    help="печатать угол раз в N кадров")
    args = ap.parse_args()

    cfg = AppConfig(source_type="file", video_path=args.video,
                    pushup_goal=args.goal, squat_goal=args.goal,
                    offline=True, person_conf=args.person_conf,
                    kp_conf=args.kp_conf, squat_signal=args.signal)
    if args.ds is not None:
        cfg.dataset_index = args.ds

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print("Не удалось открыть:", args.video)
        return 1
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Видео: {n_frames} кадров @ {fps_video:.1f} fps "
          f"(~{n_frames / fps_video:.1f} c), ds={cfg.dataset_index}, "
          f"signal={cfg.squat_signal}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lut = _gamma_lut(args.gamma) if args.gamma != 1.0 else None
    backend = TransformersPoseBackend(cfg)
    tracker = RestrictedExerciseTracker(cfg)

    t0 = time.time()
    row_csv = []
    min_angle_frame = None
    min_angle = 1e9
    events = []
    last_st = None

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if lut is not None:
            frame = _apply_gamma(frame, lut)
        frame_events: list = []
        idx += 1
        t_ms = (idx / fps_video) * 1000.0
        pose = backend.detect(frame)
        person = pose[0] if pose else None
        frame_events = tracker.process(person, frame.shape[0], t_ms)
        st = tracker.stats_snapshot(person, fps_video)
        last_st = st

        row_csv.append([idx, round(idx / fps_video, 2),
                        1 if person else 0,
                        round(st.exercises["squat"].angle, 2),
                        round(st.exercises["pushup"].angle, 1),
                        st.exercises["squat"].state,
                        st.exercises["pushup"].state])

        sq_a = st.exercises["squat"].angle
        if person and sq_a < min_angle:
            min_angle, min_angle_frame = sq_a, (idx, frame, person, st)

        for ev in frame_events:
            print(f"  t={idx / fps_video:6.2f}s  {ev.kind}  {ev.exercise}"
                  f"  count={ev.count}")
        if idx % args.log_every == 0:
            p_found = "person" if person else "NO PERSON"
            u = "×" if cfg.squat_signal == "descent" else "°"
            print(f"f={idx:4d} t={idx / fps_video:6.2f}s {p_found}  "
                  f"squat={sq_a:6.2f}{u} ({st.exercises['squat'].state:7s})  "
                  f"pushup={st.exercises['pushup'].angle:6.1f}")
        if idx % 100 == 0:
            print(f"  ... {idx}/{n_frames}  ({time.time() - t0:.0f} s)")

    cap.release()
    backend.close()

    # --- результаты ---------------------------------------------------------
    print("\n=== ИТОГ ===")
    if last_st is not None:
        for name, ex in last_st.exercises.items():
            print(f"{name:8s}: count={ex.count}/{ex.goal}  state={ex.state}")
        print("цель (контур) достигнута:", last_st.goal_achieved)
    angles_sq = [r[3] for r in row_csv[1:] if r[2] == 1]
    if angles_sq:
        print("присед (кадры с person): min=%.2f  max=%.2f  mean=%.2f"
              % (min(angles_sq), max(angles_sq), sum(angles_sq) / len(angles_sq)))
        if cfg.squat_signal == "descent":
            print("(значения — доля спуска: ~1.0 = стоя, < %.2f = сед; "
                  "первые ~30 кадров — калибровка)" % cfg.squat_sit_frac)
    no_person = sum(1 for r in row_csv[1:] if r[2] == 0)
    print(f"кадров без человека: {no_person}/{len(row_csv) - 1}")

    csv_path = OUT_DIR / "angles.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t_s", "person", "squat_value", "pushup_angle",
                    "squat_state", "pushup_state"])  # squat_value: доля спуска (descent) или угол (angle)
        w.writerows(row_csv[1:])
    print("CSV углов:", csv_path)

    if min_angle_frame is not None:
        i, frame, person, st = min_angle_frame
        dbg = draw(frame, person, st, cfg)
        p = OUT_DIR / f"min_squat_f{i}.jpg"
        cv2.imwrite(str(p), dbg)
        print(f"Debug-кадр мин. угла ({min_angle:.1f}°): {p}")

    if row_csv:
        mid = row_csv[len(row_csv) // 2]
        print("Ср. кадр (f=%d): person=%s squat=%.1f pushup=%.1f"
              % (mid[0], mid[2], mid[3], mid[4]))
    print("Готово за %.1f s" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())