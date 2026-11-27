"""Контрактные структуры (DTO), пересечающие границы слоев.

Этот модуль — «словарь» данных приложения: все объекты, которые ходят
между доменом и адаптерами, описаны здесь. В домен никогда не попадают
объекты torch/cv2/transformers — только эти простые dataclass'ы.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Ключевые точки COCO (индекс -> имя). Используем подмножество «белого списка»
# из ТЗ: плечи, локти, таз, колени, лодыжки. Кисти/глаза/уши/нос — НЕ
# читаем и НЕ рисуем (Правило 1).
# ---------------------------------------------------------------------------
COCO_KEYPOINT_IDS = {
    "nose": 0,
    "left_eye": 1,
    "right_eye": 2,
    "left_ear": 3,
    "right_ear": 4,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 9,
    "right_wrist": 10,
    "left_hip": 11,
    "right_hip": 12,
    "left_knee": 13,
    "right_knee": 14,
    "left_ankle": 15,
    "right_ankle": 16,
}

#: Имя -> id (для обратного отображения результатов инференса)
KEYPOINT_ID_TO_NAME: Dict[int, str] = {v: k for k, v in COCO_KEYPOINT_IDS.items()}

#: Суставы, реально используемые в логике FSM (рисуются и читаются)
USED_KEYPOINTS = (
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
)

#: Связи скелета для отрисовки (только те, что задействованы в логике)
SKELETON_EDGES = (
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("right_shoulder", "right_elbow"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("right_hip", "right_knee"),
    ("left_knee", "left_ankle"),
    ("right_knee", "right_ankle"),
)


@dataclass
class Keypoint:
    """Одна ключевая точка в пикселях полного кадра."""
    name: str
    x: float
    y: float
    conf: float  # уверенность модели 0..1 (до сглаживания)


@dataclass
class PersonPose:
    """Поза одного человека (решение PoseBackend для одного кадра).

    bbox — в пикселях полного кадра, формат (x1, y1, w, h).
    keypoints — только из USED_KEYPOINTS (остальные бросаем еще в бэкенде).
    """
    bbox: tuple  # (x1, y1, w, h)
    area: float
    keypoints: Dict[str, Keypoint] = field(default_factory=dict)


@dataclass
class ExerciseStat:
    """Снимок состояния одного упражнения для GUI."""
    name: str
    title: str
    count: int
    goal: int
    state: str      # СТОЯ/СЕД/ПАУЗА/ГОТОВО/«—»
    angle: float    # последнее значение сигнала: угол (°) или доля спуска (×)
    unit: str = "°" # единица значения ("°" | "×")


@dataclass
class FrameStats:
    """Снимок состояния кадра для GUI (простые типы, без numpy/torch).

    Упражнения — динамический словарь: приложение масштабируется на
    произвольное число упражнений (см. app/domain/specs.py).
    """
    fps: float = 0.0
    person_found: bool = False
    goal_achieved: bool = False
    exercises: Dict[str, ExerciseStat] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# События домена (уходящие наружу: GUI, Arduino)
# ---------------------------------------------------------------------------
EVENT_REP = "rep"            # повторение засчитано (exercise = имя упражнения)
EVENT_GOAL = "goal"          # все цели достигнуты (один раз за сессию)


@dataclass
class ExerciseEvent:
    kind: str        # EVENT_REP | EVENT_GOAL
    exercise: str = ""  # имя упражнения (для EVENT_GOAL — пусто: событие глобальное)
    count: int = 0     # текущий счётчик по упражнению (для EVENT_REP)


# ---------------------------------------------------------------------------
# Конфигурация приложения (из диалога настроек; сохраняется в config.json)
# ---------------------------------------------------------------------------
@dataclass
class AppConfig:
    # Источник кадров
    source_type: str = "camera"        # "camera" | "file"
    camera_index: int = 0
    camera_name: str = ""             # имя камеры (DirectShow) — для показа
    camera_path: str = ""             # DevicePath (PnP) — СТАБИЛЬНЫЙ идентификатор:
                                      # в нём VID/PID и экземпляр PnP. Индекс и имя
                                      # меняются (перетынули USB, добавили OBS-камеру),
                                      # путь — нет. Им и возвращаем выбор.
    camera_backend: str = "auto"      # "auto" (DSHOW, затем MSMF) | "dshow" | "msmf".
                                      # MSMF умеет поворачивать кадр по ориентации
                                      # устройства, но на этой машине для c922 он
                                      # открывается и молчит (read() = 10 с blocked).
    camera_fps: int = 30              # запрашиваемый fps (только после MJPG-режима:
                                      # set(CAP_PROP_FPS) в DSHOW пересобирает поток
                                      # и сбрасывает MJPG на YUY2)
    camera_backend_hints: str = ""    # JSON {"index": "MSMF"|"DSHOW"} — какой
                                      # бэкенд реально работал (последняя проба)
    camera_width: int = 1280          # запрашиваемое разрешение. С явным MJPG:
    camera_height: int = 720          # c922 — 720p до 60 fps, 1080p 30 fps.
                                      # Без FOURCC драйвер берёт YUY2: 720p 10 fps,
                                      # 1080p 5 fps (замер) — счёт начинает отставать.
    msmf_hw_transforms: bool = True   # False -> OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0
                                      # ДО импорта cv2 (лечит очень долгий первый кадр
                                      # на MSMF; opencv/opencv#17687)
    video_path: str = ""               # для source_type == "file" (loop)

    # Цели (контур: все счетчики активны одновременно)
    pushup_goal: int = 10
    squat_goal: int = 10

    # Звук: beep на каждое засчитанное повторение (Windows — системный звук)
    beep_enabled: bool = True

    # CV (вариант A: transformers)
    detector_repo: str = "PekingU/rtdetr_r50vd_coco_o365"
    pose_repo: str = "usyd-community/vitpose-plus-base"  # .../vitpose-plus-large и т.д.
    dataset_index: int = 0             # MoE-эксперт ViTPose+: 0=COCO ... 5=OCHuman
    person_conf: float = 0.3           # порог детектора (RT-DETR)
    kp_conf: float = 0.3               # мин. уверенность ключевой точки, чтобы считать её валидной
                                      # (0.3: при чёрной маске галлюцинаций мало, а на сложных
                                      #  позах модель даёт conf 0.4–0.5 — при 0.5 сигнал «мигает»)
    # Маска человека перед позой: всё вне bbox(людей)+margin закрашивается в чёрный.
    # Спасает от «людей» на фоне (фигурки, висящая одежда) в захламлённых сценах:
    # модель перестаёт класть скелет на фон. НУЖНО для комнат с захламлением.
    person_mask: bool = True
    person_mask_margin_frac: float = 0.15  # запас вокруг bbox, доля от max(w, h) bbox
    offline: bool = False              # не ходить в сеть (модели из models/)

    # Сглаживание One-Euro
    one_euro_min_cutoff: float = 1.0
    one_euro_beta: float = 0.5
    one_euro_d_cutoff: float = 1.0

    # Присед: режим угла. "hybrid" = (a) таз-колено-лодыжка, фолбэк (b) плечо-таз-колено
    squat_angle_mode: str = "hybrid"   # "ankle" | "shoulder" | "hybrid"
    squat_stand_deg: float = 160.0     # угол > порога => СТОЯ
    squat_sit_deg: float = 90.0        # угол < порога => СЕД

    # Присед: тип сигнала (главный переключатель).
    #   "descent" — спуск таза к опорной точке: вертикальное расстояние
    #               таз→лодыжка, нормированное на исходное (стоя) значение.
    #               Работает во ВСЕХ проекциях (лицом/боком/спиной): в 2D-углах
    #               ноги при фронтальной проекции уходят вглубь сцены.
    #   "angle"   — классический 2D-угол (корректен только для бокового ракурса)
    squat_signal: str = "descent"      # "descent" | "angle"
    squat_stand_frac: float = 0.80     # descent: значение > порога => СТОЯ (доля от «стоя»)
    squat_sit_frac: float = 0.55       # descent: значение < порога => СЕД

    # Отжимания (человек стоит у кровати, упор в кровать, руки за спиной):
    #   "hip"          — Плечо-Локоть-Таз (дефолт; линия сцены не нужна)
    #   "support_line" — Плечо-Локоть-«линия опоры» (плоскость кровати, y в дробной части высоты кадра)
    pushup_angle_mode: str = "hip"
    support_line_frac: float = 0.65    # высота «линии опоры», доля высоты кадра (калибруется по видео)
    pushup_up_deg: float = 160.0       # угол > порога => ВВЕРХ (руки выпрямлены)
    pushup_down_deg: float = 90.0      # угол < порога => ВНИЗ (локти согнуты)

    # Анти-дребезг FSM: мин. время удержания нового состояния перед подтверждением
    fsm_hold_ms: int = 200
    fsm_max_pause_ms: int = 2500       # пауза дольше этого сбрасывает переход в работе (FSM)

    # Arduino
    arduino_port: str = "COM3"
    arduino_baud: int = 115200
    arduino_led_pin: int = 13          # для скетча (в settings — информационно)
    arduino_fqbn: str = "arduino:avr:uno"
    arduino_cli: str = r"I:\Arduino\arduino-cli_1.5.2-rc.1_Windows_64bit\arduino-cli.exe"
    arduino_enabled: bool = True

    # ------------------------------------------------------------- служебное
    def save(self, path) -> None:
        """Сохранить в JSON (dataclass -> dict)."""
        import json
        from dataclasses import asdict
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)

    @staticmethod
    def load(path) -> "AppConfig":
        """Загрузить из JSON; неизвестные ключи (новые версии) — игнорировать."""
        import json
        from dataclasses import fields
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        known = {fl.name for fl in fields(AppConfig)}
        cfg = AppConfig(**{k: v for k, v in data.items() if k in known})
        return cfg