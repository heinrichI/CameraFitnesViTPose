"""Диалог настроек: заполняет AppConfig и сохраняет его в config.json.

Секции: источник кадров, цели, CV-модели и сглаживание, геометрия
упражнений (пороги — калибруются по записанному пользователем MP4),
Arduino (порт, скетч, arduino-cli).
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea,
    QSpinBox, QVBoxLayout, QWidget,
)

from ..domain.dto import AppConfig
from .arduino import ArduinoManager, list_com_ports
from .camera_preview import CameraPreviewDialog

POSE_MODELS = (
    "usyd-community/vitpose-plus-base",
    "usyd-community/vitpose-plus-large",
    "usyd-community/vitpose-base",
    "usyd-community/vitpose-base-simple",
)


class SettingsDialog(QDialog):
    def __init__(self, parent, cfg: AppConfig,
                 arduino_mgr: "ArduinoManager | None",
                 config_path: Path) -> None:
        super().__init__(parent)
        self.setWindowTitle("Настройки")
        self.cfg = cfg
        self._arduino = arduino_mgr
        self._config_path = config_path
        self.setMinimumSize(560, 720)
        self._build_ui()
        self._load_from_cfg()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        form = QVBoxLayout(inner)

        # --- источник кадров -------------------------------------------------
        gb_src = QGroupBox("Источник кадров")
        f = QFormLayout(gb_src)
        self.cb_source = QComboBox()
        self.cb_source.addItems(["Камера", "MP4-файл (отладка, loop)"])
        self.sp_cam = QSpinBox(); self.sp_cam.setRange(0, 10)
        self.sp_cam_w = QSpinBox(); self.sp_cam_w.setRange(160, 3840)
        self.sp_cam_h = QSpinBox(); self.sp_cam_h.setRange(120, 2160)
        wh = QHBoxLayout(); wh.addWidget(self.sp_cam_w); wh.addWidget(QLabel("×")); wh.addWidget(self.sp_cam_h)
        wh.addWidget(QLabel("  (C922 в MJPG: 720p до 60 fps, 1080p 30 fps)"))
        self.cb_backend = QComboBox()
        self.cb_backend.addItems(["auto (DSHOW, затем MSMF)", "DSHOW", "MSMF"])
        self.cb_backend.setToolTip(
            """DSHOW — измеренный рабочий вариант для Logitech c922 (MJPG, 30 fps).
MSMF умеет поворачивать кадр по ориентации устройства, но на этой машине
для c922 он открывается и молчит: каждый read() блокируется на 10 с.
Если камера показывает кадр повёрнутым на 90° — выберите MSMF.""")
        self.sp_fps = QSpinBox()
        self.sp_fps.setRange(5, 60)
        self.sp_fps.setSuffix(" fps")
        self.sp_fps.setToolTip(
            """Запрашиваемые кадры/с. Просятся только если режим (MJPG) не
согласовался при открытии: set(CAP_PROP_FPS) в DirectShow пересобирает
поток и сбрасывает MJPG на YUY2 (opencv/opencv#9084).""")
        self.cb_msmf_hw = QCheckBox("MSMF: аппаратные преобразования (первый кадр быстрее)")
        self.cb_msmf_hw.setToolTip(
            """Снятие галочки выставляет OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0
до импорта cv2 — лечит очень долгий первый кадр на MSMF.
Применяется после перезапуска приложения.""")
        self.lbl_cam_id = QLabel("")
        self.sp_cam_w.setToolTip(
            "Запрашиваемое разрешение. Приложение явно просит режим MJPG:\n"
            "C922 MJPG — 1280x720 до 60 fps, 1920x1080 30 fps.\n"
            "Без MJPG драйвер берёт YUY2: 720p = 10 fps, 1080p = 5 fps\n"
            "(USB 2.0 не тянет несжатую 1080p) — счёт отстаёт.\n"
            "Модель работает на 256x192-кропах — 720p достаточно.")
        btn_cam_preview = QPushButton("Превью"); btn_cam_preview.setFixedWidth(90)
        btn_cam_preview.clicked.connect(self._on_cam_preview)
        cam_row = QHBoxLayout(); cam_row.addWidget(self.sp_cam); cam_row.addWidget(btn_cam_preview)
        self.ed_file = QLineEdit(); self.ed_file.setPlaceholderText("путь к .mp4")
        btn_file = QPushButton("..."); btn_file.setFixedWidth(40)
        btn_file.clicked.connect(self._choose_file)
        fh = QHBoxLayout(); fh.addWidget(self.ed_file); fh.addWidget(btn_file)
        f.addRow("Тип:", self.cb_source)
        f.addRow("Индекс камеры:", cam_row)
        f.addRow("Разрешение:", wh)
        f.addRow("Кадры/с:", self.sp_fps)
        f.addRow("Бэкенд:", self.cb_backend)
        f.addRow("", self.cb_msmf_hw)
        f.addRow("", self.lbl_cam_id)
        f.addRow("Файл:", fh)
        form.addWidget(gb_src)

        # --- цели -------------------------------------------------------------
        gb_goal = QGroupBox("Цели (контур: все упражнения одновременно)")
        f = QFormLayout(gb_goal)
        self.sp_pushup_goal = QSpinBox(); self.sp_pushup_goal.setRange(1, 1000)
        self.sp_squat_goal = QSpinBox(); self.sp_squat_goal.setRange(1, 1000)
        self.cb_beep = QCheckBox("Beep на каждое засчитанное повторение")
        f.addRow("Отжимания:", self.sp_pushup_goal)
        f.addRow("Приседания:", self.sp_squat_goal)
        f.addRow("", self.cb_beep)
        form.addWidget(gb_goal)

        # --- CV ---------------------------------------------------------------
        gb_cv = QGroupBox("CV (вариант A: transformers + RT-DETR + ViTPose)")
        f = QFormLayout(gb_cv)
        self.cb_pose = QComboBox(); self.cb_pose.addItems(list(POSE_MODELS))
        self.cb_pose.setEditable(True)
        self.sp_ds = QSpinBox(); self.sp_ds.setRange(0, 5)
        self.sp_ds.setToolTip("MoE-эксперт ViTPose+: 0=COCO ... 5=OCHuman (окклюзии)")
        self.sp_person = QDoubleSpinBox(); self.sp_person.setRange(0.05, 1.0); self.sp_person.setSingleStep(0.05)
        self.sp_kp = QDoubleSpinBox(); self.sp_kp.setRange(0.05, 1.0); self.sp_kp.setSingleStep(0.05)
        self.sp_oec = QDoubleSpinBox(); self.sp_oec.setRange(0.1, 10.0); self.sp_oec.setSingleStep(0.1)
        self.sp_obeta = QDoubleSpinBox(); self.sp_obeta.setRange(0.0, 10.0); self.sp_obeta.setSingleStep(0.1)
        self.cb_offline = QCheckBox("Оффлайн (модели только из models/)")
        f.addRow("Модель поз:", self.cb_pose)
        f.addRow("dataset_index (эксперт):", self.sp_ds)
        f.addRow("Порог человека (RT-DETR):", self.sp_person)
        f.addRow("Мин. conf ключевой точки:", self.sp_kp)
        f.addRow("One-Euro min_cutoff:", self.sp_oec)
        f.addRow("One-Euro beta:", self.sp_obeta)
        f.addRow("", self.cb_offline)
        form.addWidget(gb_cv)

        # --- присед -----------------------------------------------------------
        gb_sq = QGroupBox("Присед: сигнал и пороги (калибруются по MP4)")
        f = QFormLayout(gb_sq)
        self.cb_sq_signal = QComboBox()
        self.cb_sq_signal.addItems([
            "descent: спуск таза к опоре (работает во всех проекциях)",
            "angle: 2D-угол (только боковой ракурс)",
        ])
        # descent-пороги (доли от «стоя»)
        self.sp_sq_frac_hi = QDoubleSpinBox(); self.sp_sq_frac_hi.setRange(0.30, 1.20); self.sp_sq_frac_hi.setSingleStep(0.01)
        self.sp_sq_frac_hi.setToolTip("СТОЯ: спуск > порога (1.0 = исходное стоящее положение)")
        self.sp_sq_frac_lo = QDoubleSpinBox(); self.sp_sq_frac_lo.setRange(0.10, 0.90); self.sp_sq_frac_lo.setSingleStep(0.01)
        self.sp_sq_frac_lo.setToolTip("СЕД: спуск < порога (глубокий присед ≈ 0.4-0.5)")
        # angle-параметры (только для режима "angle")
        self.cb_sq_mode = QComboBox()
        self.cb_sq_mode.addItems(["hybrid (a→b)", "ankle (только a)", "shoulder (только b)"])
        self.sp_sq_high = QDoubleSpinBox(); self.sp_sq_high.setRange(30, 180); self.sp_sq_high.setSingleStep(1)
        self.sp_sq_low = QDoubleSpinBox(); self.sp_sq_low.setRange(30, 180); self.sp_sq_low.setSingleStep(1)
        f.addRow("Сигнал:", self.cb_sq_signal)
        f.addRow("СТОЯ: спуск > (доля):", self.sp_sq_frac_hi)
        f.addRow("СЕД: спуск < (доля):", self.sp_sq_frac_lo)
        f.addRow("Режим угла (только angle):", self.cb_sq_mode)
        f.addRow("СТОЯ: угол > (°):", self.sp_sq_high)
        f.addRow("СЕД: угол < (°):", self.sp_sq_low)
        self._sq_angle_widgets = (self.cb_sq_mode, self.sp_sq_high, self.sp_sq_low)
        self.cb_sq_signal.currentIndexChanged.connect(self._on_sq_signal_changed)
        form.addWidget(gb_sq)

        # --- отжимания ---------------------------------------------------------
        gb_pu = QGroupBox("Отжимания: человек стоит у кровати, упор в кровать, руки за спиной")
        f = QFormLayout(gb_pu)
        self.cb_pu_mode = QComboBox()
        self.cb_pu_mode.addItems(["Плечо-Локоть-Таз (дефолт)", "Плечо-Локоть-линия опоры (кровать)"])
        self.sp_line = QDoubleSpinBox(); self.sp_line.setRange(0.0, 1.0); self.sp_line.setSingleStep(0.01)
        self.sp_line.setToolTip("Высота «линии опоры» (верх кровати), доля высоты кадра. Калибруется по MP4.")
        self.sp_pu_high = QDoubleSpinBox(); self.sp_pu_high.setRange(30, 180); self.sp_pu_high.setSingleStep(1)
        self.sp_pu_low = QDoubleSpinBox(); self.sp_pu_low.setRange(30, 180); self.sp_pu_low.setSingleStep(1)
        self.sp_hold = QSpinBox(); self.sp_hold.setRange(0, 2000); self.sp_hold.setSingleStep(50)
        self.sp_hold.setSuffix(" мс")
        f.addRow("Режим угла:", self.cb_pu_mode)
        f.addRow("Линия опоры (доля высоты):", self.sp_line)
        f.addRow("ВВЕРХ: угол > (°):", self.sp_pu_high)
        f.addRow("ВНИЗ: угол < (°):", self.sp_pu_low)
        f.addRow("Удержание перехода FSM:", self.sp_hold)
        form.addWidget(gb_pu)

        # --- arduino ------------------------------------------------------------
        gb_ar = QGroupBox("Arduino (Uno)")
        f = QFormLayout(gb_ar)
        self.cb_ar_on = QCheckBox("Использовать Arduino")
        self.cb_port = QComboBox(); self.cb_port.setEditable(True)
        self.cb_port.addItems(list_com_ports() or [])
        self.sp_baud = QComboBox(); self.sp_baud.setEditable(True)
        self.sp_led = QSpinBox(); self.sp_led.setRange(0, 53)
        self.ed_fqbn = QLineEdit()
        self.ed_cli = QLineEdit()
        self.ed_cli.setPlaceholderText("путь к arduino-cli.exe")
        self.ed_cli.setReadOnly(True)
        btn_cli = QPushButton("..."); btn_cli.setFixedWidth(40)
        btn_cli.clicked.connect(lambda: self._choose_file(self.ed_cli,
                                     filter="arduino-cli.exe (*.exe)"))
        ch = QHBoxLayout(); ch.addWidget(self.ed_cli); ch.addWidget(btn_cli)
        self.btn_upload = QPushButton("Собрать и загрузить скетч (arduino-cli)")
        self.lbl_upload = QLabel("")
        self.btn_upload.clicked.connect(self._on_upload)
        self._fill_baud_choices()
        f.addRow("", self.cb_ar_on)
        f.addRow("Порт:", self.cb_port)
        f.addRow("Скорость:", self.sp_baud)
        f.addRow("LED pin (информация для скетча):", self.sp_led)
        f.addRow("FQBN:", self.ed_fqbn)
        f.addRow("arduino-cli:", ch)
        f.addRow("", self.btn_upload)
        f.addRow("", self.lbl_upload)
        form.addWidget(gb_ar)

        # --- кнопки --------------------------------------------------------------
        bh = QHBoxLayout()
        bh.addStretch(1)
        ok = QPushButton("OK"); ok.clicked.connect(self._on_ok)
        cancel = QPushButton("Отмена"); cancel.clicked.connect(self.reject)
        bh.addWidget(ok); bh.addWidget(cancel)
        form.addLayout(bh)

        scroll.setWidget(inner)
        root.addWidget(scroll)

    def _on_sq_signal_changed(self, _idx: int) -> None:
        """Режим angle — неактивен в режиме descent (и наоборот)."""
        is_angle = self.cb_sq_signal.currentIndex() == 1
        for w in self._sq_angle_widgets:
            w.setEnabled(is_angle)

    def _fill_baud_choices(self) -> None:
        for b in (1200, 2400, 4800, 9600, 19200, 38400, 57600, 115200, 230400, 921600):
            if self.sp_baud.findText(str(b)) < 0:
                self.sp_baud.addItem(str(b))
        self.sp_baud.setCurrentText(str(115200))

    def _choose_file(self, target: QLineEdit | None = None, filter: str = "") -> None:
        tgt = target or self.ed_file
        flt = filter or "Видео (*.mp4 *.avi *.mov *.mkv)"
        path = QFileDialog.getOpenFileName(self, "Выберите файл", tgt.text() or ".", flt)[0]
        if path:
            tgt.setText(path)

    def _on_cam_preview(self) -> None:
        """Живое превью камеры с индексом из спина-бокса."""
        CameraPreviewDialog(self, self.sp_cam.value()).exec()

    @staticmethod
    def _camera_id_text(c) -> str:
        """Что запомнено о камере: имя + PnP-путь (путь стабильнее индекса)."""
        name = (getattr(c, "camera_name", "") or "").strip()
        path = (getattr(c, "camera_path", "") or "").strip()
        if not name and not path:
            return "Камера не запомнена — нажмите «Обновить» в главном окне."
        return "Запомнено: " + (name or "—") + " | " + (path[:80] or "путь не сохранён")

    # ------------------------------------------------------------- данные
    def _load_from_cfg(self) -> None:
        c = self.cfg
        self.cb_source.setCurrentIndex(0 if c.source_type == "camera" else 1)
        self.sp_cam.setValue(c.camera_index)
        self.sp_cam_w.setValue(c.camera_width)
        self.sp_cam_h.setValue(c.camera_height)
        self.sp_fps.setValue(int(getattr(c, "camera_fps", 30)))
        self.cb_backend.setCurrentIndex(
            {"auto": 0, "dshow": 1, "msmf": 2}.get(
                (getattr(c, "camera_backend", "auto") or "auto").lower(), 0))
        self.cb_msmf_hw.setChecked(bool(getattr(c, "msmf_hw_transforms", True)))
        self.lbl_cam_id.setText(self._camera_id_text(c))
        self.ed_file.setText(c.video_path)
        self.sp_pushup_goal.setValue(c.pushup_goal)
        self.sp_squat_goal.setValue(c.squat_goal)
        self.cb_beep.setChecked(c.beep_enabled)
        self.cb_pose.setEditText(c.pose_repo)
        self.sp_ds.setValue(c.dataset_index)
        self.sp_person.setValue(c.person_conf)
        self.sp_kp.setValue(c.kp_conf)
        self.sp_oec.setValue(c.one_euro_min_cutoff)
        self.sp_obeta.setValue(c.one_euro_beta)
        self.cb_offline.setChecked(c.offline)
        self.cb_sq_signal.setCurrentIndex(0 if c.squat_signal == "descent" else 1)
        self.sp_sq_frac_hi.setValue(c.squat_stand_frac)
        self.sp_sq_frac_lo.setValue(c.squat_sit_frac)
        self.cb_sq_mode.setCurrentIndex({"hybrid": 0, "ankle": 1, "shoulder": 2}
                                        .get(c.squat_angle_mode, 0))
        self.sp_sq_high.setValue(c.squat_stand_deg)
        self.sp_sq_low.setValue(c.squat_sit_deg)
        self.cb_pu_mode.setCurrentIndex(0 if c.pushup_angle_mode == "hip" else 1)
        self.sp_line.setValue(c.support_line_frac)
        self.sp_pu_high.setValue(c.pushup_up_deg)
        self.sp_pu_low.setValue(c.pushup_down_deg)
        self.sp_hold.setValue(c.fsm_hold_ms)
        self.cb_ar_on.setChecked(c.arduino_enabled)
        self.cb_port.setCurrentText(c.arduino_port)
        self.sp_baud.setCurrentText(str(c.arduino_baud))
        self.sp_led.setValue(c.arduino_led_pin)
        self.ed_fqbn.setText(c.arduino_fqbn)
        self.ed_cli.setText(c.arduino_cli)

    def _collect(self) -> AppConfig:
        from dataclasses import replace
        c = self.cfg
        return replace(c,
            source_type="camera" if self.cb_source.currentIndex() == 0 else "file",
            camera_index=self.sp_cam.value(),
            camera_width=self.sp_cam_w.value(),
            camera_height=self.sp_cam_h.value(),
            camera_fps=self.sp_fps.value(),
            camera_backend=("auto", "dshow", "msmf")[self.cb_backend.currentIndex()],
            msmf_hw_transforms=self.cb_msmf_hw.isChecked(),
            video_path=self.ed_file.text().strip(),
            pushup_goal=self.sp_pushup_goal.value(),
            squat_goal=self.sp_squat_goal.value(),
            beep_enabled=self.cb_beep.isChecked(),
            pose_repo=self.cb_pose.currentText().strip(),
            dataset_index=self.sp_ds.value(),
            person_conf=self.sp_person.value(),
            kp_conf=self.sp_kp.value(),
            one_euro_min_cutoff=self.sp_oec.value(),
            one_euro_beta=self.sp_obeta.value(),
            offline=self.cb_offline.isChecked(),
            squat_signal="descent" if self.cb_sq_signal.currentIndex() == 0 else "angle",
            squat_stand_frac=self.sp_sq_frac_hi.value(),
            squat_sit_frac=self.sp_sq_frac_lo.value(),
            squat_angle_mode=("hybrid", "ankle", "shoulder")[self.cb_sq_mode.currentIndex()],
            squat_stand_deg=self.sp_sq_high.value(),
            squat_sit_deg=self.sp_sq_low.value(),
            pushup_angle_mode="hip" if self.cb_pu_mode.currentIndex() == 0 else "support_line",
            support_line_frac=self.sp_line.value(),
            pushup_up_deg=self.sp_pu_high.value(),
            pushup_down_deg=self.sp_pu_low.value(),
            fsm_hold_ms=self.sp_hold.value(),
            arduino_enabled=self.cb_ar_on.isChecked(),
            arduino_port=self.cb_port.currentText().strip(),
            arduino_baud=int(self.sp_baud.currentText() or 115200),
            arduino_led_pin=self.sp_led.value(),
            arduino_fqbn=self.ed_fqbn.text().strip() or "arduino:avr:uno",
            arduino_cli=self.ed_cli.text().strip(),
        )

    def _on_ok(self) -> None:
        new = self._collect()
        if new.source_type == "file" and not new.video_path:
            self.lbl_upload.setText("Для типа «MP4» укажите файл")
            return
        self.cfg = new
        new.save(self._config_path)
        self.accept()

    def _on_upload(self) -> None:
        if self._arduino is None:
            self.lbl_upload.setText("Arduino отключен — ничего загружать")
            return
        self.btn_upload.setEnabled(False)
        self.lbl_upload.setText("Сборка/загрузка... (порт закрыт)")
        self._arduino.request_upload()

    # вызывается из MainWindow после upload_finished
    def notify_upload(self, ok: bool, msg: str) -> None:
        self.btn_upload.setEnabled(True)
        self.lbl_upload.setText(("OK: " if ok else "Ошибка: ") + msg[:120])