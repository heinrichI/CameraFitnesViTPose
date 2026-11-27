"""CameraPreviewDialog: живое превью выбранной камеры (адаптер, только GUI).

Помогает быстро понять, КАКАЯ именно камера стоит за индексом (вебка на
мониторе vs встроенная в ноутбук), не запуская весь конвейер с моделями.
Чтение кадров cv2 — лёгкая операция, допустимо в главном потоке.
"""
from __future__ import annotations

import cv2
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QDialog, QLabel, QPushButton, QVBoxLayout

from .frame_source import CameraFrameSource


class CameraPreviewDialog(QDialog):
    """Маленькое окно с live-кадрами камеры ``index`` (640x480).

    ``backend_hint`` — бэкенд из последней пробы (как у конвейера), чтобы
    превью показывало ТОТ ЖЕ кадр (ориентация/разрешение), что видит
    приложение, а не кадр другого бэкенда.
    """

    def __init__(self, parent, index: int,
                 backend_hint: str | None = None,
                 backend: str = "auto", fps: int = 30) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Превью — камера {index}")
        self.resize(680, 500)
        self._index = index

        root = QVBoxLayout(self)
        self.lbl = QLabel("Открываю камеру...")
        self.lbl.setAlignment(Qt.AlignCenter)
        self.lbl.setMinimumSize(640, 360)
        self.lbl.setStyleSheet("background:#101010; color:#888;")
        root.addWidget(self.lbl)

        close = QPushButton("Закрыть")
        close.clicked.connect(self.close)
        root.addWidget(close, alignment=Qt.AlignRight)

        # режим такой же, как у конвейера (MJPG), иначе превью показывает другой
        # поток и по fps, и по качеству картинки
        self._src = CameraFrameSource(index, 640, 480, frame_budget_s=6.0,
                                      backend_hint=backend_hint,
                                      backend=backend, fps=fps)
        if self._src.opened:
            self.setWindowTitle(f"Превью — {self._src.status_text()}")
        self._timer = None
        if not self._src.opened:
            self.lbl.setText(
                f"Камера {index} не открылась (или её заняло другое приложение). "
                f"Бэкенды: {backend}, подсказка: {backend_hint or 'нет'}.")
            return
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)  # ~30 fps превью

    # ------------------------------------------------------------------
    def _tick(self) -> None:
        frame = self._src.read_frame()
        if frame is None:
            if self._src.revive_if_silent():
                return
            self.lbl.setText(
                f"Камера {self._index} не отдаёт кадры "
                f"(бэкенд {self._src.backend_used}, "
                f"последний read() {self._src.stall_s:.1f} с)")
            self._timer.stop()
            return
        pix = _bgr_to_pixmap(frame, self.lbl.size())
        if pix is not None:
            self.lbl.setPixmap(pix)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if self._timer is not None:
            self._timer.stop()
        self._src.release()
        event.accept()


def _bgr_to_pixmap(frame_bgr, target) -> "QPixmap | None":
    try:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg)
        if target is not None and target.width() > 50 and target.height() > 50:
            pix = pix.scaled(target, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        return pix
    except Exception:  # noqa: BLE001
        return None