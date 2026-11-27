"""CV-бэкенд вариант A: transformers (HF) + RT-DETR + ViTPose+.

Двухэтапный конвейер:
1) RT-DETR (AutoModelForObjectDetection, repo PekingU/rtdetr_r50vd_coco_o365)
   детектирует людей: собственный letterbox-препроцесс 640x640 + ImageNet-
   нормализация (RTDetrImageProcessor 5.x не нормализует — проверено);
   bbox в пикселях полного кадра;
2) ViTPose+ (VitPoseForPoseEstimation, usyd-community/vitpose-plus-*)
   по bbox-кропам: кропы режутся из полного кадра 1080p (качество поз
   не теряется на уменьшении), post_process с target_sizes=(w, h)
   возвращает ключевые точки в пикселях полного кадра.

MoE-нюанс: модели vitpose-plus-* — mixture-of-experts: обязательно
inputs["dataset_index"] = tensor([N]) (0=COCO, 5=OCHuman — эксперт под
окклюзии, для «рук за спиной» предпочтительнее всего).

Веса: snapshot_download в models/<имя> (папка проекта, не системный кэш).
При offline=True — только локальные модели.

Ошибки инференса не выбрасываются: detect() вернёт [] (контракт PoseBackend).
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import cv2
import torch

from ..domain.dto import AppConfig, PersonPose, USED_KEYPOINTS, KEYPOINT_ID_TO_NAME
from .pose_backend import PoseBackend

log = logging.getLogger(__name__)


class TransformersPoseBackend(PoseBackend):
    def __init__(self, cfg: AppConfig, models_dir: Optional[Path] = None) -> None:
        self.cfg = cfg
        self.models_dir = Path(models_dir) if models_dir else Path("models")
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.detector = None      # AutoModelForDetection
        self.det_processor = None  # AutoImageProcessor
        self.pose_model = None    # VitPoseForPoseEstimation
        self.pose_processor = None
        self._warm = False
        self._load_models()

    # ------------------------------------------------------------------ модели
    def _load_models(self) -> None:
        t0 = time.time()
        log.info("Загрузка RT-DETR: %s", self.cfg.detector_repo)
        from transformers import AutoImageProcessor, AutoModelForObjectDetection
        det_path = self._ensure_repo(self.cfg.detector_repo, "rtdetr_r50vd")
        self.det_processor = AutoImageProcessor.from_pretrained(det_path)
        self.detector = AutoModelForObjectDetection.from_pretrained(
            det_path).to(self.device).eval()
        # индекс класса 'person' (у PekingU — COCO head, person=0; не хардкодим)
        lm = getattr(self.detector.config, "label2id", None) or {}
        self._person_label = lm.get("person", 0)

        log.info("Загрузка ViTPose: %s", self.cfg.pose_repo)
        from transformers import AutoImageProcessor, VitPoseForPoseEstimation
        pose_path = self._ensure_repo(
            self.cfg.pose_repo, self.cfg.pose_repo.split("/")[-1])
        self.pose_processor = AutoImageProcessor.from_pretrained(pose_path)
        self.pose_model = VitPoseForPoseEstimation.from_pretrained(
            pose_path).to(self.device).eval()
        log.info("Модели загружены за %.1f c (device=%s)", time.time() - t0, self.device)

    def _ensure_repo(self, repo_id: str, local_name: str) -> str:
        """Веса в models/<local_name>; при offline — только локально."""
        local = self.models_dir / local_name
        local_ok = local.is_dir() and any(local.iterdir())
        if local_ok:
            return str(local)
        if self.cfg.offline:
            raise RuntimeError(
                f"Модели '{repo_id}' нет в models/{local_name}, а offline=True. "
                f"Запустите один раз без offline для скачивания.")
        from huggingface_hub import snapshot_download
        log.info("Скачиваю '%s' в %s ...", repo_id, local)
        snapshot_download(repo_id, local_dir=str(local))
        return str(local)

    # ------------------------------------------------------------------ API
    def warmup(self) -> None:
        """Один пробный прогон на маленьком «пустом» кадре (инициализация CUDA)."""
        if self._warm:
            return
        dummy = np.zeros((256, 256, 3), dtype=np.uint8)
        try:
            self.detect(dummy)
        except Exception as e:  # noqa: BLE001
            log.warning("warmup: %s", e)
        self._warm = True

    def detect(self, frame_bgr: np.ndarray) -> List[PersonPose]:
        """Один кадр BGR -> list[PersonPose] (по убыванию area). Ошибки -> []."""
        try:
            return self._detect(frame_bgr)
        except Exception as e:  # noqa: BLE001
            log.exception("detect(): %s", e)
            return []

    # ------------------------------------------------------------ internals
    def _mask_outside_people(
        self, rgb_full: np.ndarray, boxes_full: list, w: int, h: int
    ) -> np.ndarray:
        """Всё вне bbox людей (+запас) — чёрный. Убирает «людей» на фоне
        (фигурки, висящая одежда, постеры), на которые ViTPose цепляется в
        захламлённых сценах. Запас = frac * max(w, h) bbox (но не меньше 25 px)."""
        mask = np.zeros((h, w), dtype=np.float32)
        frac = self.cfg.person_mask_margin_frac
        for x, y, bw, bh in boxes_full:
            m = max(int(frac * max(bw, bh)), 25)
            cv2.rectangle(
                mask,
                (int(max(x - m, 0)), int(max(y - m, 0))),
                (int(min(x + bw + m, w)), int(min(y + bh + m, h))),
                1.0,
                -1,
            )
        return (rgb_full * mask[..., None]).astype(np.uint8)

    def _detect(self, frame_bgr: np.ndarray) -> List[PersonPose]:
        h, w = frame_bgr.shape[:2]

        # --- 1) RT-DETR: собственный letterbox-препроцесс (640x640) -------
        # RTDetrImageProcessor 5.x НЕ нормализует в ImageNet -> используем свой.
        px_cpu, det_scale = _preprocess_det(frame_bgr)  # det_scale = M = max(h,w)
        px = px_cpu.to(self.device, torch.float32)
        with torch.inference_mode():
            out = self.detector(pixel_values=px)
        det_results = self.det_processor.post_process_object_detection(
            out, threshold=self.cfg.person_conf,
            target_sizes=[(det_scale, det_scale)])  # 0..1 -> пиксели полного кадра

        boxes = self._person_boxes(det_results)  # сразу в координатах полного кадра
        if not boxes:
            return []

        # bbox -> формат COCO: x, y, w, h (полный кадр)
        boxes_full = [
            (b[0], b[1], b[2] - b[0], b[3] - b[1]) for b in boxes
        ]

        # --- 2) ViTPose по полным bbox (пиксели берёт из полного кадра) ----
        rgb_full = _bgr2rgb(frame_bgr)
        # Маска — только если человек найден: без неё pose-модель цепляется за
        # фоновые «людей». Если человек не найден, показываем исходный кадр,
        # а не чёрный экран (иначе предпросмотр «тёмный» и непонятно,
        # работает ли камера).
        if self.cfg.person_mask and boxes_full:
            rgb_full = self._mask_outside_people(rgb_full, boxes_full, w, h)
            # cfg.person_mask_margin_frac учитывается внутри метода
        pose_inputs = self.pose_processor(
            images=rgb_full,
            boxes=[boxes_full],
            return_tensors="pt",
        ).to(self.device)
        # MoE-эксперт ViTPose+: один индекс на изображение
        pose_inputs["dataset_index"] = torch.full(
            (1,), self.cfg.dataset_index, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            pose_out = self.pose_model(**pose_inputs)
        # target_sizes=None: кропы и bbox уже в пикселях полного кадра,
        # координаты keypoints возвращаются в том же пространстве.
        persons = self.pose_processor.post_process_pose_estimation(
            pose_out, boxes=[boxes_full], threshold=self.cfg.kp_conf)

        # --- 3) DTO: используем только «белый список», координаты полн. кадра
        result: List[PersonPose] = []
        for b, res in zip(boxes_full, persons[0]):
            kps = {}
            labels = [int(v) for v in res["labels"].cpu().tolist()]
            coords = res["keypoints"].cpu().numpy()   # (K, 2)
            scores = res["scores"].cpu().numpy()      # (K,)
            for lid, (x, y), sc in zip(labels, coords, scores):
                name = KEYPOINT_ID_TO_NAME.get(lid)
                if name not in USED_KEYPOINTS:
                    continue
                kps[name] = _kp(name, float(x), float(y), float(sc))
            result.append(PersonPose(bbox=b, area=b[2] * b[3], keypoints=kps))
        result.sort(key=lambda p: p.area, reverse=True)
        return result

    def _person_boxes(self, det_results) -> List[tuple]:
        """Из результатов RT-DETR — bbox людей (VOC: x1, y1, x2, y2), полный кадр."""
        boxes = []
        res = det_results[0]
        labels = [int(x) for x in res.get("labels", [])]
        for b, l in zip(res.get("boxes", []), labels):
            if l == self._person_label:
                x1, y1, x2, y2 = [float(v) for v in b.tolist()]
                boxes.append((x1, y1, x2, y2))
        return boxes

    def close(self) -> None:
        self.detector = None
        self.pose_model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ------------------------------------------------------------------ сервис
# RT-DETR: вход 640x640, letterbox с сохранением пропорций, pad=114 (как mmdet)
_DET_INPUT_SIZE = 640
_IMNET_MEAN = (0.485, 0.456, 0.406)
_IMNET_STD = (0.229, 0.224, 0.225)
_PAD_VALUE = 114.0


def _preprocess_det(frame_bgr: np.ndarray) -> tuple:
    """BGR-кадр -> (pixel_values[1,3,640,640], M). M = max(h, w) кадра:
    пред-коробки RT-DETR нормализованы в 0..1 (относительно входа 640),
    а letterbox-масштаб обеих осей = M/640, поэтому x_orig = x_norm * M."""
    h, w = frame_bgr.shape[:2]
    M = float(max(h, w))
    s = _DET_INPUT_SIZE / M
    nw, nh = int(round(w * s)), int(round(h * s))
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((_DET_INPUT_SIZE, _DET_INPUT_SIZE, 3), _PAD_VALUE,
                     dtype=np.float32)
    canvas[:nh, :nw, :] = small
    px = canvas / 255.0
    px[:, :, 0] = (px[:, :, 0] - _IMNET_MEAN[0]) / _IMNET_STD[0]
    px[:, :, 1] = (px[:, :, 1] - _IMNET_MEAN[1]) / _IMNET_STD[1]
    px[:, :, 2] = (px[:, :, 2] - _IMNET_MEAN[2]) / _IMNET_STD[2]
    t = torch.from_numpy(np.ascontiguousarray(px.transpose(2, 0, 1))).float()
    return t.unsqueeze(0), M


def _kp(name: str, x: float, y: float, conf: float):
    from ..domain.dto import Keypoint
    return Keypoint(name=name, x=x, y=y, conf=conf)


def _bgr2rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
