# detector.py - YOLOv8 detection for vehicles/persons and helmets

import numpy as np
from ultralytics import YOLO
import config


class VehiclePersonDetector:
    """Runs YOLOv8 COCO model to detect persons and vehicles."""

    def __init__(self):
        self.model = YOLO(config.COCO_MODEL_NAME)
        self.conf  = config.COCO_CONF_THRESHOLD
        print(f"[INFO] COCO model loaded: {config.COCO_MODEL_NAME}")

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Returns list of dicts:
            {class_id, class_name, bbox: [x1,y1,x2,y2], conf}
        """
        results = self.model(frame, conf=self.conf, verbose=False)[0]
        detections = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in (config.PERSON_CLASS_ID, *config.VEHICLE_CLASS_IDS):
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append({
                "class_id":   cls_id,
                "class_name": self.model.names[cls_id],
                "bbox":       [x1, y1, x2, y2],
                "conf":       float(box.conf[0]),
            })
        return detections


class HelmetDetector:
    """
    Runs a custom YOLOv8 helmet model on cropped motorcycle rider ROIs.

    Your model classes (confirmed from model file):
        Class 0 = "With Helmet"    → rider IS wearing helmet (safe)
        Class 1 = "Without Helmet" → rider NOT wearing helmet (VIOLATION)
    """

    def __init__(self):
        self._available = False
        self._class_names = {}
        try:
            import os
            if os.path.exists(config.HELMET_MODEL_PATH):
                self.model      = YOLO(config.HELMET_MODEL_PATH)
                self.conf       = config.HELMET_CONF_THRESHOLD
                self._available = True
                self._class_names = self.model.names
                print(f"[INFO] Helmet model loaded: {config.HELMET_MODEL_PATH}")
                print(f"[INFO] Helmet model classes: {self._class_names}")
            else:
                print(f"[WARN] Helmet model not found at {config.HELMET_MODEL_PATH}. "
                      "Helmet detection disabled.")
        except Exception as e:
            print(f"[WARN] Could not load helmet model: {e}. Helmet detection disabled.")

    @property
    def available(self) -> bool:
        return self._available

    def detect(self, frame: np.ndarray, roi: list[int]) -> list[dict]:
        """
        Runs helmet detection on the cropped ROI region.
        roi = [x1, y1, x2, y2] in full-frame coordinates.

        Returns list of dicts:
            {class_id, class_name, bbox (full-frame coords), conf}
        """
        if not self._available:
            return []

        x1, y1, x2, y2 = roi

        # ── Expand ROI upward to capture rider's head (above motorcycle) ──────
        h, w = frame.shape[:2]
        roi_height = y2 - y1
        # Expand upward by 60% of motorcycle height to capture head/helmet
        expand_up = int(roi_height * 0.6)
        # Also expand slightly left/right for better coverage
        expand_side = int((x2 - x1) * 0.1)

        x1_exp = max(0, x1 - expand_side)
        y1_exp = max(0, y1 - expand_up)
        x2_exp = min(w, x2 + expand_side)
        y2_exp = min(h, y2)

        if x2_exp <= x1_exp or y2_exp <= y1_exp:
            return []

        crop = frame[y1_exp:y2_exp, x1_exp:x2_exp]

        # Skip tiny crops that are too small for detection
        if crop.shape[0] < 20 or crop.shape[1] < 20:
            return []

        try:
            results = self.model(crop, conf=self.conf, verbose=False)[0]
        except Exception as e:
            print(f"[WARN] Helmet detection error: {e}")
            return []

        detections = []

        # Handle both object detection and segmentation models safely
        boxes = results.boxes if results.boxes is not None else []

        for box in boxes:
            cls_id = int(box.cls[0])
            bx1, by1, bx2, by2 = map(int, box.xyxy[0].tolist())
            conf   = float(box.conf[0])

            # Convert crop coordinates back to full-frame coordinates
            full_x1 = x1_exp + bx1
            full_y1 = y1_exp + by1
            full_x2 = x1_exp + bx2
            full_y2 = y1_exp + by2

            class_name = self._class_names.get(cls_id, f"class_{cls_id}")

            detections.append({
                "class_id":   cls_id,
                "class_name": class_name,
                "bbox":       [full_x1, full_y1, full_x2, full_y2],
                "conf":       conf,
            })

        return detections
