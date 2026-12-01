# tracker.py - DeepSORT tracking wrapper

import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort
import config


class ObjectTracker:
    """
    Wraps deep_sort_realtime.DeepSort.
    Provides a clean interface: feed raw detections, get back tracks with IDs.
    """

    def __init__(self):
        self.tracker = DeepSort(
            max_cosine_distance=config.MAX_COSINE_DISTANCE,
            nn_budget=config.NN_BUDGET,
            max_iou_distance=config.MAX_IOU_DISTANCE,
            max_age=config.MAX_AGE,
            n_init=config.N_INIT,
        )

    def update(self, detections: list[dict], frame: np.ndarray) -> list[dict]:
        """
        detections: list of {class_id, class_name, bbox:[x1,y1,x2,y2], conf}
        Returns:    list of {track_id, class_id, class_name, bbox:[x1,y1,x2,y2]}
        """
        if not detections:
            self.tracker.update_tracks([], frame=frame)
            return []

        # deep_sort_realtime expects: list of ([left, top, w, h], conf, class_name)
        raw = []
        meta = []   # parallel list to recover class info after tracking
        for d in detections:
            x1, y1, x2, y2 = d["bbox"]
            w, h = x2 - x1, y2 - y1
            raw.append(([x1, y1, w, h], d["conf"], str(d["class_id"])))
            meta.append(d)

        tracks = self.tracker.update_tracks(raw, frame=frame)

        results = []
        for track in tracks:
            if not track.is_confirmed():
                continue
            track_id = track.track_id
            ltrb     = track.to_ltrb()
            x1, y1, x2, y2 = map(int, ltrb)

            # Recover class from det_class stored by deep_sort_realtime
            try:
                cls_id = int(track.det_class)
            except Exception:
                cls_id = -1

            # Map class_id back to a name using the same names table
            class_name = _class_id_to_name(cls_id)

            results.append({
                "track_id":   track_id,
                "class_id":   cls_id,
                "class_name": class_name,
                "bbox":       [x1, y1, x2, y2],
            })
        return results


# ─── Helpers ──────────────────────────────────────────────────────────────────

_COCO_NAMES = {
    0: "person",  1: "bicycle", 2: "car",
    3: "motorcycle", 5: "bus",  7: "truck",
}

def _class_id_to_name(cls_id: int) -> str:
    return _COCO_NAMES.get(cls_id, f"class_{cls_id}")