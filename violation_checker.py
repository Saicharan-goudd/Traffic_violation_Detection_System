# violation_checker.py - Core violation detection logic

import time
import config


class ViolationChecker:
    """
    Stateful checker that records which (track_id, violation_type) pairs have
    already been logged so duplicates are suppressed across frames.
    """

    def __init__(self):
        # key: (track_id, violation_type) → True (already recorded)
        self._logged: dict[tuple, bool] = {}

    # ─── Public API ───────────────────────────────────────────────────────────

    def check_red_light_jump(
        self,
        track: dict,
        traffic_light_state: str,
    ) -> dict | None:
        """
        A vehicle crosses the stop line while the light is RED.
        We use the bottom-centre of the bounding box as the vehicle nose.
        """
        if traffic_light_state != "RED":
            return None
        if track["class_id"] not in config.VEHICLE_CLASS_IDS:
            return None

        x1, y1, x2, y2 = track["bbox"]
        vehicle_nose_y  = y2   # bottom edge of vehicle

        if vehicle_nose_y >= config.STOP_LINE_Y:
            return self._make_violation(track["track_id"], "Red_Light_Jump")
        return None

    def check_helmet_violation(
        self,
        moto_track: dict,
        helmet_detections: list[dict],
    ) -> dict | None:
        """
        Detect helmet violation for a motorcycle rider.

        Your model classes:
            Class 0 = "With Helmet"    → safe
            Class 1 = "Without Helmet" → VIOLATION

        Logic:
        - If model detects "Without Helmet" (class 1) → definite violation
        - If model detects ONLY "With Helmet" (class 0) → safe, no violation
        - If model detects NOTHING on the ROI → assume no helmet (violation)
          because the motorcycle was detected but no helmet was found
        """
        if not helmet_detections:
            # No detections at all in the ROI → rider found but no helmet visible
            # This is a conservative approach: flag as violation
            return self._make_violation(moto_track["track_id"], "Helmet_Violation")

        # Check if any detection is "Without Helmet" (class 1)
        has_no_helmet = any(
            d["class_id"] == config.NO_HELMET_CLASS_ID
            for d in helmet_detections
        )

        # Check if any detection is "With Helmet" (class 0)
        has_helmet = any(
            d["class_id"] == config.HELMET_CLASS_ID
            for d in helmet_detections
        )

        if has_no_helmet:
            # Explicit "Without Helmet" detection → clear violation
            return self._make_violation(moto_track["track_id"], "Helmet_Violation")

        if has_helmet and not has_no_helmet:
            # Clearly wearing a helmet → safe, no violation
            return None

        return None

    def check_triple_riding(
        self,
        moto_track: dict,
        person_tracks: list[dict],
    ) -> dict | None:
        """
        Count persons whose bounding-box centre falls inside the motorcycle bbox.
        If >= TRIPLE_RIDING_THRESHOLD persons → violation.
        """
        mx1, my1, mx2, my2 = moto_track["bbox"]
        count = 0
        for p in person_tracks:
            px1, py1, px2, py2 = p["bbox"]
            cx = (px1 + px2) // 2
            cy = (py1 + py2) // 2
            if mx1 <= cx <= mx2 and my1 <= cy <= my2:
                count += 1

        if count >= config.TRIPLE_RIDING_THRESHOLD:
            return self._make_violation(moto_track["track_id"], "Triple_Riding")
        return None

    def already_logged(self, track_id: int, violation_type: str) -> bool:
        return self._logged.get((track_id, violation_type), False)

    # ─── Internals ────────────────────────────────────────────────────────────

    def _make_violation(self, track_id: int, violation_type: str) -> dict | None:
        key = (track_id, violation_type)
        if self._logged.get(key):
            return None    # already saved → skip duplicate
        self._logged[key] = True
        return {
            "track_id":       track_id,
            "violation_type": violation_type,
            "timestamp":      time.strftime("%Y-%m-%d %H:%M:%S"),
        }
