# report_generator.py - CSV report + evidence image management

import csv
import os
import cv2
import config


CSV_HEADERS = ["Vehicle_ID", "Violation_Type", "Timestamp", "Saved_Image_Path"]


class ReportGenerator:

    def __init__(self):
        os.makedirs(config.VIOLATIONS_DIR, exist_ok=True)
        self._init_csv()

    # ─── Public API ───────────────────────────────────────────────────────────

    def save_evidence(
        self,
        frame,
        violation: dict,
        frame_number: int,
    ) -> str:
        """Crops & saves an evidence image; appends a row to the CSV."""
        img_path = self._save_image(frame, violation, frame_number)
        self._append_csv_row(violation, img_path)
        return img_path

    # ─── Internals ────────────────────────────────────────────────────────────

    def _init_csv(self):
        if not os.path.exists(config.REPORT_CSV_PATH):
            with open(config.REPORT_CSV_PATH, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
                writer.writeheader()

    def _save_image(self, frame, violation: dict, frame_number: int) -> str:
        vid   = violation["track_id"]
        vtype = violation["violation_type"]
        ts    = violation["timestamp"].replace(":", "-").replace(" ", "_")
        fname = f"{vtype}_ID{vid}_frame{frame_number}_{ts}.jpg"
        path  = os.path.join(config.VIOLATIONS_DIR, fname)
        cv2.imwrite(path, frame)
        return path

    def _append_csv_row(self, violation: dict, img_path: str):
        row = {
            "Vehicle_ID":     violation["track_id"],
            "Violation_Type": violation["violation_type"],
            "Timestamp":      violation["timestamp"],
            "Saved_Image_Path": img_path,
        }
        with open(config.REPORT_CSV_PATH, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
            writer.writerow(row)