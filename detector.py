import cv2
import json
import numpy as np
from ultralytics import YOLO


class ParkingDetector:
    def __init__(
        self,
        model_path="yolov8n.pt",
        slots_path="data/slots.json",
        conf=0.25,
        slots=None,
    ):
        self.model = YOLO(model_path)
        self.conf = conf

        # COCO vehicle class IDs: 2=car, 3=motorcycle, 5=bus, 7=truck
        self.vehicle_class_ids = {2, 3, 5, 7}

        if slots is None:
            with open(slots_path, "r") as f:
                raw_slots = json.load(f)
        else:
            raw_slots = slots
        self.slots = [np.array(poly, dtype=np.int32) for poly in raw_slots]
        print(f"Loaded {len(self.slots)} parking slots")

    def process_frame(self, frame):
        results = self.model(frame, conf=self.conf, verbose=False)[0]

        # Collect center points of all detected vehicles
        car_centers = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id in self.vehicle_class_ids:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                car_centers.append((cx, cy))

        empty_count = 0
        occupied_count = 0

        for poly in self.slots:
            occupied = any(
                cv2.pointPolygonTest(poly, (cx, cy), False) >= 0
                for (cx, cy) in car_centers
            )

            if occupied:
                # Red dot at center of occupied parking bay
                px, py = poly.mean(axis=0).astype(int)
                cv2.circle(frame, (px, py), 6, (0, 0, 255), -1)
                occupied_count += 1
            else:
                # Green outline for empty parking bay
                cv2.polylines(frame, [poly], isClosed=True, color=(0, 255, 0), thickness=2)
                empty_count += 1

        # Top-left status banner
        banner_text = f"Empty: {empty_count} | Cars: {occupied_count}"
        cv2.rectangle(frame, (10, 10), (360, 55), (0, 0, 0), -1)
        cv2.putText(
            frame,
            banner_text,
            (20, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
        )

        return frame, empty_count, occupied_count