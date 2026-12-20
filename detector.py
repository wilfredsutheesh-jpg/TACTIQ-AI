
from ultralytics import YOLO
import cv2


class PlayerDetector:

    def __init__(self, model_path="yolov8n.pt"):
        self.model = YOLO(model_path)

    def detect(self, frame):

        results = self.model(
            frame,
            conf=0.35,
            classes=[0],
            verbose=False
        )

        detections = []

        for result in results:
            for box in result.boxes:

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                confidence = float(box.conf[0])

                detections.append({
                    "bbox": (x1, y1, x2, y2),
                    "confidence": confidence
                })

        return detections

    def draw_detections(self, frame, detections):

        for index, detection in enumerate(detections):

            x1, y1, x2, y2 = detection["bbox"]

            # Bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )

            # Player number
            label = f"PLAYER {index + 1}"

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.0
            thickness = 3

            (w, h), baseline = cv2.getTextSize(
                label, font, font_scale, thickness
            )

            label_y = max(y1, h + 15)

            # Label background
            cv2.rectangle(
                frame,
                (x1, label_y - h - 12),
                (x1 + w + 12, label_y + 5),
                (0, 255, 0),
                -1
            )

            # Label text
            cv2.putText(
                frame,
                label,
                (x1 + 6, label_y),
                font,
                font_scale,
                (0, 0, 0),
                thickness
            )

        return frame

    def detect_frame(self, frame):

        detections = self.detect(frame)

        annotated_frame = self.draw_detections(
            frame.copy(),
            detections
        )

        return annotated_frame
