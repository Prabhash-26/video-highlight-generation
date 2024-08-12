"""
YOLOv5 Object Detector + Player Tracker
Author: Prabhash S

Real-time object detection and player tracking in sports footage.
"""

import torch
import numpy as np
import cv2
from typing import List


class YOLODetector:
    def __init__(self, model_name="yolov5", conf_threshold=0.4):
        self.conf_threshold = conf_threshold
        print("Loading YOLOv5...")
        try:
            self.model      = torch.hub.load("ultralytics/yolov5", "yolov5s",
                                             pretrained=True, verbose=False)
            self.model.conf = conf_threshold
            self.model.eval()
            print("YOLOv5 loaded.")
        except Exception as e:
            print(f"[WARNING] YOLOv5 unavailable: {e} — using mock.")
            self.model = None

    def detect_frame(self, frame: np.ndarray) -> List[dict]:
        if self.model is None:
            return [{"label": "person",      "confidence": 0.92,
                     "bbox": [100,50,300,400]},
                    {"label": "sports ball", "confidence": 0.87,
                     "bbox": [210,180,240,210]}]
        results = self.model(frame)
        return [{"label": self.model.names[int(cls)],
                 "confidence": round(conf, 3),
                 "bbox": [round(v,1) for v in box]}
                for *box, conf, cls in results.xyxy[0].tolist()
                if conf >= self.conf_threshold]

    def detect_in_window(self, video_path, start, end, sample_rate=5):
        if self.model is None:
            return ["person", "sports ball"]
        cap     = cv2.VideoCapture(video_path)
        fps     = cap.get(cv2.CAP_PROP_FPS)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
        classes = set()
        count   = 0
        while cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 < end:
            ret, frame = cap.read()
            if not ret:
                break
            if count % sample_rate == 0:
                for d in self.detect_frame(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)):
                    classes.add(d["label"])
            count += 1
        cap.release()
        return sorted(classes)


if __name__ == "__main__":
    detector = YOLODetector()
    frame    = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    print(f"Detections: {detector.detect_frame(frame)}")
