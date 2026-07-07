"""YOLO 사람 감지 래퍼. every_n 프레임 간격 감지 + 결과 재사용."""
import numpy as np

from trackincam.framing.geometry import Rect
from trackincam.tracking.types import Detection

PERSON_CLASS = 0  # COCO 'person'


class PersonDetector:
    def __init__(self, model_name: str = "yolov8n.pt", every_n: int = 3,
                 backend=None):
        # backend: 테스트 주입용. frame -> list[Detection]
        self.model_name = model_name
        self.every_n = max(1, every_n)
        self._backend = backend
        self._model = None
        self._counter = 0
        self._last: list[Detection] = []

    def process(self, frame: np.ndarray) -> list[Detection]:
        if self._counter % self.every_n == 0:
            self._last = self._detect(frame)
        self._counter += 1
        return self._last

    def _detect(self, frame: np.ndarray) -> list[Detection]:
        if self._backend is not None:
            return self._backend(frame)
        if self._model is None:
            from ultralytics import YOLO  # 지연 로드 (import 비용 큼)
            self._model = YOLO(self.model_name)
        results = self._model.track(frame, persist=True,
                                    classes=[PERSON_CLASS], verbose=False,
                                    tracker="bytetrack.yaml")
        boxes = results[0].boxes
        if boxes is None or boxes.id is None:
            return []
        dets = []
        for xyxy, tid, conf in zip(boxes.xyxy.tolist(),
                                   boxes.id.int().tolist(),
                                   boxes.conf.tolist()):
            x1, y1, x2, y2 = xyxy
            dets.append(Detection(track_id=int(tid),
                                  rect=Rect(x1, y1, x2 - x1, y2 - y1),
                                  conf=float(conf)))
        return dets
