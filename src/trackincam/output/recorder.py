"""mp4 녹화. 코덱 실패 시 대체 코덱 자동 선택."""
from pathlib import Path

import cv2
import numpy as np

CODECS = ("avc1", "mp4v")  # H.264 우선, 실패 시 MPEG-4


class Recorder:
    def __init__(self, path: Path | str, width: int, height: int, fps: int):
        self.path = Path(path)
        self.width, self.height = width, height
        self._writer = None
        for codec in CODECS:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(str(self.path), fourcc, fps,
                                     (width, height))
            if writer.isOpened():
                self._writer = writer
                break
            writer.release()
        if self._writer is None:
            raise IOError(f"녹화 파일을 열 수 없음: {self.path}")

    def write(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        if (w, h) != (self.width, self.height):
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height))
        self._writer.write(frame_bgr)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
