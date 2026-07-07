import os

import numpy as np
import pytest

from trackincam.framing.geometry import Rect
from trackincam.tracking.detector import PersonDetector
from trackincam.tracking.types import Detection

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


def test_backend_called_only_every_n_frames():
    calls = []

    def fake_backend(frame):
        calls.append(1)
        return [Detection(track_id=1, rect=Rect(0, 0, 10, 20), conf=0.9)]

    d = PersonDetector(every_n=3, backend=fake_backend)
    for _ in range(9):
        d.process(FRAME)
    assert len(calls) == 3  # 9프레임 / every_n=3


def test_between_detections_returns_last_result():
    results = [
        [Detection(track_id=1, rect=Rect(0, 0, 10, 20), conf=0.9)],
        [Detection(track_id=1, rect=Rect(50, 0, 10, 20), conf=0.9)],
    ]
    it = iter(results)

    def fake_backend(frame):
        return next(it)

    d = PersonDetector(every_n=2, backend=fake_backend)
    first = d.process(FRAME)   # 감지 1회차
    second = d.process(FRAME)  # 재사용
    third = d.process(FRAME)   # 감지 2회차
    assert first == results[0]
    assert second == results[0]
    assert third == results[1]


@pytest.mark.skipif(not os.environ.get("TRACKINCAM_IT"),
                    reason="통합 테스트: TRACKINCAM_IT=1 로 실행 (YOLO 모델 다운로드)")
def test_real_yolo_smoke():
    d = PersonDetector(every_n=1)
    out = d.process(FRAME)  # 빈 화면 → 사람 0명이어도 예외 없이 리스트 반환
    assert isinstance(out, list)
