import os
from types import SimpleNamespace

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


class _FakeTensor:
    def __init__(self, data):
        self._data = data

    def tolist(self):
        return self._data

    def int(self):
        return self


class _FakeModel:
    def __init__(self, xyxy=None, ids=None, conf=None):
        boxes = SimpleNamespace(
            xyxy=_FakeTensor(xyxy or []),
            id=_FakeTensor(ids) if ids is not None else None,
            conf=_FakeTensor(conf or []),
        )
        self._result = SimpleNamespace(boxes=boxes)

    def track(self, frame, **kwargs):
        return [self._result]


def test_no_confirmed_tracks_returns_empty():
    # ByteTrack은 첫 프레임들에서 boxes.id=None을 줌 — 빈 리스트로 처리돼야 함
    d = PersonDetector(every_n=1)
    d._model = _FakeModel(xyxy=[[0, 0, 10, 20]], ids=None, conf=[0.9])
    assert d.process(FRAME) == []


def test_xyxy_converted_to_xywh_rect():
    d = PersonDetector(every_n=1)
    d._model = _FakeModel(xyxy=[[100.0, 50.0, 220.0, 330.0]], ids=[7], conf=[0.8])
    out = d.process(FRAME)
    assert out == [Detection(track_id=7,
                             rect=Rect(100.0, 50.0, 120.0, 280.0), conf=0.8)]


@pytest.mark.skipif(not os.environ.get("TRACKINCAM_IT"),
                    reason="통합 테스트: TRACKINCAM_IT=1 로 실행 (YOLO 모델 다운로드)")
def test_real_yolo_smoke():
    d = PersonDetector(every_n=1)
    out = d.process(FRAME)  # 빈 화면 → 사람 0명이어도 예외 없이 리스트 반환
    assert isinstance(out, list)
