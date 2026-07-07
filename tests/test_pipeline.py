import time
from types import SimpleNamespace

import numpy as np

from trackincam.capture.latest import LatestFrame
from trackincam.framing.engine import FramingEngine, FramingParams
from trackincam.framing.geometry import Rect
from trackincam.pipeline import Pipeline, crop_frame
from trackincam.tracking.detector import PersonDetector
from trackincam.tracking.tracker import TargetTracker

W, H = 640, 480


def make_pipeline(on_result, backend=None):
    source = SimpleNamespace(latest=LatestFrame())
    backend = backend or (lambda f: [])  # 기본: 사람 없음 → 와이드 유지
    return Pipeline(
        source=source,
        detector=PersonDetector(every_n=1, backend=backend),
        tracker=TargetTracker(),
        engine=FramingEngine(FramingParams()),
        out_width=320, out_height=180,
        on_result=on_result,
    ), source


def test_crop_frame_resizes_to_output():
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    out = crop_frame(frame, Rect(100, 100, 320, 180), (320, 180))
    assert out.shape == (180, 320, 3)


def test_crop_frame_handles_tiny_rect():
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    out = crop_frame(frame, Rect(0, 0, 0.4, 0.4), (320, 180))  # 1px 미만
    assert out.shape == (180, 320, 3)  # 예외 없이 처리


def test_pipeline_processes_frames_end_to_end():
    results = []
    p, source = make_pipeline(lambda payload: results.append(payload))
    p.start()
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    for _ in range(5):
        source.latest.put(frame)
        time.sleep(0.03)
    p.stop()
    assert results
    payload = results[-1]
    assert payload.out_frame.shape == (180, 320, 3)
    assert payload.crop_rect.w > 0


def test_manual_mode_uses_manual_rect():
    results = []
    p, source = make_pipeline(lambda payload: results.append(payload))
    p.start()
    source.latest.put(np.zeros((H, W, 3), dtype=np.uint8))
    time.sleep(0.05)
    p.enter_manual()
    p.manual.pan(50, 30)
    manual_rect = p.manual.rect
    source.latest.put(np.zeros((H, W, 3), dtype=np.uint8))
    time.sleep(0.05)
    p.stop()
    assert results[-1].crop_rect == manual_rect


def test_worker_exception_stops_pipeline_and_reports():
    # 감지기 예외(예: 모델 다운로드 실패)가 스레드를 조용히 죽이면 안 됨
    errors = []

    def broken_backend(frame):
        raise RuntimeError("모델 로드 실패")

    p, source = make_pipeline(lambda payload: None, backend=broken_backend)
    p.on_pipeline_error = lambda msg: errors.append(msg)
    p.start()
    source.latest.put(np.zeros((H, W, 3), dtype=np.uint8))
    time.sleep(0.2)
    assert errors and "모델 로드 실패" in errors[0]
    assert not p.is_alive()  # 루프는 멈추되 조용히 죽지 않음
    p.stop()


def test_sink_swap_returns_old_sink():
    p, _ = make_pipeline(lambda payload: None)

    class FakeSink:
        pass

    a, b = FakeSink(), FakeSink()
    assert p.set_recorder(a) is None
    assert p.set_recorder(b) is a
    assert p.set_recorder(None) is b
    assert p.set_virtualcam(a) is None
    assert p.set_virtualcam(None) is a
