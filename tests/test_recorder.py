import cv2
import numpy as np
import pytest

from trackincam.output.recorder import Recorder
from trackincam.output.virtualcam import VirtualCamError, VirtualCamOutput

W, H = 320, 240


def test_records_playable_mp4(tmp_path):
    path = tmp_path / "out.mp4"
    rec = Recorder(path, W, H, fps=30)
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    for _ in range(10):
        rec.write(frame)
    rec.close()

    assert path.exists() and path.stat().st_size > 0
    cap = cv2.VideoCapture(str(path))
    ok, first = cap.read()
    cap.release()
    assert ok and first.shape == (H, W, 3)


def test_write_resizes_mismatched_frame(tmp_path):
    rec = Recorder(tmp_path / "out.mp4", W, H, fps=30)
    big = np.zeros((H * 2, W * 2, 3), dtype=np.uint8)
    rec.write(big)  # 예외 없이 리사이즈해서 기록
    rec.close()
    assert (tmp_path / "out.mp4").stat().st_size > 0


def test_unwritable_path_raises(tmp_path):
    with pytest.raises(IOError):
        Recorder(tmp_path / "없는폴더" / "out.mp4", W, H, fps=30)


def test_virtualcam_error_includes_obs_guidance():
    def broken_factory(**kw):
        raise RuntimeError("backend not found")

    with pytest.raises(VirtualCamError, match="OBS"):
        VirtualCamOutput(W, H, fps=30, camera_factory=broken_factory)


def test_virtualcam_sends_frames_via_factory():
    sent = []

    class FakeCam:
        def send(self, frame):
            sent.append(frame)

        def close(self):
            pass

    cam = VirtualCamOutput(W, H, fps=30, camera_factory=lambda **kw: FakeCam())
    cam.send(np.zeros((H, W, 3), dtype=np.uint8))
    cam.close()
    assert len(sent) == 1
    assert sent[0].shape == (H, W, 3)
