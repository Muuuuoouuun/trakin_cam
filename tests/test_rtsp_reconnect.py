import time

import numpy as np

from trackincam.capture.rtsp import RtspCamera


class FakeCap:
    """스크립트된 read() 결과를 돌려주는 가짜 VideoCapture."""

    def __init__(self, results):
        self._results = list(results)
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        if self._results:
            ok = self._results.pop(0)
        else:
            ok = True
        frame = np.zeros((4, 4, 3), dtype=np.uint8) if ok else None
        return ok, frame

    def release(self):
        self.released = True


def test_reconnects_after_read_failures():
    caps = []

    def factory(url):
        # 첫 연결은 계속 실패, 두 번째 연결은 정상
        cap = FakeCap([False] * 10 if not caps else [True] * 100)
        caps.append(cap)
        return cap

    cam = RtspCamera("rtsp://fake", cap_factory=factory,
                     max_failures=3, backoff_sec=0.01)
    cam.start()
    time.sleep(0.5)
    cam.stop()
    assert len(caps) >= 2          # 재연결이 일어남
    assert caps[0].released        # 실패한 연결은 해제됨
    frame, seq = cam.latest.get(last_seq=-1, timeout=0.1)
    assert frame is not None       # 재연결 후 프레임 수신
