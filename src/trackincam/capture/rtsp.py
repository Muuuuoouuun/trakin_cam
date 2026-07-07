"""RTSP 네트워크 카메라 캡처. 읽기 실패 누적 시 백오프 후 자동 재연결."""
import threading
import time

import cv2

from trackincam.capture.latest import LatestFrame


class RtspCamera:
    def __init__(self, url: str, cap_factory=None,
                 max_failures: int = 30, backoff_sec: float = 2.0):
        self.url = url
        self._cap_factory = cap_factory or (lambda u: cv2.VideoCapture(u))
        self.max_failures = max_failures
        self.backoff_sec = backoff_sec
        self.latest = LatestFrame()
        self.status = "대기"
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _run(self) -> None:
        while self._running:
            cap = self._cap_factory(self.url)
            if not cap.isOpened():
                self.status = "연결 실패 — 재시도 중"
                cap.release()
                time.sleep(self.backoff_sec)
                continue
            self.status = "연결됨"
            failures = 0
            while self._running:
                ok, frame = cap.read()
                if not ok:
                    failures += 1
                    if failures > self.max_failures:
                        break  # 재연결
                    continue
                failures = 0
                self.latest.put(frame)
            cap.release()
            if self._running:
                self.status = "끊김 — 재연결 중"
                time.sleep(self.backoff_sec)
