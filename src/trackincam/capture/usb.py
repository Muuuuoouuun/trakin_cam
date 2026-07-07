"""USB/내장 카메라 캡처. 전용 스레드로 읽어 LatestFrame에 유지."""
import platform
import threading

import cv2

from trackincam.capture.latest import LatestFrame


def _default_backend() -> int:
    system = platform.system()
    if system == "Darwin":
        return cv2.CAP_AVFOUNDATION
    if system == "Windows":
        return cv2.CAP_DSHOW
    return cv2.CAP_ANY


def list_devices(max_probe: int = 8) -> list[int]:
    """열리는 카메라 인덱스 목록. v1은 인덱스만 (이름 조회는 OS별 편차가 커서 제외)."""
    found = []
    for i in range(max_probe):
        cap = cv2.VideoCapture(i, _default_backend())
        if cap.isOpened():
            found.append(i)
        cap.release()
    return found


class UsbCamera:
    def __init__(self, index: int, width: int | None = None,
                 height: int | None = None, fps: int | None = None):
        self.index = index
        self.width, self.height, self.fps = width, height, fps
        self.latest = LatestFrame()
        self.status = "대기"
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        # cap.read() 블로킹 시 join이 타임아웃될 수 있음 — 카메라 교체는 항상
        # 새 객체를 만들므로(낡은 스레드의 put은 죽은 슬롯으로 감) 안전.
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def detach(self) -> None:
        """join 없이 정지 — GUI 스레드에서 호출해도 블로킹 없음.
        데몬 스레드는 현재 read()가 끝나면 종료 (교체 시 새 객체를 쓰므로 안전)."""
        self._running = False

    def _run(self) -> None:
        cap = cv2.VideoCapture(self.index, _default_backend())
        if self.width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if self.fps:
            cap.set(cv2.CAP_PROP_FPS, self.fps)
        if not cap.isOpened():
            self.status = "카메라를 열 수 없음"
            return
        self.status = "연결됨"
        while self._running:
            ok, frame = cap.read()
            if not ok:
                self.status = "카메라 연결 끊김"
                break
            self.latest.put(frame)
        cap.release()
