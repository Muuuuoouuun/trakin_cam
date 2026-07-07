"""스레드 간 최신 프레임 1장만 전달하는 슬롯 (지연 누적 방지)."""
import threading

import numpy as np


class LatestFrame:
    def __init__(self):
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._seq = 0

    def put(self, frame: np.ndarray) -> None:
        with self._cond:
            self._frame = frame
            self._seq += 1
            self._cond.notify_all()

    def get(self, last_seq: int = -1,
            timeout: float = 1.0) -> tuple[np.ndarray | None, int]:
        """last_seq 이후의 새 프레임을 기다려 (frame, seq) 반환. 없으면 (None, last_seq)."""
        with self._cond:
            if self._seq == last_seq or self._frame is None:
                # 새 프레임이 없으면 반드시 대기 — 빈 슬롯에서 즉시 반환하면
                # 소비자 루프가 CPU를 태우는 바쁜 대기가 됨
                self._cond.wait(timeout)
            if self._seq == last_seq or self._frame is None:
                return None, last_seq
            return self._frame, self._seq
