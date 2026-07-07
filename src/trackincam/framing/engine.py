"""자동 프레이밍 엔진: 크롭 계산 + 스무딩 + 대상 소실 정책."""
from dataclasses import dataclass

from trackincam.framing.geometry import (Rect, crop_for_target,
                                          full_frame_rect, is_degenerate)
from trackincam.framing.smoothing import Smoother


@dataclass
class FramingParams:
    """GUI 슬라이더와 1:1 대응. 값 변경은 다음 update부터 반영."""
    aspect: float = 16 / 9
    margin: float = 1.5      # 줌 여백
    alpha: float = 0.2       # 따라가는 속도
    dead_zone: float = 0.02  # 떨림 무시 범위
    offset_x: float = 0.0    # 좌우 오프셋
    offset_y: float = 0.0    # 상하 오프셋


class FramingEngine:
    def __init__(self, params: FramingParams,
                 hold_sec: float = 2.0, wide_alpha: float = 0.05):
        self.params = params
        self.hold_sec = hold_sec      # 소실 후 현 위치 유지 시간
        self.wide_alpha = wide_alpha  # 와이드 복귀 속도 (느리게)
        self._smoother = Smoother(alpha=params.alpha, dead_zone=params.dead_zone)
        self._last_seen: float | None = None

    def snap_to(self, rect: Rect) -> None:
        """수동 PTZ 종료 시 현재 크롭을 이어받아 스무딩 시작점으로 삼는다."""
        self._smoother.snap_to(rect)

    def update(self, target: Rect | None, frame_w: float, frame_h: float,
               now: float) -> Rect:
        p = self.params
        self._smoother.alpha = p.alpha
        self._smoother.dead_zone = p.dead_zone

        if target is not None and is_degenerate(target):
            target = None  # 비정상 bbox는 소실로 취급 (홀드/와이드 정책 적용)

        if target is not None:
            self._last_seen = now
            desired = crop_for_target(target, frame_w, frame_h, p.aspect,
                                      p.margin, p.offset_x, p.offset_y)
            return self._smoother.update(desired, frame_w, frame_h)

        current = self._smoother.current
        if current is None:
            # 한 번도 대상을 본 적 없음 → 즉시 와이드
            wide = full_frame_rect(frame_w, frame_h, p.aspect)
            self._smoother.snap_to(wide)
            return wide

        if self._last_seen is not None and now - self._last_seen < self.hold_sec:
            return current  # hold: 자리 유지

        # hold 초과 → 느린 속도로 와이드 복귀 (데드존 없이)
        self._smoother.alpha = self.wide_alpha
        self._smoother.dead_zone = 0.0
        wide = full_frame_rect(frame_w, frame_h, p.aspect)
        return self._smoother.update(wide, frame_w, frame_h)
