"""수동 PTZ: 사용자 입력(드래그/휠)으로 크롭 사각형 직접 제어."""
import math

from trackincam.framing.geometry import Rect, clamp_rect


class ManualPtz:
    MIN_W = 160.0  # 이보다 작게 줌인 불가 (화질 붕괴 방지)

    def __init__(self, rect: Rect, frame_w: float, frame_h: float):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self._rect = clamp_rect(rect.x, rect.y, rect.w, rect.h, frame_w, frame_h)

    @property
    def rect(self) -> Rect:
        return self._rect

    def pan(self, dx: float, dy: float) -> Rect:
        r = self._rect
        self._rect = clamp_rect(r.x + dx, r.y + dy, r.w, r.h,
                                self.frame_w, self.frame_h)
        return self._rect

    def zoom(self, factor: float,
             anchor_x: float | None = None,
             anchor_y: float | None = None) -> Rect:
        """factor > 1 = 확대(크롭 축소), factor < 1 = 축소(와이드)."""
        if factor <= 0 or not math.isfinite(factor):
            return self._rect  # GUI 스레드에서 호출되므로 예외 대신 무시
        r = self._rect
        aspect = r.w / r.h
        new_w = r.w / factor
        new_w = max(self.MIN_W, min(new_w, self.frame_w, self.frame_h * aspect))
        new_h = new_w / aspect

        if anchor_x is None or anchor_y is None:
            anchor_x, anchor_y = r.cx, r.cy
        rel_x = (anchor_x - r.x) / r.w
        rel_y = (anchor_y - r.y) / r.h
        new_x = anchor_x - rel_x * new_w
        new_y = anchor_y - rel_y * new_h
        self._rect = clamp_rect(new_x, new_y, new_w, new_h,
                                self.frame_w, self.frame_h)
        return self._rect
