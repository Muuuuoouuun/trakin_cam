"""크롭 사각형 스무딩: 데드존 + 지수평활(EMA)."""
from trackincam.framing.geometry import Rect, clamp_rect


class Smoother:
    def __init__(self, alpha: float = 0.2, dead_zone: float = 0.02):
        self.alpha = alpha          # 0~1, 클수록 빨리 따라감 ("따라가는 속도")
        self.dead_zone = dead_zone  # 프레임 너비 대비 비율
        self._current: Rect | None = None
        self._target: Rect | None = None

    def reset(self) -> None:
        self._current = None
        self._target = None

    def snap_to(self, rect: Rect) -> None:
        """수동 PTZ 해제 등에서 현재 상태를 강제로 맞출 때 사용."""
        self._current = rect
        self._target = rect

    def update(self, desired: Rect, frame_w: float, frame_h: float) -> Rect:
        cur = self._current
        if cur is None:
            self._current = desired
            self._target = desired
            return desired

        # 데드존: 추적 중인 목표(target)와 비교해 잡음성 미세 변화만 걸러낸다.
        # cur(EMA 상태)와 비교하면 목표에 수렴할수록 프레임당 이동량이 줄어들어
        # 데드존 이내로 떨어지는 순간 영영 멈춰버리므로 target 기준으로 판단한다.
        dz = self.dead_zone * frame_w
        target = self._target
        moved = max(abs(desired.cx - target.cx), abs(desired.cy - target.cy))
        resized = max(abs(desired.w - target.w), abs(desired.h - target.h))
        if moved >= dz or resized >= dz:
            self._target = desired
            target = desired

        a = self.alpha
        nx = cur.x + a * (target.x - cur.x)
        ny = cur.y + a * (target.y - cur.y)
        nw = cur.w + a * (target.w - cur.w)
        nh = cur.h + a * (target.h - cur.h)
        self._current = clamp_rect(nx, ny, nw, nh, frame_w, frame_h)
        return self._current
