"""크롭 사각형 계산 — 순수 함수만. 상태/스무딩 없음."""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    def contains(self, px: float, py: float) -> bool:
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h


def is_degenerate(rect: Rect) -> bool:
    """감지기가 낼 수 있는 비정상 bbox(0/음수 크기, NaN/inf) 여부."""
    return (not all(math.isfinite(v) for v in (rect.x, rect.y, rect.w, rect.h))
            or rect.w <= 0 or rect.h <= 0)


def clamp_rect(x: float, y: float, w: float, h: float,
               frame_w: float, frame_h: float) -> Rect:
    """크기를 프레임 이내로 줄이고(종횡비 유지) 위치를 경계 안으로 민다."""
    if w > frame_w or h > frame_h:
        s = min(frame_w / w, frame_h / h)
        cx, cy = x + w / 2, y + h / 2
        w, h = w * s, h * s
        x, y = cx - w / 2, cy - h / 2
    x = min(max(x, 0.0), frame_w - w)
    y = min(max(y, 0.0), frame_h - h)
    return Rect(x, y, w, h)


def crop_for_target(target: Rect, frame_w: float, frame_h: float,
                    aspect: float, margin: float,
                    offset_x: float, offset_y: float) -> Rect:
    """대상 bbox → 출력 종횡비의 크롭 사각형.

    margin: 대상 대비 크롭 배율 (1.0 = 꽉 참, 1.5 = 50% 여백)
    offset_x/y: 크롭 크기 대비 중심 이동 비율 (-0.5 ~ 0.5)

    비정상 bbox(0/음수 크기, NaN/inf)는 전체 프레임으로 폴백.
    """
    if is_degenerate(target):
        return full_frame_rect(frame_w, frame_h, aspect)
    w = target.w * margin
    h = target.h * margin
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    cx = target.cx + offset_x * w
    cy = target.cy + offset_y * h
    return clamp_rect(cx - w / 2, cy - h / 2, w, h, frame_w, frame_h)


def full_frame_rect(frame_w: float, frame_h: float, aspect: float) -> Rect:
    """프레임 안에 들어가는 최대 크기의 출력 종횡비 사각형 (중앙 배치)."""
    w, h = frame_w, frame_w / aspect
    if h > frame_h:
        h, w = frame_h, frame_h * aspect
    return Rect((frame_w - w) / 2, (frame_h - h) / 2, w, h)
