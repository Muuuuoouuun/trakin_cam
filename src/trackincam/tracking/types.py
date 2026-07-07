from dataclasses import dataclass

from trackincam.framing.geometry import Rect


@dataclass(frozen=True)
class Detection:
    track_id: int
    rect: Rect
    conf: float = 1.0
