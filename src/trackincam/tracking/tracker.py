"""감지 결과에서 추적 대상을 선택하고 ID를 유지한다."""
from trackincam.framing.geometry import Rect
from trackincam.tracking.types import Detection


class TargetTracker:
    """update()는 워커 스레드, select_at()은 GUI 스레드에서 호출됨 — 참조 재바인딩만 하므로 락 불필요, 최대 1프레임 지연만 발생."""

    def __init__(self, grace_updates: int = 15):
        # grace_updates: 대상 미검출을 몇 번까지 '잠깐 가림'으로 볼지 (30fps 기준 0.5초)
        self.grace_updates = grace_updates
        self.selected_id: int | None = None
        self._last_rect: Rect | None = None
        self._miss_count = 0
        self._detections: list[Detection] = []
        self._pinned = False  # True = 사용자가 클릭으로 직접 고정

    @property
    def is_lost(self) -> bool:
        # _miss_count는 대상이 선택된 뒤에만 증가하므로 selected_id 검사 불필요
        # (자동 선택 잠금 해제로 selected_id가 None이 돼도 lost 상태는 유지)
        return self._miss_count > self.grace_updates

    @property
    def detections(self) -> list[Detection]:
        return list(self._detections)

    def update(self, detections: list[Detection]) -> Rect | None:
        """매 프레임 호출. 추적 대상의 bbox 또는 None(소실)을 반환."""
        self._detections = detections

        if self.selected_id is None:
            if not detections:
                return None
            biggest = max(detections, key=lambda d: (d.rect.w * d.rect.h, d.track_id))
            self.selected_id = biggest.track_id
            self._pinned = False

        for d in detections:
            if d.track_id == self.selected_id:
                self._last_rect = d.rect
                self._miss_count = 0
                return d.rect

        self._miss_count += 1
        if self._miss_count <= self.grace_updates and self._last_rect is not None:
            return self._last_rect  # 잠깐 가림: 마지막 위치 유지
        if not self._pinned:
            # ByteTrack은 재등장 시 새 id를 주므로, 자동 선택 대상은 잠금을 풀어
            # 다음 감지에서 가장 큰 사람을 다시 잡는다. 고정 대상은 사용자가 재클릭.
            self.selected_id = None
        return None  # 소실 → FramingEngine의 hold/와이드 정책이 처리

    def select_at(self, px: float, py: float) -> int | None:
        """프리뷰 클릭 좌표(원본 프레임 기준)로 대상 선택."""
        hits = [d for d in self._detections if d.rect.contains(px, py)]
        if not hits:
            return None
        best = min(hits, key=lambda d: (d.rect.w * d.rect.h, d.track_id))
        self.selected_id = best.track_id
        self._last_rect = best.rect
        self._miss_count = 0
        self._pinned = True
        return best.track_id
