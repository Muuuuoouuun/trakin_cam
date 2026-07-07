"""처리 스레드: 캡처 → 감지 → 추적 → 프레이밍 → 크롭 → 출력."""
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from trackincam.framing.engine import FramingEngine
from trackincam.framing.geometry import Rect, full_frame_rect
from trackincam.framing.manual import ManualPtz
from trackincam.tracking.detector import PersonDetector
from trackincam.tracking.tracker import TargetTracker
from trackincam.tracking.types import Detection


def crop_frame(frame: np.ndarray, rect: Rect,
               out_size: tuple[int, int]) -> np.ndarray:
    """크롭 사각형 영역을 잘라 출력 크기로 리사이즈."""
    fh, fw = frame.shape[:2]
    x = max(0, min(int(round(rect.x)), fw - 1))
    y = max(0, min(int(round(rect.y)), fh - 1))
    w = max(1, min(int(round(rect.w)), fw - x))
    h = max(1, min(int(round(rect.h)), fh - y))
    # 디지털 줌(업스케일)은 CUBIC이 선명, 축소는 AREA가 모아레 없이 깨끗
    interp = cv2.INTER_CUBIC if out_size[0] > w else cv2.INTER_AREA
    return cv2.resize(frame[y:y + h, x:x + w], out_size, interpolation=interp)


@dataclass
class PipelineResult:
    full_frame: np.ndarray
    detections: list[Detection]
    selected_id: int | None
    crop_rect: Rect
    out_frame: np.ndarray
    target_lost: bool


class Pipeline(threading.Thread):
    """on_result(PipelineResult)는 처리 스레드에서 호출된다.
    GUI는 Qt 시그널 브리지로 받을 것 (main_window 참고).

    sink(virtualcam/recorder) 교체는 반드시 set_virtualcam/set_recorder로 —
    내부 락으로 워커의 참조 읽기와 직렬화되고, 이전 sink를 반환하므로
    호출자는 '분리 후 close' 순서를 자연히 지키게 된다."""

    def __init__(self, source, detector: PersonDetector,
                 tracker: TargetTracker, engine: FramingEngine,
                 out_width: int, out_height: int, on_result):
        super().__init__(daemon=True)
        self.source = source
        self.detector = detector
        self.tracker = tracker
        self.engine = engine
        self.out_size = (out_width, out_height)
        self.on_result = on_result
        self.on_output_error = None    # (name, message) — sink 오류(회복 가능)
        self.on_pipeline_error = None  # (message) — 치명적 오류, 루프 정지
        self.tracking_enabled = True
        self.manual: ManualPtz | None = None
        self._virtualcam = None
        self._recorder = None
        self._lock = threading.Lock()
        self._running = False
        self._seq = -1
        self._frame_size: tuple[int, int] | None = None  # (w, h)
        self._last_crop: Rect | None = None    # 워커가 마지막으로 산출한 크롭
        self._pending_snap: Rect | None = None  # 수동 해제 시 워커가 적용할 스냅

    # --- sink 교체 (GUI 스레드에서 호출) ---

    def set_virtualcam(self, cam):
        """교체(None=분리)하고 이전 sink를 반환. 호출자가 반환값을 close할 것."""
        with self._lock:
            old, self._virtualcam = self._virtualcam, cam
        return old

    def set_recorder(self, rec):
        with self._lock:
            old, self._recorder = self._recorder, rec
        return old

    @property
    def recording(self) -> bool:
        with self._lock:
            return self._recorder is not None

    # --- 모드 전환 (GUI 스레드에서 호출) ---

    def enter_manual(self) -> None:
        # 엔진은 워커 스레드 전용 — 여기서는 마지막 크롭 캐시로만 시딩
        with self._lock:
            w, h = self._frame_size or (1280, 720)
            aspect = self.out_size[0] / self.out_size[1]
            start = self._last_crop or full_frame_rect(w, h, aspect)
            self.manual = ManualPtz(start, w, h)

    def exit_manual(self) -> None:
        # 부드러운 이어받기용 스냅은 워커가 다음 프레임에 적용 (엔진 접근 금지)
        with self._lock:
            if self.manual is not None:
                self._pending_snap = self.manual.rect
            self.manual = None

    def stop(self) -> None:
        self._running = False
        self.join(timeout=3.0)

    # --- 처리 루프 ---

    def start(self) -> None:
        self._running = True
        super().start()

    def run(self) -> None:
        while self._running:
            frame, seq = self.source.latest.get(self._seq, timeout=0.5)
            if frame is None:
                continue
            self._seq = seq
            try:
                self._process(frame)
            except Exception as e:
                # 치명적(모델 로드 실패 등): 조용히 죽지 말고 알리고 정지
                self._running = False
                if self.on_pipeline_error:
                    self.on_pipeline_error(str(e))
                return

    def _process(self, frame: np.ndarray) -> None:
        fh, fw = frame.shape[:2]
        self._frame_size = (fw, fh)

        detections = self.detector.process(frame)
        target = self.tracker.update(detections) \
            if self.tracking_enabled else None

        with self._lock:
            manual = self.manual
            pending_snap = self._pending_snap
            self._pending_snap = None
        if pending_snap is not None:
            self.engine.snap_to(pending_snap)  # 수동 → 자동 이어받기 (워커 전용)

        if manual is not None:
            crop = manual.rect
        elif self.tracking_enabled:
            crop = self.engine.update(target, fw, fh, time.monotonic())
        else:
            crop = full_frame_rect(fw, fh,
                                   self.out_size[0] / self.out_size[1])
        self._last_crop = crop

        out = crop_frame(frame, crop, self.out_size)
        self._send_outputs(out)
        self.on_result(PipelineResult(
            full_frame=frame, detections=detections,
            selected_id=self.tracker.selected_id,
            crop_rect=crop, out_frame=out,
            target_lost=self.tracker.is_lost))

    def _send_outputs(self, out: np.ndarray) -> None:
        with self._lock:
            vcam, rec = self._virtualcam, self._recorder
        for name, sink, call in (("가상 카메라", vcam,
                                  lambda: vcam.send(out)),
                                 ("녹화", rec, lambda: rec.write(out))):
            if sink is None:
                continue
            try:
                call()
            except Exception as e:
                # 고장난 출력은 분리 후 해제 (반복 예외 + 리소스 누수 방지).
                # 참고: 닫힌 VideoWriter의 write는 예외 없이 무시되므로
                # 녹화 경로에서는 이 분기가 안 탈 수 있음 (해롭지 않음).
                with self._lock:
                    # GUI가 그 사이 새 sink로 교체했을 수 있으니 동일할 때만 분리
                    if sink is self._virtualcam:
                        self._virtualcam = None
                    elif sink is self._recorder:
                        self._recorder = None
                try:
                    sink.close()
                except Exception:
                    pass
                if self.on_output_error:
                    self.on_output_error(name, str(e))
