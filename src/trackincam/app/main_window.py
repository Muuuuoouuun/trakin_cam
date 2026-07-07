"""메인 창: 위젯 배선 + 파이프라인 수명 관리.

스레딩 계약 (리뷰에서 확정):
- PipelineResult는 큐드 시그널 인자로 싣지 않는다 — GUI가 멈추면 프레임이
  무한 적체된다. 1칸 최신 슬롯 + 인자 없는 wake 시그널만 사용.
- 워커 → GUI 시그널은 전부 명시적 QueuedConnection.
- list_devices()는 카메라를 실제로 여닫아 느리고 권한 팝업을 띄울 수 있다
  — 절대 GUI 스레드에서 호출 금지 (백그라운드 스레드 + 시그널).
- sink 교체는 pipeline.set_recorder/set_virtualcam만 사용, 반환된 이전
  sink를 분리 후 close (순서 중요).
- 엔진은 워커 전용 — GUI는 enter_manual/exit_manual만 호출.
"""
import datetime
import platform
import threading
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from trackincam.app.controls import ControlsPanel
from trackincam.app.preview import FrameView, PreviewWidget
from trackincam.capture.rtsp import RtspCamera
from trackincam.capture.usb import UsbCamera, list_devices
from trackincam.framing.engine import FramingEngine, FramingParams
from trackincam.output.recorder import Recorder
from trackincam.output.virtualcam import VirtualCamError, VirtualCamOutput
from trackincam.pipeline import Pipeline, PipelineResult
from trackincam.settings import AppSettings
from trackincam.tracking.detector import PersonDetector
from trackincam.tracking.tracker import TargetTracker


def default_save_dir() -> Path:
    name = "Movies" if platform.system() == "Darwin" else "Videos"
    d = Path.home() / name / "TrackinCam"
    d.mkdir(parents=True, exist_ok=True)
    return d


class ResultBridge(QtCore.QObject):
    """워커 → GUI 전달. 결과는 1칸 최신 슬롯, 시그널은 깨우기 전용."""

    wake = QtCore.Signal()
    pipeline_error = QtCore.Signal(str)
    output_error = QtCore.Signal(str, str)
    cameras_found = QtCore.Signal(list)

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self._result: PipelineResult | None = None
        self._wake_pending = False  # 처리 안 된 wake가 있으면 재발신 안 함

    def push(self, result: PipelineResult) -> None:
        """워커 스레드에서 호출 — 최신 결과만 유지, wake는 미처리 시 1회만."""
        with self._lock:
            self._result = result
            if self._wake_pending:
                return  # GUI 정지 중 이벤트 큐 적체 방지
            self._wake_pending = True
        self.wake.emit()

    def pop(self) -> PipelineResult | None:
        with self._lock:
            result, self._result = self._result, None
            self._wake_pending = False
        return result


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, settings: AppSettings):
        super().__init__()
        self.setWindowTitle("TrackinCam")
        self.settings = settings
        self.source = None
        self.pipeline: Pipeline | None = None

        # --- 레이아웃 ---
        self.preview = PreviewWidget()
        self.result_view = FrameView()
        left = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        left.setChildrenCollapsible(False)  # 폭 0 붕괴 방지 (리뷰 지적)
        left.addWidget(self.preview)
        left.addWidget(self.result_view)
        left.setStretchFactor(0, 3)
        left.setStretchFactor(1, 1)
        self.controls = ControlsPanel()
        self.controls.setFixedWidth(300)
        central = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        central.setChildrenCollapsible(False)
        central.addWidget(left)
        central.addWidget(self.controls)
        self.setCentralWidget(central)
        self.resize(1200, 700)

        # --- 브리지 (워커 → GUI, 전부 명시적 QueuedConnection) ---
        self.bridge = ResultBridge()
        self.bridge.wake.connect(self._on_wake, QtCore.Qt.QueuedConnection)
        self.bridge.pipeline_error.connect(self._on_pipeline_error,
                                           QtCore.Qt.QueuedConnection)
        self.bridge.output_error.connect(self._on_output_error,
                                         QtCore.Qt.QueuedConnection)
        self.bridge.cameras_found.connect(self._on_cameras_found,
                                          QtCore.Qt.QueuedConnection)

        # --- GUI 시그널 ---
        self.preview.clicked.connect(self._on_clicked)
        self.preview.dragged.connect(self._on_dragged)
        self.preview.zoomed.connect(self._on_zoomed)
        c = self.controls
        c.camera_selected.connect(self._connect_camera)
        c.refresh_requested.connect(self._refresh_cameras)
        c.tracking_toggled.connect(self._on_tracking_toggled)
        c.manual_toggled.connect(self._on_manual_toggled)
        c.params_changed.connect(self._on_params_changed)
        c.output_changed.connect(self._on_output_changed)
        c.virtualcam_toggled.connect(self._on_virtualcam_toggled)
        c.record_toggled.connect(self._on_record_toggled)

        # 설정 저장 디바운스 (슬라이더 드래그 중 초당 수십 회 저장 방지)
        self._save_timer = QtCore.QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(400)
        self._save_timer.timeout.connect(self._save_settings)

        # 카메라 상태 주기 표시
        self._status_timer = QtCore.QTimer(self)
        self._status_timer.timeout.connect(self._update_status)
        self._status_timer.start(1000)

        c.apply_settings(settings)
        self._refresh_cameras()
        self._connect_camera(settings.camera)

    # --- 파이프라인 수명 ---

    def _teardown(self) -> None:
        if self.pipeline is not None:
            old_rec = self.pipeline.set_recorder(None)   # 분리 후
            old_cam = self.pipeline.set_virtualcam(None)
            if old_rec is not None:
                old_rec.close()                          # close (순서 중요)
            if old_cam is not None:
                old_cam.close()
            self.pipeline.stop()
            self.pipeline = None
        if self.source is not None:
            # stop()의 join은 죽은 소스에서 GUI를 최대 3초 얼림 — detach로 즉시 분리
            self.source.detach()
            self.source = None

    def _connect_camera(self, camera: str) -> None:
        self._teardown()
        self.controls.vcam_btn.setChecked(False)
        self.controls.rec_btn.setChecked(False)
        self.settings.camera = camera
        self._save_timer.start()

        if camera.isdigit():
            iw, ih = self.controls.in_size
            self.source = UsbCamera(int(camera),
                                    width=iw or None, height=ih or None,
                                    fps=self.controls.fps)
        else:
            self.source = RtspCamera(camera)
        w, h = self.controls.out_size
        self.pipeline = Pipeline(
            source=self.source,
            detector=PersonDetector(),
            tracker=TargetTracker(),
            engine=FramingEngine(self._current_params()),
            out_width=w, out_height=h,
            on_result=self.bridge.push,
        )
        self.pipeline.on_pipeline_error = self.bridge.pipeline_error.emit
        self.pipeline.on_output_error = self.bridge.output_error.emit
        self.pipeline.tracking_enabled = self.controls.tracking_check.isChecked()
        self.source.start()
        self.pipeline.start()

    def _refresh_cameras(self) -> None:
        # list_devices는 느리고 권한 팝업 가능 — 백그라운드에서
        def probe():
            self.bridge.cameras_found.emit(list_devices())

        threading.Thread(target=probe, daemon=True).start()

    def _current_params(self) -> FramingParams:
        c = self.controls
        w, h = c.out_size
        return FramingParams(aspect=w / h, margin=c.margin, alpha=c.alpha,
                             dead_zone=c.dead_zone,
                             offset_x=c.offset_x, offset_y=c.offset_y)

    # --- 브리지 슬롯 (GUI 스레드) ---

    def _on_wake(self) -> None:
        r = self.bridge.pop()
        if r is None:
            return
        self.preview.set_data(r.full_frame, r.detections,
                              r.selected_id, r.crop_rect)
        self.result_view.set_frame(r.out_frame)

    def _on_cameras_found(self, indices: list) -> None:
        self.controls.set_cameras(indices, self.settings.camera)

    def _on_pipeline_error(self, message: str) -> None:
        self.controls.set_status(f"처리 중단: {message}")
        self.controls.vcam_btn.setChecked(False)
        self.controls.rec_btn.setChecked(False)
        QtWidgets.QMessageBox.warning(self, "처리 오류",
                                      f"영상 처리가 중단되었습니다:\n{message}\n\n"
                                      "카메라를 다시 선택하면 재시작합니다.")

    def _on_output_error(self, name: str, message: str) -> None:
        self.controls.set_status(f"{name} 오류: {message}")
        if name == "가상 카메라":
            self.controls.vcam_btn.setChecked(False)
        else:
            self.controls.rec_btn.setChecked(False)

    # --- GUI 이벤트 ---

    def _on_clicked(self, fx: float, fy: float) -> None:
        if self.pipeline is not None:
            self.pipeline.tracker.select_at(fx, fy)

    def _on_dragged(self, dx: float, dy: float) -> None:
        if self.pipeline is not None and self.pipeline.manual is not None:
            self.pipeline.manual.pan(dx, dy)

    def _on_zoomed(self, factor: float, fx: float, fy: float) -> None:
        if self.pipeline is not None and self.pipeline.manual is not None:
            self.pipeline.manual.zoom(factor, fx, fy)

    def _on_tracking_toggled(self, on: bool) -> None:
        if self.pipeline is not None:
            self.pipeline.tracking_enabled = on

    def _on_manual_toggled(self, on: bool) -> None:
        if self.pipeline is None:
            return
        if on:
            self.pipeline.enter_manual()
        else:
            self.pipeline.exit_manual()

    def _on_params_changed(self) -> None:
        if self.pipeline is not None:
            self.pipeline.engine.params = self._current_params()
        self._save_timer.start()

    def _on_output_changed(self) -> None:
        # 해상도/fps 변경은 파이프라인 재구성 (가상캠/녹화는 중지됨)
        self._save_settings()
        self._connect_camera(self.settings.camera)

    def _on_virtualcam_toggled(self, on: bool) -> None:
        if self.pipeline is None:
            return
        if not on:
            old = self.pipeline.set_virtualcam(None)
            if old is not None:
                old.close()
            return
        w, h = self.controls.out_size
        try:
            cam = VirtualCamOutput(w, h, fps=self.controls.fps)
        except VirtualCamError as e:
            self.controls.vcam_btn.setChecked(False)
            QtWidgets.QMessageBox.warning(self, "가상 카메라", str(e))
            return
        old = self.pipeline.set_virtualcam(cam)
        if old is not None:
            old.close()
        self.controls.set_status("가상 카메라 송출 중")

    def _on_record_toggled(self, on: bool) -> None:
        if self.pipeline is None:
            return
        if not on:
            old = self.pipeline.set_recorder(None)
            if old is not None:
                old.close()
                self.controls.set_status("녹화 저장 완료")
            return
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = Path(self.settings.save_dir) if self.settings.save_dir \
            else default_save_dir()
        path = save_dir / f"trackincam_{stamp}.mp4"
        n = 1
        while path.exists():  # 1초 내 재시작 시 직전 파일 덮어쓰기 방지
            path = save_dir / f"trackincam_{stamp}_{n}.mp4"
            n += 1
        w, h = self.controls.out_size
        try:
            rec = Recorder(path, w, h, fps=self.controls.fps)
        except IOError as e:
            self.controls.rec_btn.setChecked(False)
            QtWidgets.QMessageBox.warning(self, "녹화", str(e))
            return
        old = self.pipeline.set_recorder(rec)
        if old is not None:
            old.close()
        self.controls.set_status(f"녹화 중: {path.name}")

    def _update_status(self) -> None:
        if self.source is not None and self.pipeline is not None:
            lost = " · 대상을 놓침 (클릭으로 재선택)" \
                if self.pipeline.tracker.is_lost else ""
            self.controls.set_status(f"{self.source.status}{lost}")

    def _save_settings(self) -> None:
        c = self.controls
        s = self.settings
        s.margin, s.alpha, s.dead_zone = c.margin, c.alpha, c.dead_zone
        s.offset_x, s.offset_y = c.offset_x, c.offset_y
        s.in_width, s.in_height = c.in_size
        s.out_width, s.out_height = c.out_size
        s.fps = c.fps
        s.save()

    def closeEvent(self, event) -> None:
        self._save_settings()  # 디바운스 우회 — 마지막 상태 즉시 저장
        self._teardown()
        event.accept()
