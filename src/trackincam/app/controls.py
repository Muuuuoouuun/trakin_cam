"""우측 컨트롤 패널. 값 읽기는 프로퍼티, 사용자 조작은 시그널로 알림."""
from PySide6 import QtCore, QtWidgets

from trackincam.settings import AppSettings

RESOLUTIONS = [(1280, 720), (1920, 1080), (640, 360)]
FPS_CHOICES = [30, 24, 15]


class ControlsPanel(QtWidgets.QWidget):
    camera_selected = QtCore.Signal(str)   # "0"(인덱스) 또는 "rtsp://..."
    refresh_requested = QtCore.Signal()
    tracking_toggled = QtCore.Signal(bool)
    manual_toggled = QtCore.Signal(bool)
    params_changed = QtCore.Signal()
    output_changed = QtCore.Signal()
    virtualcam_toggled = QtCore.Signal(bool)
    record_toggled = QtCore.Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)

        # --- 카메라 선택 ---
        cam_group = QtWidgets.QGroupBox("카메라")
        cam_layout = QtWidgets.QVBoxLayout(cam_group)
        row = QtWidgets.QHBoxLayout()
        self.camera_combo = QtWidgets.QComboBox()
        refresh_btn = QtWidgets.QPushButton("↺")
        refresh_btn.setFixedWidth(32)
        refresh_btn.clicked.connect(self.refresh_requested)
        row.addWidget(self.camera_combo, 1)
        row.addWidget(refresh_btn)
        cam_layout.addLayout(row)
        row2 = QtWidgets.QHBoxLayout()
        self.rtsp_edit = QtWidgets.QLineEdit()
        self.rtsp_edit.setPlaceholderText("rtsp:// 주소 입력")
        rtsp_btn = QtWidgets.QPushButton("연결")
        row2.addWidget(self.rtsp_edit, 1)
        row2.addWidget(rtsp_btn)
        cam_layout.addLayout(row2)
        layout.addWidget(cam_group)

        self.camera_combo.activated.connect(
            lambda _: self.camera_selected.emit(self.camera_combo.currentData()))
        rtsp_btn.clicked.connect(self._emit_rtsp)

        # --- 트래킹 ---
        track_group = QtWidgets.QGroupBox("트래킹")
        form = QtWidgets.QFormLayout(track_group)
        self.tracking_check = QtWidgets.QCheckBox("자동 트래킹")
        self.tracking_check.setChecked(True)
        self.tracking_check.toggled.connect(self.tracking_toggled)
        form.addRow(self.tracking_check)

        def slider(lo, hi, val):
            s = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            s.setRange(lo, hi)
            s.setValue(val)
            s.valueChanged.connect(lambda _: self.params_changed.emit())
            return s

        self.margin_slider = slider(100, 300, 150)     # /100 → 1.0~3.0
        self.speed_slider = slider(5, 100, 20)         # /100 → 0.05~1.0
        self.deadzone_slider = slider(0, 10, 2)        # /100 → 0~0.1
        self.offx_slider = slider(-50, 50, 0)          # /100 → -0.5~0.5
        self.offy_slider = slider(-50, 50, 0)
        form.addRow("줌 여백", self.margin_slider)
        form.addRow("따라가는 속도", self.speed_slider)
        form.addRow("떨림 무시", self.deadzone_slider)
        form.addRow("좌우 오프셋", self.offx_slider)
        form.addRow("상하 오프셋", self.offy_slider)

        self.manual_check = QtWidgets.QCheckBox("수동 PTZ (드래그 이동 / 휠 줌)")
        self.manual_check.toggled.connect(self.manual_toggled)
        form.addRow(self.manual_check)
        layout.addWidget(track_group)

        # --- 출력 ---
        out_group = QtWidgets.QGroupBox("출력")
        out_form = QtWidgets.QFormLayout(out_group)
        self.in_res_combo = QtWidgets.QComboBox()
        self.in_res_combo.addItem("자동", (0, 0))
        for w, h in RESOLUTIONS:
            self.in_res_combo.addItem(f"{w}×{h}", (w, h))
        self.res_combo = QtWidgets.QComboBox()
        for w, h in RESOLUTIONS:
            self.res_combo.addItem(f"{w}×{h}", (w, h))
        self.fps_combo = QtWidgets.QComboBox()
        for f in FPS_CHOICES:
            self.fps_combo.addItem(f"{f} fps", f)
        self.in_res_combo.activated.connect(lambda _: self.output_changed.emit())
        self.res_combo.activated.connect(lambda _: self.output_changed.emit())
        self.fps_combo.activated.connect(lambda _: self.output_changed.emit())
        out_form.addRow("입력 해상도", self.in_res_combo)
        out_form.addRow("출력 해상도", self.res_combo)
        out_form.addRow("프레임레이트", self.fps_combo)

        self.vcam_btn = QtWidgets.QPushButton("가상 카메라 시작")
        self.vcam_btn.setCheckable(True)
        self.vcam_btn.toggled.connect(self._on_vcam)
        self.rec_btn = QtWidgets.QPushButton("녹화 시작")
        self.rec_btn.setCheckable(True)
        self.rec_btn.toggled.connect(self._on_rec)
        out_form.addRow(self.vcam_btn)
        out_form.addRow(self.rec_btn)
        layout.addWidget(out_group)

        self.status_label = QtWidgets.QLabel("대기")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        layout.addStretch(1)

    def _emit_rtsp(self) -> None:
        url = self.rtsp_edit.text().strip()
        if url:
            self.camera_selected.emit(url)

    def _on_vcam(self, on: bool) -> None:
        self.vcam_btn.setText("가상 카메라 중지" if on else "가상 카메라 시작")
        self.virtualcam_toggled.emit(on)

    def _on_rec(self, on: bool) -> None:
        self.rec_btn.setText("녹화 중지" if on else "녹화 시작")
        self.record_toggled.emit(on)

    # --- 값 접근 ---

    @property
    def margin(self) -> float:
        return self.margin_slider.value() / 100

    @property
    def alpha(self) -> float:
        return self.speed_slider.value() / 100

    @property
    def dead_zone(self) -> float:
        return self.deadzone_slider.value() / 100

    @property
    def offset_x(self) -> float:
        return self.offx_slider.value() / 100

    @property
    def offset_y(self) -> float:
        return self.offy_slider.value() / 100

    @property
    def in_size(self) -> tuple[int, int]:
        return self.in_res_combo.currentData()  # (0, 0) = 자동

    @property
    def out_size(self) -> tuple[int, int]:
        return self.res_combo.currentData()

    @property
    def fps(self) -> int:
        return self.fps_combo.currentData()

    def set_status(self, text: str) -> None:
        self.status_label.setText(text)

    def set_cameras(self, indices: list[int], current: str) -> None:
        self.camera_combo.clear()
        for i in indices:
            self.camera_combo.addItem(f"카메라 {i}", str(i))
        pos = self.camera_combo.findData(current)
        if pos >= 0:
            self.camera_combo.setCurrentIndex(pos)

    def apply_settings(self, s: AppSettings) -> None:
        self.margin_slider.setValue(int(s.margin * 100))
        self.speed_slider.setValue(int(s.alpha * 100))
        self.deadzone_slider.setValue(int(s.dead_zone * 100))
        self.offx_slider.setValue(int(s.offset_x * 100))
        self.offy_slider.setValue(int(s.offset_y * 100))
        pos = self.in_res_combo.findData((s.in_width, s.in_height))
        if pos >= 0:
            self.in_res_combo.setCurrentIndex(pos)
        pos = self.res_combo.findData((s.out_width, s.out_height))
        if pos >= 0:
            self.res_combo.setCurrentIndex(pos)
        pos = self.fps_combo.findData(s.fps)
        if pos >= 0:
            self.fps_combo.setCurrentIndex(pos)
        if not s.camera.isdigit():
            self.rtsp_edit.setText(s.camera)
