"""프리뷰 위젯: 전체 뷰(오버레이 포함)와 결과 뷰."""
import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from trackincam.framing.geometry import Rect
from trackincam.tracking.types import Detection


def _to_qimage(frame_bgr: np.ndarray) -> QtGui.QImage:
    h, w = frame_bgr.shape[:2]
    # cvtColor가 역스트라이드 뷰 복사보다 ~17배 빠름 (1080p 4.1ms → 0.24ms 실측)
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return QtGui.QImage(rgb.data, w, h, 3 * w,
                        QtGui.QImage.Format_RGB888).copy()


class FrameView(QtWidgets.QWidget):
    """프레임 하나를 종횡비 유지하며 그리는 기본 뷰."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._image: QtGui.QImage | None = None
        self.setMinimumSize(160, 90)

    def set_frame(self, frame_bgr: np.ndarray) -> None:
        self._image = _to_qimage(frame_bgr)
        self.update()

    def _fit_rect(self) -> QtCore.QRectF | None:
        """위젯 안에서 이미지가 그려지는 영역 (레터박스 포함 좌표계)."""
        if self._image is None:
            return None
        iw, ih = self._image.width(), self._image.height()
        ww, wh = self.width(), self.height()
        scale = min(ww / iw, wh / ih)
        dw, dh = iw * scale, ih * scale
        return QtCore.QRectF((ww - dw) / 2, (wh - dh) / 2, dw, dh)

    def paintEvent(self, event) -> None:
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor(20, 20, 20))
        fit = self._fit_rect()
        if fit is not None:
            painter.drawImage(fit, self._image)
        painter.end()


class PreviewWidget(FrameView):
    """전체 뷰: 인식 박스 + 크롭 점선 + 마우스 조작(원본 프레임 좌표로 변환)."""

    clicked = QtCore.Signal(float, float)          # (fx, fy)
    dragged = QtCore.Signal(float, float)          # (dfx, dfy)
    zoomed = QtCore.Signal(float, float, float)    # (factor, fx, fy)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._detections: list[Detection] = []
        self._selected_id: int | None = None
        self._crop: Rect | None = None
        self._drag_last: QtCore.QPointF | None = None
        self._drag_moved = False

    def set_data(self, frame_bgr: np.ndarray, detections: list[Detection],
                 selected_id: int | None, crop: Rect) -> None:
        self._detections = detections
        self._selected_id = selected_id
        self._crop = crop
        self.set_frame(frame_bgr)

    # --- 좌표 변환 ---

    def _to_frame(self, pos: QtCore.QPointF) -> tuple[float, float] | None:
        fit = self._fit_rect()
        if fit is None or not fit.contains(pos):
            return None
        sx = self._image.width() / fit.width()
        return (pos.x() - fit.x()) * sx, (pos.y() - fit.y()) * sx

    def _scale(self) -> float:
        fit = self._fit_rect()
        if fit is None:
            return 1.0
        return fit.width() / self._image.width()

    # --- 그리기 ---

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        fit = self._fit_rect()
        if fit is None:
            return
        s = self._scale()
        painter = QtGui.QPainter(self)

        for d in self._detections:
            selected = d.track_id == self._selected_id
            color = QtGui.QColor(0, 220, 120) if selected \
                else QtGui.QColor(200, 200, 200)
            painter.setPen(QtGui.QPen(color, 3 if selected else 1))
            painter.drawRect(QtCore.QRectF(fit.x() + d.rect.x * s,
                                           fit.y() + d.rect.y * s,
                                           d.rect.w * s, d.rect.h * s))

        if self._crop is not None:
            pen = QtGui.QPen(QtGui.QColor(255, 200, 0), 2,
                             QtCore.Qt.DashLine)
            painter.setPen(pen)
            painter.drawRect(QtCore.QRectF(fit.x() + self._crop.x * s,
                                           fit.y() + self._crop.y * s,
                                           self._crop.w * s,
                                           self._crop.h * s))
        painter.end()

    # --- 마우스 ---

    def mousePressEvent(self, event) -> None:
        if event.button() == QtCore.Qt.LeftButton:
            self._drag_last = event.position()
            self._drag_moved = False

    def mouseMoveEvent(self, event) -> None:
        if self._drag_last is None:
            return
        delta = event.position() - self._drag_last
        if abs(delta.x()) + abs(delta.y()) < 2:
            return
        self._drag_moved = True
        self._drag_last = event.position()
        s = self._scale()
        if s == 0:
            return  # 스플리터 붕괴 등으로 위젯 폭이 0이면 무시 (0 나누기 방지)
        self.dragged.emit(delta.x() / s, delta.y() / s)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_last is not None and not self._drag_moved:
            pt = self._to_frame(event.position())
            if pt is not None:
                self.clicked.emit(pt[0], pt[1])  # 클릭 = 대상 선택
        self._drag_last = None

    def wheelEvent(self, event) -> None:
        pt = self._to_frame(event.position())
        if pt is None:
            return
        factor = 1.1 if event.angleDelta().y() > 0 else 1 / 1.1
        self.zoomed.emit(factor, pt[0], pt[1])
