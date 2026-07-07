"""가상 카메라 출력 (pyvirtualcam — OBS 가상캠 드라이버 사용)."""
import cv2
import numpy as np

OBS_GUIDE = ("가상 카메라를 시작할 수 없습니다. OBS Studio(26.1 이상)가 필요합니다.\n"
             "설치: https://obsproject.com — 설치 후 OBS를 한 번 실행해 "
             "'가상 카메라 시작'을 눌렀다가 끄면 드라이버가 등록됩니다.")


class VirtualCamError(RuntimeError):
    pass


def _default_factory(**kwargs):
    import pyvirtualcam  # 지연 로드
    from pyvirtualcam import PixelFormat
    return pyvirtualcam.Camera(fmt=PixelFormat.BGR, **kwargs)


class VirtualCamOutput:
    def __init__(self, width: int, height: int, fps: int = 30,
                 camera_factory=None):
        factory = camera_factory or _default_factory
        try:
            self._cam = factory(width=width, height=height, fps=fps)
        except Exception as e:
            raise VirtualCamError(OBS_GUIDE) from e
        self.width, self.height = width, height

    def send(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        if (w, h) != (self.width, self.height):
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height))
        self._cam.send(frame_bgr)

    def close(self) -> None:
        self._cam.close()
