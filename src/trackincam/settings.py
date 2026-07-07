"""앱 설정 저장/복원 (JSON, 사용자 설정 디렉터리)."""
import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

from platformdirs import user_config_dir

APP_NAME = "TrackinCam"


def default_settings_path() -> Path:
    return Path(user_config_dir(APP_NAME)) / "settings.json"


@dataclass
class AppSettings:
    camera: str = "0"        # 장치 인덱스("0") 또는 RTSP URL("rtsp://...")
    margin: float = 1.5      # 줌 여백
    alpha: float = 0.2       # 따라가는 속도
    dead_zone: float = 0.02  # 떨림 무시 범위
    offset_x: float = 0.0
    offset_y: float = 0.0
    in_width: int = 0        # 입력(카메라에 요청할) 해상도. 0 = 자동
    in_height: int = 0
    out_width: int = 1280    # 출력(가상캠/녹화) 해상도
    out_height: int = 720
    fps: int = 30
    save_dir: str = ""       # 녹화 저장 폴더 ("" = ~/Movies 또는 ~/Videos)

    def save(self, path: Path | None = None) -> None:
        path = path or default_settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dataclasses.asdict(self),
                                   ensure_ascii=False, indent=2),
                        encoding="utf-8")

    @classmethod
    def load(cls, path: Path | None = None) -> "AppSettings":
        path = path or default_settings_path()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        if not isinstance(raw, dict):
            return cls()  # JSON은 유효하지만 형태가 다름 (예: 리스트) → 기본값
        # 손으로 편집 가능한 파일이므로 필드별 타입 검증 — 틀린 값만 기본값으로
        defaults = cls()
        clean = {}
        for f in dataclasses.fields(cls):
            if f.name not in raw:
                continue
            v = raw[f.name]
            want = type(getattr(defaults, f.name))
            if isinstance(v, bool) and want is not bool:
                continue  # JSON true/false는 숫자 필드에 안 받음
            if want is float and isinstance(v, int):
                v = float(v)
            if isinstance(v, want):
                clean[f.name] = v
        return cls(**clean)
