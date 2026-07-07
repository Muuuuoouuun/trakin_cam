# TrackinCam 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** USB/RTSP 카메라 입력에서 사람을 자동 인식해 크롭 방식으로 트래킹하고, 가상 카메라 + mp4 녹화로 출력하는 크로스 플랫폼(Mac/Windows) 데스크톱 앱.

**Architecture:** 4단계 파이프라인(capture → tracking → framing → output)을 독립 모듈로 분리. 캡처는 소스당 스레드로 최신 프레임만 유지, 처리 스레드가 감지→프레이밍→출력을 수행, GUI(PySide6)는 표시/조작만. 프레이밍은 순수 계산 로직으로 단위 테스트 가능하게 유지.

**Tech Stack:** Python 3.11+, PySide6, OpenCV, Ultralytics YOLO(nano)+ByteTrack, pyvirtualcam(OBS 필요), platformdirs, pytest.

**Spec:** `docs/superpowers/specs/2026-07-07-trackin-cam-design.md`

---

## 파일 구조

```
trackin_cam/
├── pyproject.toml
├── .gitignore
├── README.md                      (Task 14)
├── src/trackincam/
│   ├── __init__.py
│   ├── main.py                    # 진입점 (Task 13)
│   ├── pipeline.py                # 처리 스레드 (Task 11)
│   ├── settings.py                # 설정 저장/복원 (Task 9)
│   ├── capture/
│   │   ├── __init__.py
│   │   ├── latest.py              # LatestFrame 슬롯 (Task 8)
│   │   ├── usb.py                 # UsbCamera + list_devices (Task 8)
│   │   └── rtsp.py                # RtspCamera 재연결 (Task 8)
│   ├── tracking/
│   │   ├── __init__.py
│   │   ├── types.py               # Detection (Task 6)
│   │   ├── tracker.py             # TargetTracker (Task 6)
│   │   └── detector.py            # PersonDetector YOLO 래퍼 (Task 7)
│   ├── framing/
│   │   ├── __init__.py
│   │   ├── geometry.py            # Rect, crop_for_target (Task 2)
│   │   ├── smoothing.py           # Smoother (Task 3)
│   │   ├── engine.py              # FramingEngine (Task 4)
│   │   └── manual.py              # ManualPtz (Task 5)
│   ├── output/
│   │   ├── __init__.py
│   │   ├── recorder.py            # mp4 녹화 (Task 10)
│   │   └── virtualcam.py          # 가상 카메라 (Task 10)
│   └── app/
│       ├── __init__.py
│       ├── preview.py             # 프리뷰 위젯 (Task 12)
│       ├── controls.py            # 컨트롤 패널 (Task 13)
│       └── main_window.py         # 메인 창 (Task 13)
└── tests/
    ├── test_geometry.py
    ├── test_smoothing.py
    ├── test_engine.py
    ├── test_manual_ptz.py
    ├── test_tracker.py
    ├── test_detector.py
    ├── test_latest_frame.py
    ├── test_rtsp_reconnect.py
    ├── test_settings.py
    ├── test_recorder.py
    └── test_pipeline.py
```

**좌표 규약(전 모듈 공통):** 픽셀 단위 float, 원점은 좌상단. bbox/크롭은 모두 `Rect(x, y, w, h)`. 프레임은 OpenCV BGR `numpy.ndarray (h, w, 3)`.

---

### Task 1: 프로젝트 스캐폴딩

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/trackincam/__init__.py`, 각 하위 패키지 `__init__.py`, `tests/__init__.py`

- [ ] **Step 1: pyproject.toml 작성**

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "trackincam"
version = "0.1.0"
description = "자동 트래킹(크롭) 카메라 앱 - 가상 카메라 + 녹화 출력"
requires-python = ">=3.11"
dependencies = [
    "opencv-python>=4.9",
    "numpy>=1.26",
    "ultralytics>=8.2",
    "pyvirtualcam>=0.11",
    "PySide6>=6.6",
    "platformdirs>=4.0",
]

[project.optional-dependencies]
dev = ["pytest>=8.0"]

[project.scripts]
trackincam = "trackincam.main:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: .gitignore 작성**

```gitignore
.venv/
__pycache__/
*.pyc
*.egg-info/
build/
dist/
*.pt
recordings/
.DS_Store
```

- [ ] **Step 3: 패키지 골격 생성**

```bash
mkdir -p src/trackincam/{capture,tracking,framing,output,app} tests
touch src/trackincam/__init__.py \
      src/trackincam/{capture,tracking,framing,output,app}/__init__.py \
      tests/__init__.py
```

- [ ] **Step 4: venv 생성 + 설치**

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

Expected: 에러 없이 설치 완료 (ultralytics는 torch를 끌고 와서 수 분 걸릴 수 있음).

- [ ] **Step 5: pytest 동작 확인**

Run: `.venv/bin/pytest`
Expected: `no tests ran` (에러 없이 종료)

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml .gitignore src tests
git commit -m "chore: 프로젝트 스캐폴딩 (pyproject, 패키지 골격)"
```

---

### Task 2: framing/geometry — Rect와 크롭 계산

대상 bbox를 받아 출력 종횡비에 맞는 크롭 사각형을 계산하는 **순수 함수**. 스무딩 없음(Task 3).

**Files:**
- Create: `src/trackincam/framing/geometry.py`
- Test: `tests/test_geometry.py`

- [ ] **Step 1: 실패하는 테스트 작성**

```python
# tests/test_geometry.py
from trackincam.framing.geometry import Rect, crop_for_target, full_frame_rect

FRAME_W, FRAME_H = 1920.0, 1080.0
ASPECT = 16.0 / 9.0


def test_rect_center():
    r = Rect(100, 200, 400, 300)
    assert r.cx == 300
    assert r.cy == 350


def test_crop_centers_on_target_with_margin():
    target = Rect(900, 400, 120, 280)  # 화면 중앙 근처의 사람
    crop = crop_for_target(target, FRAME_W, FRAME_H, ASPECT, margin=1.5,
                           offset_x=0.0, offset_y=0.0)
    # 대상 중심과 크롭 중심이 일치
    assert abs(crop.cx - target.cx) < 1e-6
    assert abs(crop.cy - target.cy) < 1e-6
    # 종횡비 유지
    assert abs(crop.w / crop.h - ASPECT) < 1e-6
    # 대상 높이 * margin 이상을 담음 (세로가 긴 대상이므로 높이 기준)
    assert crop.h >= target.h * 1.5 - 1e-6


def test_crop_clamped_to_frame_edges():
    target = Rect(0, 0, 100, 250)  # 좌상단 구석의 사람
    crop = crop_for_target(target, FRAME_W, FRAME_H, ASPECT, margin=1.5,
                           offset_x=0.0, offset_y=0.0)
    assert crop.x >= 0 and crop.y >= 0
    assert crop.x + crop.w <= FRAME_W + 1e-6
    assert crop.y + crop.h <= FRAME_H + 1e-6


def test_crop_never_larger_than_frame():
    target = Rect(100, 50, 1900, 1000)  # 거의 화면 전체 크기의 대상
    crop = crop_for_target(target, FRAME_W, FRAME_H, ASPECT, margin=2.0,
                           offset_x=0.0, offset_y=0.0)
    assert crop.w <= FRAME_W + 1e-6
    assert crop.h <= FRAME_H + 1e-6


def test_offset_shifts_center():
    target = Rect(900, 400, 120, 280)
    crop = crop_for_target(target, FRAME_W, FRAME_H, ASPECT, margin=1.5,
                           offset_x=0.0, offset_y=-0.1)
    # offset_y=-0.1 → 크롭 중심이 대상 중심보다 위로 (크롭 높이의 10%)
    assert crop.cy < target.cy
    assert abs((target.cy - crop.cy) - 0.1 * crop.h) < 1e-6


def test_full_frame_rect_matches_aspect():
    r = full_frame_rect(FRAME_W, FRAME_H, ASPECT)
    assert abs(r.w / r.h - ASPECT) < 1e-6
    assert r.w <= FRAME_W and r.h <= FRAME_H
```

- [ ] **Step 2: 실패 확인**

Run: `.venv/bin/pytest tests/test_geometry.py -v`
Expected: FAIL — `ModuleNotFoundError` 또는 `ImportError`

- [ ] **Step 3: 구현**

```python
# src/trackincam/framing/geometry.py
"""크롭 사각형 계산 — 순수 함수만. 상태/스무딩 없음."""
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
    """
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
```

- [ ] **Step 4: 통과 확인**

Run: `.venv/bin/pytest tests/test_geometry.py -v`
Expected: 6 passed

주의: `test_offset_shifts_center`는 대상이 중앙 근처라 클램프에 안 걸리는 값으로 설계됨. 실패하면 클램프 순서(오프셋 적용 → 클램프)가 맞는지 확인.

- [ ] **Step 5: Commit**

```bash
git add src/trackincam/framing/geometry.py tests/test_geometry.py
git commit -m "feat(framing): Rect + 크롭 계산 순수 함수"
```

---

### Task 3: framing/smoothing — 데드존 + EMA 스무더

떨림 방지의 핵심. 데드존 이내 움직임은 무시, 그 이상은 지수평활(EMA)로 부드럽게 따라감.

**Files:**
- Create: `src/trackincam/framing/smoothing.py`
- Test: `tests/test_smoothing.py`

- [ ] **Step 1: 실패하는 테스트 작성**

```python
# tests/test_smoothing.py
from trackincam.framing.geometry import Rect
from trackincam.framing.smoothing import Smoother

FRAME_W, FRAME_H = 1920.0, 1080.0


def make_smoother(alpha=0.2, dead_zone=0.02):
    return Smoother(alpha=alpha, dead_zone=dead_zone)


def test_first_update_snaps_to_desired():
    s = make_smoother()
    desired = Rect(100, 100, 640, 360)
    assert s.update(desired, FRAME_W, FRAME_H) == desired


def test_small_movement_ignored_by_dead_zone():
    s = make_smoother(dead_zone=0.02)  # 1920 * 0.02 = 38.4px
    first = Rect(100, 100, 640, 360)
    s.update(first, FRAME_W, FRAME_H)
    wiggled = Rect(110, 105, 640, 360)  # 중심 이동 ~11px < 38.4px
    assert s.update(wiggled, FRAME_W, FRAME_H) == first


def test_large_movement_follows_by_alpha_fraction():
    s = make_smoother(alpha=0.2, dead_zone=0.02)
    first = Rect(100, 100, 640, 360)
    s.update(first, FRAME_W, FRAME_H)
    far = Rect(600, 100, 640, 360)  # x로 500px 이동
    out = s.update(far, FRAME_W, FRAME_H)
    # EMA: 100 + 0.2 * (600 - 100) = 200
    assert abs(out.x - 200) < 1e-6
    assert abs(out.y - 100) < 1e-6


def test_converges_to_desired_after_many_updates():
    s = make_smoother(alpha=0.3)
    s.update(Rect(0, 0, 640, 360), FRAME_W, FRAME_H)
    far = Rect(800, 400, 640, 360)
    for _ in range(100):
        out = s.update(far, FRAME_W, FRAME_H)
    assert abs(out.x - far.x) < 1.0
    assert abs(out.y - far.y) < 1.0


def test_reset_snaps_next_update():
    s = make_smoother()
    s.update(Rect(0, 0, 640, 360), FRAME_W, FRAME_H)
    s.reset()
    desired = Rect(500, 300, 640, 360)
    assert s.update(desired, FRAME_W, FRAME_H) == desired
```

- [ ] **Step 2: 실패 확인**

Run: `.venv/bin/pytest tests/test_smoothing.py -v`
Expected: FAIL — ImportError

- [ ] **Step 3: 구현**

```python
# src/trackincam/framing/smoothing.py
"""크롭 사각형 스무딩: 데드존 + 지수평활(EMA)."""
from trackincam.framing.geometry import Rect, clamp_rect


class Smoother:
    def __init__(self, alpha: float = 0.2, dead_zone: float = 0.02):
        self.alpha = alpha          # 0~1, 클수록 빨리 따라감 ("따라가는 속도")
        self.dead_zone = dead_zone  # 프레임 너비 대비 비율
        self._current: Rect | None = None

    def reset(self) -> None:
        self._current = None

    def snap_to(self, rect: Rect) -> None:
        """수동 PTZ 해제 등에서 현재 상태를 강제로 맞출 때 사용."""
        self._current = rect

    def update(self, desired: Rect, frame_w: float, frame_h: float) -> Rect:
        cur = self._current
        if cur is None:
            self._current = desired
            return desired

        dz = self.dead_zone * frame_w
        moved = max(abs(desired.cx - cur.cx), abs(desired.cy - cur.cy))
        resized = max(abs(desired.w - cur.w), abs(desired.h - cur.h))
        if moved < dz and resized < dz:
            return cur

        a = self.alpha
        nx = cur.x + a * (desired.x - cur.x)
        ny = cur.y + a * (desired.y - cur.y)
        nw = cur.w + a * (desired.w - cur.w)
        nh = cur.h + a * (desired.h - cur.h)
        self._current = clamp_rect(nx, ny, nw, nh, frame_w, frame_h)
        return self._current
```

- [ ] **Step 4: 통과 확인**

Run: `.venv/bin/pytest tests/test_smoothing.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/trackincam/framing/smoothing.py tests/test_smoothing.py
git commit -m "feat(framing): 데드존 + EMA 스무더"
```

---

### Task 4: framing/engine — 자동 프레이밍 + 대상 소실 정책

geometry + smoothing을 묶고, "대상 소실 시 2초 대기 → 천천히 와이드 복귀" 정책을 구현.

**Files:**
- Create: `src/trackincam/framing/engine.py`
- Test: `tests/test_engine.py`

- [ ] **Step 1: 실패하는 테스트 작성**

```python
# tests/test_engine.py
from trackincam.framing.engine import FramingEngine, FramingParams
from trackincam.framing.geometry import Rect, full_frame_rect

FRAME_W, FRAME_H = 1920.0, 1080.0


def make_engine(**kw):
    params = FramingParams(aspect=16 / 9, margin=1.5, alpha=0.2,
                           dead_zone=0.02, offset_x=0.0, offset_y=0.0)
    return FramingEngine(params, **kw)


def test_first_target_snaps_to_crop():
    e = make_engine()
    target = Rect(900, 400, 120, 280)
    crop = e.update(target, FRAME_W, FRAME_H, now=0.0)
    assert abs(crop.cx - target.cx) < 1e-6
    assert abs(crop.w / crop.h - 16 / 9) < 1e-6


def test_lost_target_holds_position_within_hold_sec():
    e = make_engine(hold_sec=2.0)
    target = Rect(900, 400, 120, 280)
    held = e.update(target, FRAME_W, FRAME_H, now=0.0)
    out = e.update(None, FRAME_W, FRAME_H, now=1.0)  # 1초 뒤, hold 이내
    assert out == held


def test_lost_target_zooms_out_to_wide_after_hold():
    e = make_engine(hold_sec=2.0, wide_alpha=0.1)
    target = Rect(900, 400, 120, 280)
    e.update(target, FRAME_W, FRAME_H, now=0.0)
    wide = full_frame_rect(FRAME_W, FRAME_H, 16 / 9)
    prev_gap = None
    for i in range(50):
        out = e.update(None, FRAME_W, FRAME_H, now=3.0 + i * 0.033)
        gap = abs(out.w - wide.w)
        if prev_gap is not None:
            assert gap <= prev_gap + 1e-6  # 와이드 쪽으로 단조 접근
        prev_gap = gap
    assert gap < wide.w * 0.1  # 충분히 와이드에 근접


def test_no_target_ever_returns_full_frame():
    e = make_engine()
    out = e.update(None, FRAME_W, FRAME_H, now=0.0)
    assert out == full_frame_rect(FRAME_W, FRAME_H, 16 / 9)


def test_handoff_from_manual_smooths_from_given_rect():
    e = make_engine()
    target = Rect(900, 400, 120, 280)
    e.update(target, FRAME_W, FRAME_H, now=0.0)
    manual_rect = Rect(0, 0, 640, 360)
    e.snap_to(manual_rect)  # 수동 PTZ에서 복귀
    out = e.update(target, FRAME_W, FRAME_H, now=1.0)
    # 수동 위치에서 출발해 대상 쪽으로 일부만 이동 (스냅 아님)
    assert out.x > manual_rect.x
    assert out.cx < target.cx
```

- [ ] **Step 2: 실패 확인**

Run: `.venv/bin/pytest tests/test_engine.py -v`
Expected: FAIL — ImportError

- [ ] **Step 3: 구현**

```python
# src/trackincam/framing/engine.py
"""자동 프레이밍 엔진: 크롭 계산 + 스무딩 + 대상 소실 정책."""
from dataclasses import dataclass

from trackincam.framing.geometry import Rect, crop_for_target, full_frame_rect
from trackincam.framing.smoothing import Smoother


@dataclass
class FramingParams:
    """GUI 슬라이더와 1:1 대응. 값 변경은 다음 update부터 반영."""
    aspect: float = 16 / 9
    margin: float = 1.5      # 줌 여백
    alpha: float = 0.2       # 따라가는 속도
    dead_zone: float = 0.02  # 떨림 무시 범위
    offset_x: float = 0.0    # 좌우 오프셋
    offset_y: float = 0.0    # 상하 오프셋


class FramingEngine:
    def __init__(self, params: FramingParams,
                 hold_sec: float = 2.0, wide_alpha: float = 0.05):
        self.params = params
        self.hold_sec = hold_sec      # 소실 후 현 위치 유지 시간
        self.wide_alpha = wide_alpha  # 와이드 복귀 속도 (느리게)
        self._smoother = Smoother(alpha=params.alpha, dead_zone=params.dead_zone)
        self._last_seen: float | None = None

    def snap_to(self, rect: Rect) -> None:
        """수동 PTZ 종료 시 현재 크롭을 이어받아 스무딩 시작점으로 삼는다."""
        self._smoother.snap_to(rect)

    def update(self, target: Rect | None, frame_w: float, frame_h: float,
               now: float) -> Rect:
        p = self.params
        self._smoother.alpha = p.alpha
        self._smoother.dead_zone = p.dead_zone

        if target is not None:
            self._last_seen = now
            desired = crop_for_target(target, frame_w, frame_h, p.aspect,
                                      p.margin, p.offset_x, p.offset_y)
            return self._smoother.update(desired, frame_w, frame_h)

        current = self._smoother._current
        if current is None:
            # 한 번도 대상을 본 적 없음 → 즉시 와이드
            wide = full_frame_rect(frame_w, frame_h, p.aspect)
            self._smoother.snap_to(wide)
            return wide

        if self._last_seen is not None and now - self._last_seen < self.hold_sec:
            return current  # hold: 자리 유지

        # hold 초과 → 느린 속도로 와이드 복귀 (데드존 없이)
        self._smoother.alpha = self.wide_alpha
        self._smoother.dead_zone = 0.0
        wide = full_frame_rect(frame_w, frame_h, p.aspect)
        return self._smoother.update(wide, frame_w, frame_h)
```

- [ ] **Step 4: 통과 확인**

Run: `.venv/bin/pytest tests/test_engine.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/trackincam/framing/engine.py tests/test_engine.py
git commit -m "feat(framing): 자동 프레이밍 엔진 + 대상 소실 정책"
```

---

### Task 5: framing/manual — 수동 PTZ

자동 트래킹 일시정지 상태에서 드래그(이동)/휠(줌)로 크롭 사각형을 직접 조작.

**Files:**
- Create: `src/trackincam/framing/manual.py`
- Test: `tests/test_manual_ptz.py`

- [ ] **Step 1: 실패하는 테스트 작성**

```python
# tests/test_manual_ptz.py
from trackincam.framing.geometry import Rect
from trackincam.framing.manual import ManualPtz

FRAME_W, FRAME_H = 1920.0, 1080.0


def make_ptz(rect=None):
    rect = rect or Rect(640, 360, 640, 360)
    return ManualPtz(rect, FRAME_W, FRAME_H)


def test_pan_moves_rect():
    ptz = make_ptz()
    ptz.pan(100, -50)
    assert ptz.rect.x == 740
    assert ptz.rect.y == 310


def test_pan_clamped_at_edges():
    ptz = make_ptz()
    ptz.pan(-99999, -99999)
    assert ptz.rect.x == 0
    assert ptz.rect.y == 0


def test_zoom_in_shrinks_keeping_aspect():
    ptz = make_ptz()
    before = ptz.rect
    ptz.zoom(1.25)  # 확대 = 크롭이 작아짐
    after = ptz.rect
    assert after.w < before.w
    assert abs(after.w / after.h - before.w / before.h) < 1e-6
    # 앵커 없으면 중심 유지
    assert abs(after.cx - before.cx) < 1e-6


def test_zoom_around_anchor_keeps_anchor_fixed():
    ptz = make_ptz()
    ax, ay = 800.0, 500.0  # 크롭 내부의 앵커점
    r0 = ptz.rect
    rel_x = (ax - r0.x) / r0.w
    ptz.zoom(1.5, anchor_x=ax, anchor_y=ay)
    r1 = ptz.rect
    assert abs((ax - r1.x) / r1.w - rel_x) < 1e-6


def test_zoom_out_clamped_to_frame():
    ptz = make_ptz()
    for _ in range(50):
        ptz.zoom(0.5)  # 계속 축소(와이드)
    assert ptz.rect.w <= FRAME_W + 1e-6
    assert ptz.rect.h <= FRAME_H + 1e-6


def test_zoom_in_respects_min_size():
    ptz = make_ptz()
    for _ in range(200):
        ptz.zoom(2.0)
    assert ptz.rect.w >= ManualPtz.MIN_W - 1e-6
```

- [ ] **Step 2: 실패 확인**

Run: `.venv/bin/pytest tests/test_manual_ptz.py -v`
Expected: FAIL — ImportError

- [ ] **Step 3: 구현**

```python
# src/trackincam/framing/manual.py
"""수동 PTZ: 사용자 입력(드래그/휠)으로 크롭 사각형 직접 제어."""
from trackincam.framing.geometry import Rect, clamp_rect


class ManualPtz:
    MIN_W = 160.0  # 이보다 작게 줌인 불가 (화질 붕괴 방지)

    def __init__(self, rect: Rect, frame_w: float, frame_h: float):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self._rect = clamp_rect(rect.x, rect.y, rect.w, rect.h, frame_w, frame_h)

    @property
    def rect(self) -> Rect:
        return self._rect

    def pan(self, dx: float, dy: float) -> Rect:
        r = self._rect
        self._rect = clamp_rect(r.x + dx, r.y + dy, r.w, r.h,
                                self.frame_w, self.frame_h)
        return self._rect

    def zoom(self, factor: float,
             anchor_x: float | None = None,
             anchor_y: float | None = None) -> Rect:
        """factor > 1 = 확대(크롭 축소), factor < 1 = 축소(와이드)."""
        r = self._rect
        aspect = r.w / r.h
        new_w = r.w / factor
        new_w = max(self.MIN_W, min(new_w, self.frame_w, self.frame_h * aspect))
        new_h = new_w / aspect

        if anchor_x is None or anchor_y is None:
            anchor_x, anchor_y = r.cx, r.cy
        rel_x = (anchor_x - r.x) / r.w
        rel_y = (anchor_y - r.y) / r.h
        new_x = anchor_x - rel_x * new_w
        new_y = anchor_y - rel_y * new_h
        self._rect = clamp_rect(new_x, new_y, new_w, new_h,
                                self.frame_w, self.frame_h)
        return self._rect
```

- [ ] **Step 4: 통과 확인**

Run: `.venv/bin/pytest tests/test_manual_ptz.py -v`
Expected: 6 passed

주의: `test_zoom_around_anchor_keeps_anchor_fixed`는 앵커가 크롭 안쪽 + 줌인이라 클램프에 안 걸리는 조건. 실패 시 클램프가 앵커 보존을 깨는 경우인지 먼저 확인.

- [ ] **Step 5: Commit**

```bash
git add src/trackincam/framing/manual.py tests/test_manual_ptz.py
git commit -m "feat(framing): 수동 PTZ (드래그 이동/앵커 줌/경계 클램프)"
```

---

### Task 6: tracking/tracker — 대상 선택과 ID 유지

감지 결과(`Detection` 목록)를 받아 "누구를 따라갈지"를 결정. YOLO 자체는 Task 7 — 여기서는 감지 결과를 목업으로 주입해 테스트한다.

**Files:**
- Create: `src/trackincam/tracking/types.py`, `src/trackincam/tracking/tracker.py`
- Test: `tests/test_tracker.py`

- [ ] **Step 1: 실패하는 테스트 작성**

```python
# tests/test_tracker.py
from trackincam.framing.geometry import Rect
from trackincam.tracking.types import Detection
from trackincam.tracking.tracker import TargetTracker


def det(tid, x, y, w=100, h=250):
    return Detection(track_id=tid, rect=Rect(x, y, w, h), conf=0.9)


def test_auto_selects_largest_person():
    t = TargetTracker()
    small = det(1, 100, 100, w=80, h=200)
    big = det(2, 500, 100, w=150, h=400)
    out = t.update([small, big])
    assert t.selected_id == 2
    assert out == big.rect


def test_follows_selected_id_as_it_moves():
    t = TargetTracker()
    t.update([det(1, 100, 100), det(2, 500, 100, w=150, h=400)])
    out = t.update([det(1, 120, 100), det(2, 550, 120, w=150, h=400)])
    assert out == Rect(550, 120, 150, 400)  # id=2를 계속 따라감


def test_select_at_picks_box_containing_point():
    t = TargetTracker()
    t.update([det(1, 100, 100), det(2, 500, 100)])
    assert t.select_at(150, 200) == 1
    assert t.selected_id == 1


def test_select_at_prefers_smallest_when_nested():
    t = TargetTracker()
    outer = det(1, 100, 100, w=400, h=600)
    inner = det(2, 200, 200, w=100, h=250)
    t.update([outer, inner])
    assert t.select_at(250, 300) == 2  # 겹치면 안쪽(작은) 박스


def test_select_at_empty_space_returns_none_and_keeps_selection():
    t = TargetTracker()
    t.update([det(1, 100, 100)])
    assert t.select_at(1800, 1000) is None
    assert t.selected_id == 1


def test_brief_miss_holds_last_rect():
    t = TargetTracker(grace_updates=5)
    t.update([det(1, 100, 100)])
    out = t.update([])  # 잠깐 미검출
    assert out == Rect(100, 100, 100, 250)
    assert not t.is_lost


def test_long_miss_returns_none_and_flags_lost():
    t = TargetTracker(grace_updates=3)
    t.update([det(1, 100, 100)])
    out = None
    for _ in range(5):
        out = t.update([])
    assert out is None
    assert t.is_lost


def test_reappearance_of_selected_id_resumes():
    t = TargetTracker(grace_updates=1)
    t.update([det(1, 100, 100)])
    t.update([])
    t.update([])  # lost
    out = t.update([det(1, 300, 200)])
    assert out == Rect(300, 200, 100, 250)
    assert not t.is_lost
```

- [ ] **Step 2: 실패 확인**

Run: `.venv/bin/pytest tests/test_tracker.py -v`
Expected: FAIL — ImportError

- [ ] **Step 3: 구현**

```python
# src/trackincam/tracking/types.py
from dataclasses import dataclass

from trackincam.framing.geometry import Rect


@dataclass(frozen=True)
class Detection:
    track_id: int
    rect: Rect
    conf: float = 1.0
```

```python
# src/trackincam/tracking/tracker.py
"""감지 결과에서 추적 대상을 선택하고 ID를 유지한다."""
from trackincam.framing.geometry import Rect
from trackincam.tracking.types import Detection


class TargetTracker:
    def __init__(self, grace_updates: int = 15):
        # grace_updates: 대상 미검출을 몇 번까지 '잠깐 가림'으로 볼지 (30fps 기준 0.5초)
        self.grace_updates = grace_updates
        self.selected_id: int | None = None
        self._last_rect: Rect | None = None
        self._miss_count = 0
        self._detections: list[Detection] = []

    @property
    def is_lost(self) -> bool:
        return self.selected_id is not None and self._miss_count > self.grace_updates

    @property
    def detections(self) -> list[Detection]:
        return self._detections

    def update(self, detections: list[Detection]) -> Rect | None:
        """매 프레임 호출. 추적 대상의 bbox 또는 None(소실)을 반환."""
        self._detections = detections

        if self.selected_id is None:
            if not detections:
                return None
            biggest = max(detections, key=lambda d: d.rect.w * d.rect.h)
            self.selected_id = biggest.track_id

        for d in detections:
            if d.track_id == self.selected_id:
                self._last_rect = d.rect
                self._miss_count = 0
                return d.rect

        self._miss_count += 1
        if self._miss_count <= self.grace_updates and self._last_rect is not None:
            return self._last_rect  # 잠깐 가림: 마지막 위치 유지
        return None  # 소실 → FramingEngine의 hold/와이드 정책이 처리

    def select_at(self, px: float, py: float) -> int | None:
        """프리뷰 클릭 좌표(원본 프레임 기준)로 대상 선택."""
        hits = [d for d in self._detections if d.rect.contains(px, py)]
        if not hits:
            return None
        best = min(hits, key=lambda d: d.rect.w * d.rect.h)
        self.selected_id = best.track_id
        self._last_rect = best.rect
        self._miss_count = 0
        return best.track_id
```

- [ ] **Step 4: 통과 확인**

Run: `.venv/bin/pytest tests/test_tracker.py -v`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add src/trackincam/tracking/types.py src/trackincam/tracking/tracker.py tests/test_tracker.py
git commit -m "feat(tracking): 대상 선택 + ID 유지 트래커"
```

---

### Task 7: tracking/detector — YOLO 사람 감지 래퍼

실제 YOLO 호출을 감싸는 얇은 층. `every_n` 프레임마다만 감지를 돌리고 사이 프레임은 마지막 결과 재사용(성능 핵심). 테스트는 backend 주입으로 YOLO 없이 검증.

**Files:**
- Create: `src/trackincam/tracking/detector.py`
- Test: `tests/test_detector.py`

- [ ] **Step 1: 실패하는 테스트 작성**

```python
# tests/test_detector.py
import os

import numpy as np
import pytest

from trackincam.framing.geometry import Rect
from trackincam.tracking.detector import PersonDetector
from trackincam.tracking.types import Detection

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


def test_backend_called_only_every_n_frames():
    calls = []

    def fake_backend(frame):
        calls.append(1)
        return [Detection(track_id=1, rect=Rect(0, 0, 10, 20), conf=0.9)]

    d = PersonDetector(every_n=3, backend=fake_backend)
    for _ in range(9):
        d.process(FRAME)
    assert len(calls) == 3  # 9프레임 / every_n=3


def test_between_detections_returns_last_result():
    results = [
        [Detection(track_id=1, rect=Rect(0, 0, 10, 20), conf=0.9)],
        [Detection(track_id=1, rect=Rect(50, 0, 10, 20), conf=0.9)],
    ]
    it = iter(results)

    def fake_backend(frame):
        return next(it)

    d = PersonDetector(every_n=2, backend=fake_backend)
    first = d.process(FRAME)   # 감지 1회차
    second = d.process(FRAME)  # 재사용
    third = d.process(FRAME)   # 감지 2회차
    assert first == results[0]
    assert second == results[0]
    assert third == results[1]


@pytest.mark.skipif(not os.environ.get("TRACKINCAM_IT"),
                    reason="통합 테스트: TRACKINCAM_IT=1 로 실행 (YOLO 모델 다운로드)")
def test_real_yolo_smoke():
    d = PersonDetector(every_n=1)
    out = d.process(FRAME)  # 빈 화면 → 사람 0명이어도 예외 없이 리스트 반환
    assert isinstance(out, list)
```

- [ ] **Step 2: 실패 확인**

Run: `.venv/bin/pytest tests/test_detector.py -v`
Expected: FAIL — ImportError (skip 1개는 정상)

- [ ] **Step 3: 구현**

```python
# src/trackincam/tracking/detector.py
"""YOLO 사람 감지 래퍼. every_n 프레임 간격 감지 + 결과 재사용."""
import numpy as np

from trackincam.framing.geometry import Rect
from trackincam.tracking.types import Detection

PERSON_CLASS = 0  # COCO 'person'


class PersonDetector:
    def __init__(self, model_name: str = "yolov8n.pt", every_n: int = 3,
                 backend=None):
        # backend: 테스트 주입용. frame -> list[Detection]
        self.model_name = model_name
        self.every_n = max(1, every_n)
        self._backend = backend
        self._model = None
        self._counter = 0
        self._last: list[Detection] = []

    def process(self, frame: np.ndarray) -> list[Detection]:
        if self._counter % self.every_n == 0:
            self._last = self._detect(frame)
        self._counter += 1
        return self._last

    def _detect(self, frame: np.ndarray) -> list[Detection]:
        if self._backend is not None:
            return self._backend(frame)
        if self._model is None:
            from ultralytics import YOLO  # 지연 로드 (import 비용 큼)
            self._model = YOLO(self.model_name)
        results = self._model.track(frame, persist=True,
                                    classes=[PERSON_CLASS], verbose=False)
        boxes = results[0].boxes
        if boxes is None or boxes.id is None:
            return []
        dets = []
        for xyxy, tid, conf in zip(boxes.xyxy.tolist(),
                                   boxes.id.int().tolist(),
                                   boxes.conf.tolist()):
            x1, y1, x2, y2 = xyxy
            dets.append(Detection(track_id=int(tid),
                                  rect=Rect(x1, y1, x2 - x1, y2 - y1),
                                  conf=float(conf)))
        return dets
```

- [ ] **Step 4: 통과 확인**

Run: `.venv/bin/pytest tests/test_detector.py -v`
Expected: 2 passed, 1 skipped

- [ ] **Step 5: (선택) 실제 YOLO 스모크 테스트**

Run: `TRACKINCAM_IT=1 .venv/bin/pytest tests/test_detector.py -v`
Expected: 3 passed (최초 실행 시 yolov8n.pt 자동 다운로드 ~6MB)

- [ ] **Step 6: Commit**

```bash
git add src/trackincam/tracking/detector.py tests/test_detector.py
git commit -m "feat(tracking): YOLO 사람 감지 래퍼 (every_n 간격 감지)"
```

---

### Task 8: capture — 최신 프레임 슬롯 + USB/RTSP 카메라

캡처 스레드는 항상 **최신 프레임 1장만** 유지한다(큐 금지 — RTSP 지연 누적 방지). USB/RTSP 모두 같은 인터페이스: `.latest`(LatestFrame), `.start()`, `.stop()`, `.status`.

**Files:**
- Create: `src/trackincam/capture/latest.py`, `src/trackincam/capture/usb.py`, `src/trackincam/capture/rtsp.py`
- Test: `tests/test_latest_frame.py`, `tests/test_rtsp_reconnect.py`

- [ ] **Step 1: LatestFrame 실패하는 테스트 작성**

```python
# tests/test_latest_frame.py
import numpy as np

from trackincam.capture.latest import LatestFrame


def test_get_returns_latest_put():
    slot = LatestFrame()
    f1 = np.zeros((4, 4, 3), dtype=np.uint8)
    f2 = np.ones((4, 4, 3), dtype=np.uint8)
    slot.put(f1)
    slot.put(f2)  # f1은 버려짐
    frame, seq = slot.get(last_seq=-1, timeout=0.1)
    assert (frame == f2).all()
    assert seq == 2


def test_get_with_current_seq_times_out():
    slot = LatestFrame()
    slot.put(np.zeros((4, 4, 3), dtype=np.uint8))
    _, seq = slot.get(last_seq=-1, timeout=0.1)
    frame, seq2 = slot.get(last_seq=seq, timeout=0.05)  # 새 프레임 없음
    assert frame is None
    assert seq2 == seq


def test_empty_slot_times_out():
    slot = LatestFrame()
    frame, seq = slot.get(last_seq=-1, timeout=0.05)
    assert frame is None
```

- [ ] **Step 2: 실패 확인**

Run: `.venv/bin/pytest tests/test_latest_frame.py -v`
Expected: FAIL — ImportError

- [ ] **Step 3: LatestFrame 구현**

```python
# src/trackincam/capture/latest.py
"""스레드 간 최신 프레임 1장만 전달하는 슬롯 (지연 누적 방지)."""
import threading

import numpy as np


class LatestFrame:
    def __init__(self):
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._seq = 0

    def put(self, frame: np.ndarray) -> None:
        with self._cond:
            self._frame = frame
            self._seq += 1
            self._cond.notify_all()

    def get(self, last_seq: int = -1,
            timeout: float = 1.0) -> tuple[np.ndarray | None, int]:
        """last_seq 이후의 새 프레임을 기다려 (frame, seq) 반환. 없으면 (None, last_seq)."""
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout)
            if self._seq == last_seq or self._frame is None:
                return None, last_seq
            return self._frame, self._seq
```

- [ ] **Step 4: 통과 확인**

Run: `.venv/bin/pytest tests/test_latest_frame.py -v`
Expected: 3 passed

- [ ] **Step 5: UsbCamera + list_devices 구현** (하드웨어 필요 — 단위 테스트 없음, Task 14에서 실기 검증)

```python
# src/trackincam/capture/usb.py
"""USB/내장 카메라 캡처. 전용 스레드로 읽어 LatestFrame에 유지."""
import platform
import threading

import cv2

from trackincam.capture.latest import LatestFrame


def _default_backend() -> int:
    system = platform.system()
    if system == "Darwin":
        return cv2.CAP_AVFOUNDATION
    if system == "Windows":
        return cv2.CAP_DSHOW
    return cv2.CAP_ANY


def list_devices(max_probe: int = 8) -> list[int]:
    """열리는 카메라 인덱스 목록. v1은 인덱스만 (이름 조회는 OS별 편차가 커서 제외)."""
    found = []
    for i in range(max_probe):
        cap = cv2.VideoCapture(i, _default_backend())
        if cap.isOpened():
            found.append(i)
        cap.release()
    return found


class UsbCamera:
    def __init__(self, index: int, width: int | None = None,
                 height: int | None = None, fps: int | None = None):
        self.index = index
        self.width, self.height, self.fps = width, height, fps
        self.latest = LatestFrame()
        self.status = "대기"
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _run(self) -> None:
        cap = cv2.VideoCapture(self.index, _default_backend())
        if self.width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if self.fps:
            cap.set(cv2.CAP_PROP_FPS, self.fps)
        if not cap.isOpened():
            self.status = "카메라를 열 수 없음"
            return
        self.status = "연결됨"
        while self._running:
            ok, frame = cap.read()
            if not ok:
                self.status = "카메라 연결 끊김"
                break
            self.latest.put(frame)
        cap.release()
```

- [ ] **Step 6: RTSP 재연결 실패하는 테스트 작성**

```python
# tests/test_rtsp_reconnect.py
import time

import numpy as np

from trackincam.capture.rtsp import RtspCamera


class FakeCap:
    """스크립트된 read() 결과를 돌려주는 가짜 VideoCapture."""

    def __init__(self, results):
        self._results = list(results)
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        if self._results:
            ok = self._results.pop(0)
        else:
            ok = True
        frame = np.zeros((4, 4, 3), dtype=np.uint8) if ok else None
        return ok, frame

    def release(self):
        self.released = True


def test_reconnects_after_read_failures():
    caps = []

    def factory(url):
        # 첫 연결은 계속 실패, 두 번째 연결은 정상
        cap = FakeCap([False] * 10 if not caps else [True] * 100)
        caps.append(cap)
        return cap

    cam = RtspCamera("rtsp://fake", cap_factory=factory,
                     max_failures=3, backoff_sec=0.01)
    cam.start()
    time.sleep(0.5)
    cam.stop()
    assert len(caps) >= 2          # 재연결이 일어남
    assert caps[0].released        # 실패한 연결은 해제됨
    frame, seq = cam.latest.get(last_seq=-1, timeout=0.1)
    assert frame is not None       # 재연결 후 프레임 수신
```

- [ ] **Step 7: 실패 확인**

Run: `.venv/bin/pytest tests/test_rtsp_reconnect.py -v`
Expected: FAIL — ImportError

- [ ] **Step 8: RtspCamera 구현**

```python
# src/trackincam/capture/rtsp.py
"""RTSP 네트워크 카메라 캡처. 읽기 실패 누적 시 백오프 후 자동 재연결."""
import threading
import time

import cv2

from trackincam.capture.latest import LatestFrame


class RtspCamera:
    def __init__(self, url: str, cap_factory=None,
                 max_failures: int = 30, backoff_sec: float = 2.0):
        self.url = url
        self._cap_factory = cap_factory or (lambda u: cv2.VideoCapture(u))
        self.max_failures = max_failures
        self.backoff_sec = backoff_sec
        self.latest = LatestFrame()
        self.status = "대기"
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _run(self) -> None:
        while self._running:
            cap = self._cap_factory(self.url)
            if not cap.isOpened():
                self.status = "연결 실패 — 재시도 중"
                cap.release()
                time.sleep(self.backoff_sec)
                continue
            self.status = "연결됨"
            failures = 0
            while self._running:
                ok, frame = cap.read()
                if not ok:
                    failures += 1
                    if failures > self.max_failures:
                        break  # 재연결
                    continue
                failures = 0
                self.latest.put(frame)
            cap.release()
            if self._running:
                self.status = "끊김 — 재연결 중"
                time.sleep(self.backoff_sec)
```

- [ ] **Step 9: 통과 확인**

Run: `.venv/bin/pytest tests/test_rtsp_reconnect.py tests/test_latest_frame.py -v`
Expected: 4 passed

- [ ] **Step 10: Commit**

```bash
git add src/trackincam/capture tests/test_latest_frame.py tests/test_rtsp_reconnect.py
git commit -m "feat(capture): 최신 프레임 슬롯 + USB/RTSP 카메라 (자동 재연결)"
```

---

### Task 9: settings — 설정 저장/복원

모든 슬라이더/선택 값을 JSON으로 저장. 경로는 platformdirs 사용자 설정 디렉터리.

**Files:**
- Create: `src/trackincam/settings.py`
- Test: `tests/test_settings.py`

- [ ] **Step 1: 실패하는 테스트 작성**

```python
# tests/test_settings.py
from trackincam.settings import AppSettings


def test_roundtrip(tmp_path):
    path = tmp_path / "settings.json"
    s = AppSettings(camera="rtsp://cam1", margin=2.0, alpha=0.5,
                    out_width=1920, out_height=1080, fps=25)
    s.save(path)
    loaded = AppSettings.load(path)
    assert loaded == s


def test_load_missing_file_returns_defaults(tmp_path):
    loaded = AppSettings.load(tmp_path / "nope.json")
    assert loaded == AppSettings()


def test_load_corrupted_file_returns_defaults(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("{절반만 저장된 json", encoding="utf-8")
    loaded = AppSettings.load(path)
    assert loaded == AppSettings()


def test_load_ignores_unknown_keys(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"margin": 1.8, "removed_option": true}', encoding="utf-8")
    loaded = AppSettings.load(path)
    assert loaded.margin == 1.8  # 알려진 키만 반영
```

- [ ] **Step 2: 실패 확인**

Run: `.venv/bin/pytest tests/test_settings.py -v`
Expected: FAIL — ImportError

- [ ] **Step 3: 구현**

```python
# src/trackincam/settings.py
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
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})
```

- [ ] **Step 4: 통과 확인**

Run: `.venv/bin/pytest tests/test_settings.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/trackincam/settings.py tests/test_settings.py
git commit -m "feat: 설정 저장/복원 (JSON)"
```

---

### Task 10: output — mp4 녹화 + 가상 카메라

**Files:**
- Create: `src/trackincam/output/recorder.py`, `src/trackincam/output/virtualcam.py`
- Test: `tests/test_recorder.py`

- [ ] **Step 1: Recorder 실패하는 테스트 작성**

```python
# tests/test_recorder.py
import cv2
import numpy as np
import pytest

from trackincam.output.recorder import Recorder
from trackincam.output.virtualcam import VirtualCamError, VirtualCamOutput

W, H = 320, 240


def test_records_playable_mp4(tmp_path):
    path = tmp_path / "out.mp4"
    rec = Recorder(path, W, H, fps=30)
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    for _ in range(10):
        rec.write(frame)
    rec.close()

    assert path.exists() and path.stat().st_size > 0
    cap = cv2.VideoCapture(str(path))
    ok, first = cap.read()
    cap.release()
    assert ok and first.shape == (H, W, 3)


def test_write_resizes_mismatched_frame(tmp_path):
    rec = Recorder(tmp_path / "out.mp4", W, H, fps=30)
    big = np.zeros((H * 2, W * 2, 3), dtype=np.uint8)
    rec.write(big)  # 예외 없이 리사이즈해서 기록
    rec.close()
    assert (tmp_path / "out.mp4").stat().st_size > 0


def test_unwritable_path_raises(tmp_path):
    with pytest.raises(IOError):
        Recorder(tmp_path / "없는폴더" / "out.mp4", W, H, fps=30)


def test_virtualcam_error_includes_obs_guidance():
    def broken_factory(**kw):
        raise RuntimeError("backend not found")

    with pytest.raises(VirtualCamError, match="OBS"):
        VirtualCamOutput(W, H, fps=30, camera_factory=broken_factory)


def test_virtualcam_sends_frames_via_factory():
    sent = []

    class FakeCam:
        def send(self, frame):
            sent.append(frame)

        def close(self):
            pass

    cam = VirtualCamOutput(W, H, fps=30, camera_factory=lambda **kw: FakeCam())
    cam.send(np.zeros((H, W, 3), dtype=np.uint8))
    cam.close()
    assert len(sent) == 1
    assert sent[0].shape == (H, W, 3)
```

- [ ] **Step 2: 실패 확인**

Run: `.venv/bin/pytest tests/test_recorder.py -v`
Expected: FAIL — ImportError

- [ ] **Step 3: Recorder 구현**

```python
# src/trackincam/output/recorder.py
"""mp4 녹화. 코덱 실패 시 대체 코덱 자동 선택."""
from pathlib import Path

import cv2
import numpy as np

CODECS = ("avc1", "mp4v")  # H.264 우선, 실패 시 MPEG-4


class Recorder:
    def __init__(self, path: Path | str, width: int, height: int, fps: int):
        self.path = Path(path)
        self.width, self.height = width, height
        self._writer = None
        for codec in CODECS:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(str(self.path), fourcc, fps,
                                     (width, height))
            if writer.isOpened():
                self._writer = writer
                break
            writer.release()
        if self._writer is None:
            raise IOError(f"녹화 파일을 열 수 없음: {self.path}")

    def write(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        if (w, h) != (self.width, self.height):
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height))
        self._writer.write(frame_bgr)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
```

- [ ] **Step 4: VirtualCamOutput 구현**

```python
# src/trackincam/output/virtualcam.py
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
```

- [ ] **Step 5: 통과 확인**

Run: `.venv/bin/pytest tests/test_recorder.py -v`
Expected: 5 passed

주의: `avc1` 코덱은 환경에 따라 없을 수 있음 — 그 경우 `mp4v` 폴백으로 통과해야 정상. 둘 다 실패하면 opencv-python 재설치 확인.

- [ ] **Step 6: Commit**

```bash
git add src/trackincam/output tests/test_recorder.py
git commit -m "feat(output): mp4 녹화 (코덱 폴백) + 가상 카메라 출력"
```

---

### Task 11: pipeline — 처리 스레드 배선

캡처 → 감지 → 추적 → 프레이밍 → 크롭/리사이즈 → 출력(콜백/가상캠/녹화)을 잇는 스레드. 자동/수동 모드 전환의 소유자.

**Files:**
- Create: `src/trackincam/pipeline.py`
- Test: `tests/test_pipeline.py`

- [ ] **Step 1: 실패하는 테스트 작성**

```python
# tests/test_pipeline.py
import time
from types import SimpleNamespace

import numpy as np

from trackincam.capture.latest import LatestFrame
from trackincam.framing.engine import FramingEngine, FramingParams
from trackincam.framing.geometry import Rect
from trackincam.pipeline import Pipeline, crop_frame
from trackincam.tracking.detector import PersonDetector
from trackincam.tracking.tracker import TargetTracker

W, H = 640, 480


def make_pipeline(on_result):
    source = SimpleNamespace(latest=LatestFrame())
    backend = lambda f: []  # 사람 없음 → 와이드 유지
    return Pipeline(
        source=source,
        detector=PersonDetector(every_n=1, backend=backend),
        tracker=TargetTracker(),
        engine=FramingEngine(FramingParams()),
        out_width=320, out_height=180,
        on_result=on_result,
    ), source


def test_crop_frame_resizes_to_output():
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    out = crop_frame(frame, Rect(100, 100, 320, 180), (320, 180))
    assert out.shape == (180, 320, 3)


def test_crop_frame_handles_tiny_rect():
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    out = crop_frame(frame, Rect(0, 0, 0.4, 0.4), (320, 180))  # 1px 미만
    assert out.shape == (180, 320, 3)  # 예외 없이 처리


def test_pipeline_processes_frames_end_to_end():
    results = []
    p, source = make_pipeline(lambda payload: results.append(payload))
    p.start()
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    for _ in range(5):
        source.latest.put(frame)
        time.sleep(0.03)
    p.stop()
    assert results
    payload = results[-1]
    assert payload.out_frame.shape == (180, 320, 3)
    assert payload.crop_rect.w > 0


def test_manual_mode_uses_manual_rect():
    results = []
    p, source = make_pipeline(lambda payload: results.append(payload))
    p.start()
    source.latest.put(np.zeros((H, W, 3), dtype=np.uint8))
    time.sleep(0.05)
    p.enter_manual()
    p.manual.pan(50, 30)
    manual_rect = p.manual.rect
    source.latest.put(np.zeros((H, W, 3), dtype=np.uint8))
    time.sleep(0.05)
    p.stop()
    assert results[-1].crop_rect == manual_rect
```

- [ ] **Step 2: 실패 확인**

Run: `.venv/bin/pytest tests/test_pipeline.py -v`
Expected: FAIL — ImportError

- [ ] **Step 3: 구현**

```python
# src/trackincam/pipeline.py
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
    return cv2.resize(frame[y:y + h, x:x + w], out_size,
                      interpolation=cv2.INTER_LINEAR)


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
    GUI는 Qt 시그널 브리지로 받을 것 (main_window 참고)."""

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
        self.on_output_error = None  # 가상캠/녹화 오류 콜백(선택)
        self.tracking_enabled = True
        self.manual: ManualPtz | None = None
        self.virtualcam = None  # VirtualCamOutput | None
        self.recorder = None    # Recorder | None
        self._lock = threading.Lock()
        self._running = False
        self._seq = -1
        self._frame_size: tuple[int, int] | None = None  # (w, h)

    # --- 모드 전환 (GUI 스레드에서 호출) ---

    def enter_manual(self) -> None:
        w, h = self._frame_size or (1280, 720)
        aspect = self.out_size[0] / self.out_size[1]
        start = self.engine.update(None, w, h, time.monotonic()) \
            if self._frame_size else full_frame_rect(w, h, aspect)
        with self._lock:
            self.manual = ManualPtz(start, w, h)

    def exit_manual(self) -> None:
        with self._lock:
            if self.manual is not None:
                self.engine.snap_to(self.manual.rect)  # 부드러운 이어받기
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
            fh, fw = frame.shape[:2]
            self._frame_size = (fw, fh)

            detections = self.detector.process(frame)
            target = self.tracker.update(detections) \
                if self.tracking_enabled else None

            with self._lock:
                manual = self.manual
            if manual is not None:
                crop = manual.rect
            elif self.tracking_enabled:
                crop = self.engine.update(target, fw, fh, time.monotonic())
            else:
                crop = full_frame_rect(fw, fh,
                                       self.out_size[0] / self.out_size[1])

            out = crop_frame(frame, crop, self.out_size)
            self._send_outputs(out)
            self.on_result(PipelineResult(
                full_frame=frame, detections=detections,
                selected_id=self.tracker.selected_id,
                crop_rect=crop, out_frame=out,
                target_lost=self.tracker.is_lost))

    def _send_outputs(self, out: np.ndarray) -> None:
        with self._lock:
            vcam, rec = self.virtualcam, self.recorder
        for name, sink, call in (("가상 카메라", vcam,
                                  lambda: vcam.send(out)),
                                 ("녹화", rec, lambda: rec.write(out))):
            if sink is None:
                continue
            try:
                call()
            except Exception as e:
                with self._lock:  # 고장난 출력은 분리 (반복 예외 방지)
                    if name == "가상 카메라":
                        self.virtualcam = None
                    else:
                        self.recorder = None
                if self.on_output_error:
                    self.on_output_error(name, str(e))
```

- [ ] **Step 4: 통과 확인**

Run: `.venv/bin/pytest tests/test_pipeline.py -v`
Expected: 4 passed

- [ ] **Step 5: 전체 테스트 회귀 확인**

Run: `.venv/bin/pytest`
Expected: 지금까지 전부 passed (1 skipped 포함 가능)

- [ ] **Step 6: Commit**

```bash
git add src/trackincam/pipeline.py tests/test_pipeline.py
git commit -m "feat: 처리 파이프라인 스레드 (자동/수동 모드, 출력 배선)"
```

---

### Task 12: app/preview — 프리뷰 위젯 (표시 + 클릭/드래그/휠)

GUI 시작. 전체 뷰 위젯: 프레임 표시 + 인식 박스 + 크롭 점선 오버레이, 마우스 이벤트를 **원본 프레임 좌표**로 변환해 시그널로 방출. Qt 위젯이라 단위 테스트 대신 offscreen 스모크 확인.

**Files:**
- Create: `src/trackincam/app/preview.py`

- [ ] **Step 1: 구현**

```python
# src/trackincam/app/preview.py
"""프리뷰 위젯: 전체 뷰(오버레이 포함)와 결과 뷰."""
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from trackincam.framing.geometry import Rect
from trackincam.tracking.types import Detection


def _to_qimage(frame_bgr: np.ndarray) -> QtGui.QImage:
    h, w = frame_bgr.shape[:2]
    rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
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
```

- [ ] **Step 2: offscreen 스모크 확인**

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python - << 'EOF'
import numpy as np
from PySide6 import QtWidgets
from trackincam.app.preview import PreviewWidget, FrameView
from trackincam.framing.geometry import Rect
from trackincam.tracking.types import Detection

app = QtWidgets.QApplication([])
w = PreviewWidget()
w.resize(640, 360)
frame = np.zeros((480, 640, 3), dtype=np.uint8)
w.set_data(frame, [Detection(1, Rect(10, 10, 50, 120), 0.9)], 1,
           Rect(0, 0, 320, 180))
w.show()
w.repaint()
print("preview OK")
EOF
```

Expected: `preview OK` 출력, 예외 없음

- [ ] **Step 3: Commit**

```bash
git add src/trackincam/app/preview.py
git commit -m "feat(app): 프리뷰 위젯 (오버레이 + 클릭/드래그/휠 → 프레임 좌표)"
```

---

### Task 13: app — 컨트롤 패널 + 메인 창 + 진입점

**Files:**
- Create: `src/trackincam/app/controls.py`, `src/trackincam/app/main_window.py`, `src/trackincam/main.py`

- [ ] **Step 1: ControlsPanel 구현**

```python
# src/trackincam/app/controls.py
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
        rtsp_btn.clicked.connect(
            lambda: self.rtsp_edit.text().strip() and
            self.camera_selected.emit(self.rtsp_edit.text().strip()))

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
```

- [ ] **Step 2: MainWindow + 진입점 구현**

```python
# src/trackincam/app/main_window.py
"""메인 창: 위젯 배선 + 파이프라인 수명 관리."""
import datetime
import platform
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
    """처리 스레드 → GUI 스레드 전달용 시그널."""
    result = QtCore.Signal(object)        # PipelineResult
    output_error = QtCore.Signal(str, str)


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
        left.addWidget(self.preview)
        left.addWidget(self.result_view)
        left.setStretchFactor(0, 3)
        left.setStretchFactor(1, 1)
        self.controls = ControlsPanel()
        self.controls.setFixedWidth(300)
        central = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        central.addWidget(left)
        central.addWidget(self.controls)
        self.setCentralWidget(central)
        self.resize(1200, 700)

        # --- 시그널 배선 ---
        self.bridge = ResultBridge()
        self.bridge.result.connect(self._on_result)
        self.bridge.output_error.connect(self._on_output_error)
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
            if self.pipeline.recorder is not None:
                self.pipeline.recorder.close()
            if self.pipeline.virtualcam is not None:
                self.pipeline.virtualcam.close()
            self.pipeline.stop()
            self.pipeline = None
        if self.source is not None:
            self.source.stop()
            self.source = None

    def _connect_camera(self, camera: str) -> None:
        self._teardown()
        self.controls.vcam_btn.setChecked(False)
        self.controls.rec_btn.setChecked(False)
        self.settings.camera = camera
        self.settings.save()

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
            on_result=self.bridge.result.emit,
        )
        self.pipeline.on_output_error = self.bridge.output_error.emit
        self.pipeline.tracking_enabled = self.controls.tracking_check.isChecked()
        self.source.start()
        self.pipeline.start()

    def _refresh_cameras(self) -> None:
        self.controls.set_cameras(list_devices(), self.settings.camera)

    def _current_params(self) -> FramingParams:
        c = self.controls
        w, h = c.out_size
        return FramingParams(aspect=w / h, margin=c.margin, alpha=c.alpha,
                             dead_zone=c.dead_zone,
                             offset_x=c.offset_x, offset_y=c.offset_y)

    # --- GUI 이벤트 ---

    def _on_result(self, r: PipelineResult) -> None:
        self.preview.set_data(r.full_frame, r.detections,
                              r.selected_id, r.crop_rect)
        self.result_view.set_frame(r.out_frame)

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
            p = self._current_params()
            self.pipeline.engine.params = p
        self._save_settings()

    def _on_output_changed(self) -> None:
        # 출력 해상도/fps 변경은 파이프라인 재구성 (가상캠/녹화는 중지됨)
        self._save_settings()
        self._connect_camera(self.settings.camera)

    def _on_virtualcam_toggled(self, on: bool) -> None:
        if self.pipeline is None:
            return
        if not on:
            if self.pipeline.virtualcam is not None:
                self.pipeline.virtualcam.close()
            self.pipeline.virtualcam = None
            return
        w, h = self.controls.out_size
        try:
            self.pipeline.virtualcam = VirtualCamOutput(
                w, h, fps=self.controls.fps)
            self.controls.set_status("가상 카메라 송출 중")
        except VirtualCamError as e:
            self.controls.vcam_btn.setChecked(False)
            QtWidgets.QMessageBox.warning(self, "가상 카메라", str(e))

    def _on_record_toggled(self, on: bool) -> None:
        if self.pipeline is None:
            return
        if not on:
            if self.pipeline.recorder is not None:
                self.pipeline.recorder.close()
                self.controls.set_status("녹화 저장 완료")
            self.pipeline.recorder = None
            return
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = Path(self.settings.save_dir) if self.settings.save_dir \
            else default_save_dir()
        path = save_dir / f"trackincam_{stamp}.mp4"
        w, h = self.controls.out_size
        try:
            self.pipeline.recorder = Recorder(path, w, h,
                                              fps=self.controls.fps)
            self.controls.set_status(f"녹화 중: {path.name}")
        except IOError as e:
            self.controls.rec_btn.setChecked(False)
            QtWidgets.QMessageBox.warning(self, "녹화", str(e))

    def _on_output_error(self, name: str, message: str) -> None:
        self.controls.set_status(f"{name} 오류: {message}")
        if name == "가상 카메라":
            self.controls.vcam_btn.setChecked(False)
        else:
            self.controls.rec_btn.setChecked(False)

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
        self._save_settings()
        self._teardown()
        event.accept()
```

```python
# src/trackincam/main.py
"""TrackinCam 진입점."""
import sys

from PySide6 import QtWidgets

from trackincam.app.main_window import MainWindow
from trackincam.settings import AppSettings


def main() -> int:
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("TrackinCam")
    win = MainWindow(AppSettings.load())
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 3: offscreen 스모크 확인** (카메라가 없어도 창이 뜨고 죽지 않아야 함)

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python - << 'EOF'
from PySide6 import QtCore, QtWidgets
from trackincam.app.main_window import MainWindow
from trackincam.settings import AppSettings

app = QtWidgets.QApplication([])
win = MainWindow(AppSettings(camera="99"))  # 없는 카메라 → 상태 표시만
win.show()
QtCore.QTimer.singleShot(2000, app.quit)
app.exec()
win.close()
print("main window OK")
EOF
```

Expected: `main window OK` (예외/크래시 없음. "카메라를 열 수 없음" 상태는 정상)

- [ ] **Step 4: 실제 실행 확인**

Run: `.venv/bin/python -m trackincam.main`
Expected: 창이 뜨고, 내장 카메라 선택 시 전체 뷰 + 결과 뷰에 영상 표시 (최초 실행 시 YOLO 모델 다운로드로 몇 초 지연)

- [ ] **Step 5: 전체 테스트 회귀 확인**

Run: `.venv/bin/pytest`
Expected: 전부 passed (1 skipped 가능)

- [ ] **Step 6: Commit**

```bash
git add src/trackincam/app src/trackincam/main.py
git commit -m "feat(app): 컨트롤 패널 + 메인 창 + 진입점"
```

---

### Task 14: Mac 실기 검증 + README

**Files:**
- Create: `README.md`

- [ ] **Step 1: Mac 실기 검증 체크리스트 수행**

`.venv/bin/python -m trackincam.main` 실행 후 하나씩 확인. 실패 항목은 즉시 수정 후 재확인:

1. 내장/USB 카메라가 목록에 나오고 선택하면 영상이 뜬다
2. 사람이 화면에 들어오면 초록 박스 + 크롭 점선이 따라온다
3. 결과 뷰가 사람 중심으로 크롭되어 나온다 (덜덜 떨리지 않아야 함)
4. 두 명 이상일 때 클릭으로 대상 전환된다
5. 줌 여백/속도/오프셋 슬라이더가 실시간 반영되고, 입력/출력 해상도·fps 변경이 적용된다
6. 수동 PTZ ON → 드래그/휠 조작, OFF → 자동 트래킹이 부드럽게 복귀한다
7. 화면 밖으로 나가면 2초 후 천천히 와이드로 복귀, 재등장 시 재추적한다
8. 가상 카메라 시작 → 다른 앱(Zoom, 브라우저 카메라 테스트 페이지 등)에서 "OBS Virtual Camera" 선택 시 트래킹 화면이 나온다 (OBS 미설치면 안내 다이얼로그 확인)
9. 녹화 시작/중지 → `~/Movies/TrackinCam/`의 mp4가 정상 재생된다
10. RTSP 주소 연결이 동작한다 (IP 카메라가 없으면 휴대폰 RTSP 송출 앱이나 공개 테스트 스트림으로 확인, 그것도 불가하면 "미검증"으로 기록)
11. 앱 재시작 시 슬라이더/카메라 설정이 복원된다

- [ ] **Step 2: README.md 작성**

```markdown
# TrackinCam

카메라 속 사람을 자동 인식해 따라가는 **크롭 방식 디지털 트래킹 카메라** 앱.
고정 카메라(웹캠/RTSP)만으로 "나를 따라오는 카메라"를 만들어,
**가상 카메라**(Zoom/Meet/OBS용)와 **mp4 녹화**로 출력합니다.

## 설치

```bash
python3 -m venv .venv
.venv/bin/pip install -e .
```

가상 카메라 출력에는 **OBS Studio 26.1+** 설치가 필요합니다
(https://obsproject.com — 설치 후 OBS에서 '가상 카메라 시작'을 한 번
눌렀다 끄면 드라이버가 등록됩니다).

## 실행

```bash
.venv/bin/python -m trackincam.main
```

## 사용법

- **카메라**: 목록에서 선택하거나 RTSP 주소 입력 후 연결
- **대상 선택**: 화면에 사람이 여러 명이면 원하는 사람을 클릭
- **미세 조정**: 줌 여백 / 따라가는 속도 / 떨림 무시 / 상하좌우 오프셋 슬라이더
- **수동 PTZ**: 토글 후 드래그로 이동, 휠로 줌. 해제하면 자동 트래킹 복귀
- **가상 카메라**: 시작 후 다른 앱에서 "OBS Virtual Camera" 선택
- **녹화**: `~/Movies/TrackinCam/`(Mac) / `~/Videos/TrackinCam/`(Windows)에 저장

## 개발

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest                      # 단위 테스트
TRACKINCAM_IT=1 .venv/bin/pytest      # YOLO 포함 통합 테스트
```

## Windows 검증 체크리스트 (미검증 — Windows 머신에서 확인 필요)

- [ ] `list_devices()`가 DirectShow로 카메라를 찾는가
- [ ] 가상 카메라가 OBS Virtual Camera 드라이버로 시작되는가
- [ ] mp4 녹화 코덱(avc1/mp4v)이 동작하는가
- [ ] 한글 경로(사용자 폴더)에서 녹화 저장이 되는가
- [ ] PySide6 창/폰트가 깨지지 않는가
```

- [ ] **Step 3: 검증 결과 기록**

Step 1 체크리스트 결과(통과/수정/미검증)를 커밋 메시지 본문에 기록.

- [ ] **Step 4: 최종 전체 테스트**

Run: `.venv/bin/pytest`
Expected: 전부 passed

- [ ] **Step 5: Commit**

```bash
git add README.md
git commit -m "docs: README (설치/사용법/Windows 검증 체크리스트)

Mac 실기 검증 결과: <체크리스트 결과 요약>"
```

---

## 실행 순서 요약

Task 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 10 → 11 → 12 → 13 → 14
(2~10은 서로 독립적인 부분이 많지만, 위 순서가 의존성을 만족하는 가장 단순한 경로)
