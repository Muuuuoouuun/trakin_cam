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


def test_zoom_noop_on_frame_smaller_than_min_width():
    ptz = ManualPtz(Rect(0, 0, 120, 90), 120.0, 90.0)  # 프레임이 MIN_W보다 작음
    before = ptz.rect
    for _ in range(5):
        ptz.zoom(2.0)
        ptz.zoom(0.5)
    after = ptz.rect
    assert after.w <= 120.0 + 1e-6 and after.h <= 90.0 + 1e-6
    assert abs(after.w / after.h - before.w / before.h) < 1e-6


def test_zoom_anchor_outside_crop_stays_valid():
    ptz = make_ptz()  # 크롭 (640,360,640,360)
    ptz.zoom(1.5, anchor_x=10.0, anchor_y=10.0)   # 크롭 밖(프레임 안) 앵커
    r = ptz.rect
    assert r.x >= 0 and r.y >= 0
    assert r.x + r.w <= FRAME_W + 1e-6 and r.y + r.h <= FRAME_H + 1e-6
    assert abs(r.w / r.h - 16 / 9) < 1e-6


def test_zoom_invalid_factor_is_noop():
    ptz = make_ptz()
    before = ptz.rect
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        assert ptz.zoom(bad) == before
