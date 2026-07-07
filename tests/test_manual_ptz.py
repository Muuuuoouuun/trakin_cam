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
