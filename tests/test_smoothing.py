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


def test_creeping_target_is_still_tracked_over_time():
    s = make_smoother(alpha=0.3, dead_zone=0.02)  # dz = 38.4px
    s.update(Rect(0, 100, 640, 360), FRAME_W, FRAME_H)
    out = None
    for i in range(1, 121):  # 10px씩 총 1200px 이동
        out = s.update(Rect(10.0 * i, 100, 640, 360), FRAME_W, FRAME_H)
    # 데드존 양자화만큼 뒤처질 수는 있어도 계속 따라가야 함
    assert out.x > 1000


def test_reset_snaps_next_update():
    s = make_smoother()
    s.update(Rect(0, 0, 640, 360), FRAME_W, FRAME_H)
    s.reset()
    desired = Rect(500, 300, 640, 360)
    assert s.update(desired, FRAME_W, FRAME_H) == desired
