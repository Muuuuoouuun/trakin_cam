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
    # 축소 경로에서도 종횡비 유지
    assert abs(crop.w / crop.h - ASPECT) < 1e-6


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
    # 16:9 프레임에 16:9 종횡비 → 가로가 꽉 차고 중앙 배치
    assert r.w == FRAME_W
    assert abs(r.cx - FRAME_W / 2) < 1e-6


def test_degenerate_target_falls_back_to_full_frame():
    wide = full_frame_rect(FRAME_W, FRAME_H, ASPECT)
    zero_h = Rect(900, 400, 120, 0)
    nan_w = Rect(900, 400, float("nan"), 280)
    for bad in (zero_h, nan_w):
        crop = crop_for_target(bad, FRAME_W, FRAME_H, ASPECT, margin=1.5,
                               offset_x=0.0, offset_y=0.0)
        assert crop == wide


def test_is_degenerate():
    from trackincam.framing.geometry import is_degenerate
    assert not is_degenerate(Rect(0, 0, 10, 10))
    assert is_degenerate(Rect(0, 0, 0, 10))
    assert is_degenerate(Rect(0, 0, 10, -1))
    assert is_degenerate(Rect(0, 0, float("nan"), 10))
