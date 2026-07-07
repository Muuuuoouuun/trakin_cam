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


def test_alpha_restored_after_wide_return():
    e = make_engine(hold_sec=2.0, wide_alpha=0.05)
    target = Rect(900, 400, 120, 280)
    e.update(target, FRAME_W, FRAME_H, now=0.0)
    for i in range(10):  # 소실 → 와이드 복귀 경로 (wide_alpha/dz=0 사용)
        e.update(None, FRAME_W, FRAME_H, now=3.0 + i * 0.033)
    # 대상 재등장 → 다음 프레임부터 원래 속도(alpha)로 복원되어야 함
    e.update(target, FRAME_W, FRAME_H, now=4.0)
    assert e._smoother.alpha == e.params.alpha
    assert e._smoother.dead_zone == e.params.dead_zone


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


def test_degenerate_target_treated_as_lost():
    # 비정상 bbox(감지기 노이즈)는 '봤다'가 아니라 '소실'로 취급해야 한다.
    # (아니면 2초 홀드를 건너뛰고 일반 속도로 와이드 줌아웃하는 화면 튐 발생)
    e = make_engine(hold_sec=2.0)
    target = Rect(900, 400, 120, 280)
    held = e.update(target, FRAME_W, FRAME_H, now=0.0)
    bad = Rect(900, 400, 120, 0)
    out = e.update(bad, FRAME_W, FRAME_H, now=1.0)   # hold 이내 → 자리 유지
    assert out == held
    out2 = e.update(bad, FRAME_W, FRAME_H, now=5.0)  # hold 초과 → 와이드 복귀 시작
    assert out2 != held
