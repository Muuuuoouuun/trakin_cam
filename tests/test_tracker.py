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


def test_auto_selected_target_reacquires_after_id_churn():
    # 자동 선택된 대상이 나갔다가 '새 id'로 재등장(ByteTrack id churn) → 자동 재획득
    t = TargetTracker(grace_updates=2)
    t.update([det(1, 100, 100)])
    for _ in range(3):
        t.update([])  # grace 초과 → 자동 선택은 잠금 해제
    out = t.update([det(99, 500, 300)])
    assert out == Rect(500, 300, 100, 250)
    assert t.selected_id == 99


def test_pinned_target_stays_locked_after_id_churn():
    # 클릭으로 고정한 대상은 소실돼도 다른 사람에게 점프하지 않음
    t = TargetTracker(grace_updates=2)
    t.update([det(1, 100, 100), det(2, 500, 100, w=150, h=400)])
    assert t.select_at(150, 200) == 1  # id=1 고정
    for _ in range(4):
        out = t.update([det(2, 500, 100, w=150, h=400)])  # id=1 계속 미검출
    assert out is None
    assert t.selected_id == 1
    assert t.is_lost
