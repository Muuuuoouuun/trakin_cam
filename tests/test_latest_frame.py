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
