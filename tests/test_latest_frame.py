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


def test_empty_slot_get_blocks_until_timeout():
    # 빈 슬롯에서 즉시 반환하면 소비자 루프가 바쁜 대기(CPU 스핀)에 빠짐
    import time
    slot = LatestFrame()
    t0 = time.monotonic()
    frame, _ = slot.get(last_seq=-1, timeout=0.2)
    assert frame is None
    assert time.monotonic() - t0 >= 0.15
