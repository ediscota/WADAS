from collections import deque

import pytest

from wadas.ai.npu_exporter import average_utilization


def test_average_utilization_covers_the_last_30_seconds_only():
    readings = deque()
    busy_us = 0
    assert average_utilization(readings, 0.0, busy_us) is None  # one reading is not enough
    for second in range(2, 62, 2):  # 50 % busy for 30 s, then 10 %
        busy_us += 1_000_000 if second <= 30 else 200_000
        average = average_utilization(readings, float(second), busy_us)
        if second == 30:
            assert average == pytest.approx(50.0)
    assert average == pytest.approx(10.0)
    assert len(readings) <= 17


def test_average_utilization_starts_again_after_a_reset_of_the_counter():
    readings = deque()
    average_utilization(readings, 0.0, 5_000_000)
    assert average_utilization(readings, 2.0, 0) is None
    assert average_utilization(readings, 4.0, 1_000_000) == pytest.approx(50.0)


def test_average_utilization_is_a_percentage():
    readings = deque()
    average_utilization(readings, 0.0, 0)
    assert average_utilization(readings, 1.0, 1_100_000) == 100.0  # timing jitter
