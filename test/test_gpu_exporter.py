from collections import deque
from pathlib import Path
from unittest.mock import patch

import pytest

from wadas.ai import gpu_exporter
from wadas.ai.gpu_exporter import (
    FrequencySource,
    IdleSource,
    average_busy,
    busy_percent,
    find_frequency_source,
    find_idle_source,
    sample_load,
    sample_utilization,
    utilization_percent,
)


def write(path: Path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(content))


@pytest.fixture
def render_node(tmp_path):
    return tmp_path / "renderD128"


def test_finds_i915_counters_in_the_gt0_directory(render_node):
    card = render_node / "device/drm/card0"
    write(card / "gt/gt0/rps_act_freq_mhz", 300)
    write(card / "gt/gt0/rps_max_freq_mhz", 1550)
    source = find_frequency_source(render_node)
    assert source == FrequencySource(
        "i915", card / "gt/gt0/rps_act_freq_mhz", card / "gt/gt0/rps_max_freq_mhz"
    )


def test_finds_i915_counters_in_the_legacy_card_directory(render_node):
    card = render_node / "device/drm/card1"
    write(card / "gt_act_freq_mhz", 300)
    write(card / "gt_max_freq_mhz", 1550)
    assert find_frequency_source(render_node).actual == card / "gt_act_freq_mhz"


def test_finds_xe_counters(render_node):
    freq = render_node / "device/tile0/gt0/freq0"
    write(freq / "act_freq", 400)
    write(freq / "max_freq", 2000)
    assert find_frequency_source(render_node) == FrequencySource(
        "xe", freq / "act_freq", freq / "max_freq"
    )


def test_no_counters(render_node):
    write(render_node / "device/power/runtime_active_time", 123)
    assert find_frequency_source(render_node) is None


def test_a_missing_maximum_is_not_a_source(render_node):
    write(render_node / "device/tile0/gt0/freq0/act_freq", 400)
    assert find_frequency_source(render_node) is None


@pytest.mark.parametrize(
    "readings, maximum, expected",
    [
        ([0, 0, 0], 1550, 0.0),
        ([1550, 1550], 1550, 100.0),
        ([0, 1000], 2000, 25.0),
        ([3000], 2000, 100.0),  # never above 100
        ([500], 0, 0.0),  # no usable maximum
        ([], 1550, 0.0),
    ],
)
def test_utilization_percent(readings, maximum, expected):
    assert utilization_percent(readings, maximum) == expected


def test_idle_and_busy_gpu_read_differently(render_node):
    freq = render_node / "device/tile0/gt0/freq0"
    write(freq / "max_freq", 1000)
    source = FrequencySource("xe", freq / "act_freq", freq / "max_freq")
    with patch.object(gpu_exporter.time, "sleep"):
        write(freq / "act_freq", 0)
        idle = sample_utilization(source, samples=4)
        write(freq / "act_freq", 900)
        busy = sample_utilization(source, samples=4)
    assert idle == 0.0
    assert busy == 90.0


def test_finds_the_i915_idle_residency_in_the_gt0_directory(render_node):
    card = render_node / "device/drm/card0"
    write(card / "gt/gt0/rc6_residency_ms", 5000)
    assert find_idle_source(render_node) == IdleSource("i915", card / "gt/gt0/rc6_residency_ms")


def test_finds_the_i915_idle_residency_in_the_legacy_directory(render_node):
    card = render_node / "device/drm/card1"
    write(card / "power/rc6_residency_ms", 5000)
    assert find_idle_source(render_node).residency == card / "power/rc6_residency_ms"


def test_finds_the_xe_idle_residency(render_node):
    path = render_node / "device/tile0/gt0/gtidle/idle_residency_ms"
    write(path, 7000)
    assert find_idle_source(render_node) == IdleSource("xe", path)


def test_no_idle_residency(render_node):
    write(render_node / "device/tile0/gt0/freq0/act_freq", 400)
    assert find_idle_source(render_node) is None


@pytest.mark.parametrize(
    "before, after, elapsed, expected",
    [
        (1000, 3000, 2.0, 0.0),  # idle the whole time
        (1000, 1000, 2.0, 100.0),  # never idle
        (1000, 2500, 2.0, 25.0),  # idle 1.5 s of 2
        (1000, 3100, 2.0, 0.0),  # more idle than elapsed (timing jitter): never below 0
        (3000, 1000, 2.0, 0.0),  # counter reset
        (1000, 2000, 0.0, 0.0),  # no time
    ],
)
def test_busy_percent(before, after, elapsed, expected):
    assert busy_percent(before, after, elapsed) == pytest.approx(expected)


def test_sample_load_reads_the_load_and_the_busy_share_together(render_node):
    freq = render_node / "device/tile0/gt0/freq0"
    write(freq / "max_freq", 1000)
    write(freq / "act_freq", 500)
    residency = render_node / "device/tile0/gt0/gtidle/idle_residency_ms"
    write(residency, 1000)
    source = FrequencySource("xe", freq / "act_freq", freq / "max_freq")
    idle = IdleSource("xe", residency)
    clock = iter([10.0, 12.0])  # 2 s between the two readings of the counter
    with (
        patch.object(gpu_exporter.time, "sleep", lambda seconds: write(residency, 2500)),
        patch.object(gpu_exporter.time, "monotonic", lambda: next(clock)),
    ):
        utilization, busy = sample_load(source, idle, samples=2)
    assert utilization == 50.0
    assert busy == pytest.approx(25.0)  # idle 1.5 s of 2


def test_sample_load_without_an_idle_counter(render_node):
    freq = render_node / "device/tile0/gt0/freq0"
    write(freq / "max_freq", 1000)
    write(freq / "act_freq", 100)
    source = FrequencySource("xe", freq / "act_freq", freq / "max_freq")
    with patch.object(gpu_exporter.time, "sleep"):
        assert sample_load(source, None, samples=2) == (10.0, None)


def test_average_busy_covers_the_last_30_seconds_only():
    readings = deque()
    idle = 0
    assert average_busy(readings, 0.0, idle) is None  # one reading is not enough
    for second in range(1, 61):  # never idle for 30 s, then idle 3/4 of the time
        idle += 0 if second <= 30 else 750
        busy = average_busy(readings, float(second), idle)
        if second == 30:
            assert busy == pytest.approx(100.0)
        if second == 45:
            assert busy == pytest.approx(62.5)  # half of the window at 100, half at 25
    assert busy == pytest.approx(25.0)
    assert len(readings) <= 32


def test_average_busy_starts_again_after_a_reset_of_the_counter():
    readings = deque()
    average_busy(readings, 0.0, 9000)
    assert average_busy(readings, 1.0, 0) is None
    assert average_busy(readings, 2.0, 500) == pytest.approx(50.0)
