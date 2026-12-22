# Description: Standalone Prometheus exporter for integrated-GPU load, run on Ray cluster
# nodes. Consumed by wadas.ai.schedulers.
#
# The load is estimated from the actual GPU frequency relative to its maximum: it is 0 while
# the GPU is idle and grows towards 100 as the GPU works harder. The "runtime active time" of
# the device is deliberately not used: it only says whether the GPU is powered, so it reads the
# same for an idle and for a saturated GPU.
#
# The frequency is only an estimate: it follows the governor, not the work. The exporter also
# exposes `gpu_busy_percent`, the share of the time the GPU was not idle, from the idle residency
# counter of the driver (the time spent in the lowest power state, as the busy time of the NPU):
# busy = 100 * (1 - idle time / elapsed time). It counts every engine of the GPU, not only the
# one that runs the models, and it is 0 when nothing runs. Over one second it swings with the
# content of the frames (the classification only runs when there is an animal), so the same share
# is also exposed over the last 30 s, as `gpu_busy_percent_30s`.

import argparse
import logging
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from prometheus_client import Gauge, start_http_server

logger = logging.getLogger(__name__)

DEFAULT_PORT = 8002
DEFAULT_RENDER_NODE = "/sys/class/drm/renderD128"
DEFAULT_SAMPLING_PERIOD = 1.0  # seconds
SAMPLES_PER_PERIOD = 10  # the frequency is sampled this many times per period and averaged
AVERAGE_WINDOW = 30.0  # seconds of the averaged metric (LIVE_WINDOW in wadas.ai.schedulers)

gpu_utilization_metric = Gauge(
    "gpu_utilization", "GPU load estimated from its actual frequency (0-100 %)", ["empty"]
)
gpu_busy_metric = Gauge(
    "gpu_busy_percent", "Share of the time the GPU was not idle, from its idle residency", ["empty"]
)
gpu_busy_avg_metric = Gauge(
    "gpu_busy_percent_30s", "Share of the last 30 s the GPU was not idle", ["empty"]
)


@dataclass(frozen=True)
class FrequencySource:
    driver: str
    actual: Path  # actual GPU frequency, MHz
    maximum: Path  # maximum GPU frequency, MHz


def find_frequency_source(render_node: Path) -> FrequencySource | None:
    """Locate the frequency counters of the GPU behind a DRM render node, or None."""
    device = render_node / "device"

    # i915 (e.g. Intel UHD 770): under the card directory, in the gt0 subdirectory on recent
    # kernels or directly in the card directory on older ones.
    for card in sorted((device / "drm").glob("card*")):
        for actual, maximum in (
            (card / "gt/gt0/rps_act_freq_mhz", card / "gt/gt0/rps_max_freq_mhz"),
            (card / "gt_act_freq_mhz", card / "gt_max_freq_mhz"),
        ):
            if actual.exists() and maximum.exists():
                return FrequencySource("i915", actual, maximum)

    # xe (e.g. Intel Arc graphics of Core Ultra): under the PCI device, render GT of tile 0.
    freq = device / "tile0/gt0/freq0"
    if (freq / "act_freq").exists() and (freq / "max_freq").exists():
        return FrequencySource("xe", freq / "act_freq", freq / "max_freq")
    return None


@dataclass(frozen=True)
class IdleSource:
    driver: str
    residency: Path  # cumulative time spent idle (lowest power state), milliseconds


def find_idle_source(render_node: Path) -> IdleSource | None:
    """Locate the idle residency counter of the GPU behind a DRM render node, or None."""
    device = render_node / "device"

    # i915: RC6 residency, in the gt0 subdirectory on recent kernels or in the card directory
    # (power/) on older ones.
    for card in sorted((device / "drm").glob("card*")):
        for residency in (card / "gt/gt0/rc6_residency_ms", card / "power/rc6_residency_ms"):
            if residency.exists():
                return IdleSource("i915", residency)

    # xe: idle residency of the render GT of tile 0
    residency = device / "tile0/gt0/gtidle/idle_residency_ms"
    if residency.exists():
        return IdleSource("xe", residency)
    return None


def busy_percent(idle_before_ms, idle_after_ms, elapsed_s) -> float:
    """Share of `elapsed_s` seconds the GPU was not idle, as 0-100, from two readings of its idle
    residency. A counter that went backwards (reset) or no elapsed time reads as 0."""
    if elapsed_s <= 0 or idle_after_ms < idle_before_ms:
        return 0.0
    idle_fraction = (idle_after_ms - idle_before_ms) / (elapsed_s * 1000.0)
    return max(0.0, min(100.0, 100.0 * (1.0 - idle_fraction)))


def average_busy(readings: deque, now: float, idle_ms: int) -> float | None:
    """Share of the last AVERAGE_WINDOW seconds the GPU was not idle, as 0-100. `readings` holds
    the past (time, idle residency) pairs and is updated with this one. None until there are two."""
    if readings and idle_ms < readings[-1][1]:
        readings.clear()  # the counter was reset
    readings.append((now, idle_ms))
    # The oldest pair kept is the last one at least a window old
    while len(readings) > 2 and now - readings[1][0] >= AVERAGE_WINDOW:
        readings.popleft()
    elapsed = now - readings[0][0]
    return busy_percent(readings[0][1], idle_ms, elapsed) if elapsed > 0 else None


def read_ms(path: Path) -> int:
    return int(path.read_text().strip())


def read_mhz(path: Path) -> int:
    return int(path.read_text().strip())


def utilization_percent(readings_mhz, max_mhz) -> float:
    """Mean of the frequency readings relative to the maximum frequency, as 0-100."""
    if not readings_mhz or max_mhz <= 0:
        return 0.0
    mean = sum(readings_mhz) / len(readings_mhz)
    return max(0.0, min(100.0, 100.0 * mean / max_mhz))


def sample_utilization(
    source: FrequencySource,
    sampling_period: float = DEFAULT_SAMPLING_PERIOD,
    samples: int = SAMPLES_PER_PERIOD,
) -> float:
    """Average the actual frequency over one sampling period and return the load (0-100)."""
    readings = []
    for _ in range(samples):
        readings.append(read_mhz(source.actual))
        time.sleep(sampling_period / samples)
    return utilization_percent(readings, read_mhz(source.maximum))


def sample_load(
    source: FrequencySource,
    idle: IdleSource | None,
    sampling_period: float = DEFAULT_SAMPLING_PERIOD,
    samples: int = SAMPLES_PER_PERIOD,
) -> tuple[float, float | None]:
    """(load from the frequency, share of the time busy) over one sampling period, taken together.
    The second is None without an idle residency counter."""
    start = time.monotonic()
    idle_before = read_ms(idle.residency) if idle else None
    utilization = sample_utilization(source, sampling_period, samples)
    if idle is None:
        return utilization, None
    elapsed = time.monotonic() - start
    return utilization, busy_percent(idle_before, read_ms(idle.residency), elapsed)


def expose_metrics(
    source: FrequencySource,
    sampling_period: float = DEFAULT_SAMPLING_PERIOD,
    port: int = DEFAULT_PORT,
    idle: IdleSource | None = None,
):
    """Start the HTTP server exposing the GPU load and loop forever."""
    start_http_server(port)
    logger.info(
        "GPU metrics exporter (%s%s) listening on port %d",
        source.driver,
        ", with idle residency" if idle else "",
        port,
    )
    readings = deque()
    while True:
        utilization, busy = sample_load(source, idle, sampling_period)
        gpu_utilization_metric.labels(empty="").set(utilization)
        if busy is not None:
            gpu_busy_metric.labels(empty="").set(busy)
            average = average_busy(readings, time.monotonic(), read_ms(idle.residency))
            if average is not None:
                gpu_busy_avg_metric.labels(empty="").set(average)
        logger.debug("GPU load %.1f%%, busy %s", utilization, busy)


def main():
    parser = argparse.ArgumentParser(description="GPU load Prometheus exporter")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--render-node", default=DEFAULT_RENDER_NODE)
    parser.add_argument("--sampling-period", type=float, default=DEFAULT_SAMPLING_PERIOD)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    source = find_frequency_source(Path(args.render_node))
    if source is None:
        parser.error(f"no GPU frequency counters found under {args.render_node}/device")
    idle = find_idle_source(Path(args.render_node))
    if idle is None:
        logger.warning("No idle residency counter found: gpu_busy_percent will not be exposed")
    expose_metrics(source, args.sampling_period, args.port, idle)


if __name__ == "__main__":
    main()
