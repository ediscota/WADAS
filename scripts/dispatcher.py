# Description: Prototype of a WADAS pipeline spread over the whole cluster: warm model workers on
# every device, a registry of the work in flight, and a scheduler that picks a worker for every
# detection and classification call. Used by run_camera_test.py --dispatcher.

"""Dispatcher prototype (see specifica_prototipo_dispatcher.md).

WADAS code is not changed. AiModel only uses four things of its DetectionPipeline:
run_detection, classify, filter_animal_detections and animal_class_idx. DispatchedPipeline offers
the same four, and every run_detection or classify call goes to the worker that the scheduler
chooses at that moment. Several items run in parallel, each in its own thread, through the
unchanged AiModel methods (process_image, classify, process_video_offline).

Workers are Ray actors, one per device and role, created once with their model loaded. The
registry counts, for every worker, the calls in flight and the seconds of work they represent;
a worker takes at most `slots` calls at a time, the rest wait in the WADAS queue.
"""

import itertools
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

ROLES = ("DETECTION", "CLASSIFICATION")
POLICIES = ("round_robin", "least_loaded", "cost")
# Where the cost policy takes the wait of a worker from: "static" counts the work it has in
# flight (registry) at the seconds per item of the profile; "live" estimates it from the
# utilisation of the device read from the node exporters, a second or so old.
STATES = ("static", "live")
MAX_UTILISATION = 0.95
# (time weight, energy weight) of the cost policy, by use case (fixed before start-up)
WEIGHTS = {"ACTUATOR": (1.0, 0.0), "CRITICAL": (1.0, 1.0), "MONITORING": (0.3, 1.0)}


@dataclass
class Worker:
    name: str  # "wadas1:NPU:DETECTION"
    host: str
    device: str
    role: str
    seconds_per_item: float
    joules_per_item: float
    actor: object = None
    in_flight: int = 0
    calls: int = 0
    items: int = 0
    busy_s: float = 0.0

    @property
    def device_key(self):
        return f"{self.host}:{self.device}"


def workers_from_profile(profile, roles=ROLES, exclude=()):
    """Workers for every device and role of a steady-state profile {"host:DEVICE": {ROLE: {s, J}}}.
    `exclude` lists "host:DEVICE" or "host:DEVICE:ROLE" to leave out."""
    workers = []
    for key, by_role in sorted(profile.items()):
        host, _, device = key.partition(":")
        for role in roles:
            m = by_role.get(role)
            name = f"{key}:{role}"
            if not m or m.get("s") is None or m.get("J") is None:
                continue
            if key in exclude or name in exclude:
                continue
            workers.append(Worker(name, host, device, role, float(m["s"]), float(m["J"])))
    return workers


# Utilisation exporters of the nodes (see wadas/ai/gpu_exporter.py and npu_exporter.py):
# device -> (port, metric), a percentage 0-100.
EXPORTERS = {"NPU": (8000, "npu_utilization"), "GPU": (8002, "gpu_utilization")}
_METRIC_LINE = re.compile(r"^([A-Za-z0-9_]+)\{[^}]*\}\s+([0-9.eE+-]+)", re.M)


def parse_metric(text, name):
    """The value of metric `name` in a Prometheus text, or None."""
    for metric, value in _METRIC_LINE.findall(text):
        if metric == name:
            return float(value)
    return None


def fetch_utilisation(ip, device, timeout=1.0):
    """Utilisation 0-1 of a device of the node at `ip`, or None if it cannot be read."""
    import requests

    port, name = EXPORTERS[device]
    try:
        response = requests.get(f"http://{ip}:{port}/metrics", timeout=timeout)
        response.raise_for_status()
    except requests.RequestException:
        return None
    value = parse_metric(response.text, name)
    return None if value is None else min(max(value / 100.0, 0.0), 1.0)


class LiveMetrics:
    """Utilisation of every device, read from the node exporters by a background thread every
    `period` seconds, so that a scheduling decision never waits for the network.

    `devices` is {"host:DEVICE": ip}. `fetch(ip, device)` returns the utilisation 0-1 or None
    (a device that cannot be read keeps its last value and counts as a failure)."""

    def __init__(self, devices, period=1.0, fetch=fetch_utilisation, clock=time.monotonic):
        self.devices = dict(devices)
        self.period = period
        self.fetch = fetch
        self.clock = clock
        self.values = {}  # device key -> (utilisation, time of the reading)
        self.polls = 0
        self.failures = 0
        self._stop = threading.Event()
        self._thread = None
        self._pool = ThreadPoolExecutor(max_workers=max(1, len(self.devices)))

    def poll_once(self):
        """Read every device once, in parallel."""
        keys = list(self.devices)
        readings = list(
            self._pool.map(lambda k: self.fetch(self.devices[k], k.rpartition(":")[2]), keys)
        )
        now = self.clock()
        for key, value in zip(keys, readings):
            self.polls += 1
            if value is None:
                self.failures += 1
            else:
                self.values[key] = (value, now)

    def utilisation(self, device_key):
        """The last utilisation read for the device (0 until the first reading)."""
        return self.values.get(device_key, (0.0, None))[0]

    def age(self, device_key):
        """Seconds since the last reading of the device, or None if never read."""
        stamp = self.values.get(device_key, (0.0, None))[1]
        return None if stamp is None else self.clock() - stamp

    def start(self):
        self.poll_once()  # the first decisions already see the devices
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self):
        while not self._stop.wait(self.period):
            self.poll_once()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        self._pool.shutdown(wait=False)


class Registry:
    """Calls in flight per worker and seconds of work in flight per device, under one lock.

    `acquire` blocks until the policy finds a worker of the role with a free slot, reserves it
    and returns it; `release` frees it. The work in flight of a device sums all its workers: a
    GPU running detection and classification is one device."""

    def __init__(
        self, workers, policy, slots=2, weights=(1.0, 1.0), clock=time.monotonic,
        state="static", live=None,
    ):  # fmt: skip
        if policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
        if state not in STATES:
            raise ValueError(f"state must be one of {STATES}, got {state!r}")
        if state == "live" and (policy != "cost" or live is None):
            raise ValueError("state 'live' needs the cost policy and a LiveMetrics")
        self.workers = workers
        self.policy = policy
        self.state = state
        self.live = live
        self.slots = slots
        self.weights = weights
        self.clock = clock
        self.condition = threading.Condition()
        self.work_s = {w.device_key: 0.0 for w in workers}  # seconds of work in flight
        self.calls_on_device = {w.device_key: 0 for w in workers}
        self.round_robin = {role: itertools.cycle([w for w in workers if w.role == role])
                            for role in ROLES}  # fmt: skip
        self.refs = {}
        for role in ROLES:
            mine = [w for w in workers if w.role == role]
            if mine:
                # References that make the two terms of the cost comparable: the slowest and the
                # most expensive worker of the role are worth 1.
                self.refs[role] = (max(w.seconds_per_item for w in mine),
                                   max(w.joules_per_item for w in mine))  # fmt: skip

    def candidates(self, role):
        return [w for w in self.workers if w.role == role and w.in_flight < self.slots]

    def wait(self, worker, n_items):
        """Expected seconds until n_items are done on this worker.

        static: the seconds of work in flight on its device (what this dispatcher sent and has
        not got back) plus the items. live: the items, slowed down by how busy the device is
        right now: s / (1 - u), as a queue gets longer when its server is busier."""
        own = n_items * worker.seconds_per_item
        if self.state == "live":
            busy = min(self.live.utilisation(worker.device_key), MAX_UTILISATION)
            return own / (1.0 - busy)
        return self.work_s[worker.device_key] + own

    def cost(self, worker, n_items):
        """Expected completion time and energy of n_items on this worker, weighted."""
        t_ref, j_ref = self.refs[worker.role]
        wait = self.wait(worker, n_items)
        energy = n_items * worker.joules_per_item
        w_time, w_energy = self.weights
        return w_time * wait / t_ref + w_energy * energy / j_ref

    def choose(self, role, n_items):
        """The worker the policy picks among those with a free slot, or None."""
        free = self.candidates(role)
        if not free:
            return None
        if self.policy == "round_robin":
            for _ in range(len(self.workers)):
                worker = next(self.round_robin[role])
                if worker in free:
                    return worker
        if self.policy == "least_loaded":
            return min(free, key=lambda w: (self.calls_on_device[w.device_key], w.in_flight))
        return min(free, key=lambda w: self.cost(w, n_items))

    def acquire(self, role, n_items=1):
        with self.condition:
            while (worker := self.choose(role, n_items)) is None:
                self.condition.wait()
            worker.in_flight += 1
            self.calls_on_device[worker.device_key] += 1
            self.work_s[worker.device_key] += n_items * worker.seconds_per_item
            return worker

    def release(self, worker, n_items, busy_s):
        with self.condition:
            worker.in_flight -= 1
            worker.calls += 1
            worker.items += n_items
            worker.busy_s += busy_s
            self.calls_on_device[worker.device_key] -= 1
            self.work_s[worker.device_key] = max(
                0.0, self.work_s[worker.device_key] - n_items * worker.seconds_per_item
            )
            self.condition.notify_all()

    def stats(self):
        return {w.name: {"calls": w.calls, "items": w.items, "busy_s": round(w.busy_s, 2)}
                for w in self.workers}  # fmt: skip

    def reset_stats(self):
        with self.condition:
            for w in self.workers:
                w.calls = w.items = 0
                w.busy_s = 0.0


@dataclass
class CallLog:
    """What the calls of one item did: workers used and seconds spent in remote calls."""

    det_worker: str = ""
    cls_worker: str = ""
    det_s: float = 0.0
    cls_s: float = 0.0
    calls: list = field(default_factory=list)


class DispatchedPipeline:
    """Stands in for DetectionPipeline inside AiModel: every call goes to a worker chosen now.

    `bind(worker)` returns an object with the DetectionPipeline methods bound to that worker's
    actor (see run_camera_test.py); in the tests it is a fake.
    """

    def __init__(self, registry, bind, animal_class_idx, filter_animals, clock=time.perf_counter):
        self.registry = registry
        self.bind = bind
        self.animal_class_idx = animal_class_idx
        self._filter = filter_animals
        self.clock = clock
        self.local = threading.local()

    def log(self):
        """The CallLog of the item processed by the current thread."""
        if not hasattr(self.local, "log"):
            self.local.log = CallLog()
        return self.local.log

    def start_item(self):
        self.local.log = CallLog()
        return self.local.log

    def _call(self, role, n_items, method, *args, **kwargs):
        worker = self.registry.acquire(role, n_items)
        t0 = self.clock()
        try:
            return getattr(self.bind(worker), method)(*args, **kwargs)
        finally:
            busy = self.clock() - t0
            self.registry.release(worker, n_items, busy)
            log = self.log()
            log.calls.append((worker.name, busy))
            if role == "DETECTION":
                log.det_worker, log.det_s = worker.name, log.det_s + busy
            else:
                log.cls_worker, log.cls_s = worker.name, log.cls_s + busy

    def run_detection(self, img, detection_threshold, filter_animals=True):
        n = len(img) if isinstance(img, (list, tuple)) else 1
        return self._call("DETECTION", n, "run_detection", img, detection_threshold,
                          filter_animals=filter_animals)  # fmt: skip

    def classify(self, img, results, classification_threshold):
        n = len(img) if isinstance(img, (list, tuple)) else 1
        return self._call("CLASSIFICATION", n, "classify", img, results, classification_threshold)

    def filter_animal_detections(self, results):
        return self._filter(results)


def run_dispatched(arrivals, process, stop_at, max_parallel, clock=time.time, sleep=time.sleep):
    """Process the arrivals in arrival order, up to max_parallel at a time, each in a thread.

    An item starts when it has arrived and fewer than max_parallel items are in progress; the
    others wait, in order, in the queue. No item starts after stop_at: the ones that arrived by
    then and did not start are the backlog. Return (records, backlog) once every started item
    is done; each record has arrival, start, end and what process(kind, media) returned.
    """
    records = []
    lock = threading.Lock()
    free = threading.Semaphore(max_parallel)
    threads = []

    def work(arrival, camera, kind, media, start):
        try:
            extra = dict(process(kind, media), status="ok")
        except Exception as exc:  # noqa: BLE001 - one bad item must not stop the test
            extra = {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:300]}
        finally:
            free.release()
        end = clock()
        with lock:
            records.append(
                dict(extra, camera=camera, kind=kind, media=getattr(media, "name", str(media)),
                     arrival=arrival, start=start, end=end, latency_s=end - arrival,
                     wait_s=start - arrival)
            )  # fmt: skip

    backlog = 0
    for index, (arrival, camera, kind, media) in enumerate(arrivals):
        now = clock()
        if now < arrival:
            if arrival >= stop_at:
                break
            sleep(arrival - now)
        while not free.acquire(timeout=0.05):
            if clock() >= stop_at:
                break
        else:
            if clock() < stop_at:
                thread = threading.Thread(target=work, args=(arrival, camera, kind, media, clock()))
                thread.start()
                threads.append(thread)
                continue
            free.release()
        backlog = sum(1 for a in arrivals[index:] if a[0] < stop_at)
        break
    for thread in threads:
        thread.join()
    records.sort(key=lambda r: r["arrival"])
    return records, backlog
