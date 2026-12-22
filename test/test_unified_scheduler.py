import time
from pathlib import Path
from unittest.mock import patch

import pytest

from wadas.ai.placements import (
    active_placements,
    actor_name,
    name_age,
    parse_actor_name,
    placement_ages,
)
from wadas.ai.schedulers import (
    DEFAULT_STEADY_PROFILE,
    LIVE_DEVICE_SHARE,
    LIVE_WINDOW,
    MAX_UTILISATION,
    UNIFIED_WEIGHTS,
    Scheduler,
    UnifiedScheduler,
    load_steady_profile,
    occupancy,
)

# Seconds and joules per item, as in scripts/steady_profile_mdv6b_dfv14.json (rounded)
PROFILE = {
    "wadas1:NPU": {"DETECTION": {"s": 0.0619, "J": 0.534}},
    "wadas1:GPU": {
        "DETECTION": {"s": 0.0848, "J": 1.071},
        "CLASSIFICATION": {"s": 0.118, "J": 1.505},
    },
    "wadas2:NPU": {"DETECTION": {"s": 0.0587, "J": 0.432}},
    "wadas2:GPU": {
        "DETECTION": {"s": 0.0858, "J": 0.942},
        "CLASSIFICATION": {"s": 0.1286, "J": 1.534},
    },
    "wadas3:GPU": {
        "DETECTION": {"s": 0.1292, "J": 6.159},
        "CLASSIFICATION": {"s": 0.1835, "J": 8.987},
    },
}

NODES = {
    "id1": {"hostname": "wadas1", "ip": "10.0.0.1", "resources": {"CPU": 6, "GPU": 1, "NPU": 1}},
    "id2": {"hostname": "wadas2", "ip": "10.0.0.2", "resources": {"CPU": 6, "GPU": 1, "NPU": 1}},
    "id3": {"hostname": "wadas3", "ip": "10.0.0.3", "resources": {"CPU": 6, "GPU": 1}},
}

# Utilisation read from the exporters, in percent: {(ip, port): value}. 8000 is the NPU, 8002
# the GPU. A device that is not listed cannot be read.
EXPORTERS = {}


def fake_url_to_metric(self, url, target_metrics):
    """The node exposes the value of EXPORTERS for (ip, port) as every metric asked for, or, if
    that is a dict, only the metrics it names."""
    host, _, port = url.removeprefix("http://").partition(":")
    value = EXPORTERS.get((host, int(port)))
    if value is None:
        return {}
    if isinstance(value, dict):
        return {m: v for m, v in value.items() if m in target_metrics}
    return {m: value for m in target_metrics}


@pytest.fixture
def exporters():
    EXPORTERS.clear()
    with patch.object(Scheduler, "url_to_metric", fake_url_to_metric):
        yield EXPORTERS
    EXPORTERS.clear()


def make(use_case="MONITORING", placements=(), nodes=None, ages=None, **kwargs):
    """A scheduler on a fake cluster with the models `placements` [(node, device, role)] alive,
    placed `ages` seconds ago (one per model; by default all long ago)."""
    scheduler = UnifiedScheduler(use_case=use_case, profile=PROFILE, **kwargs)
    scheduler.find_nodes = lambda: dict(NODES if nodes is None else nodes)
    ages = [3600.0] * len(placements) if ages is None else ages
    aged = [(*model, age) for model, age in zip(placements, ages, strict=True)]
    patch("wadas.ai.schedulers.active_placements", return_value=list(placements)).start()
    patch("wadas.ai.schedulers.placement_ages", return_value=aged).start()
    return scheduler


def reading(device, load):
    """What the exporter of `device` shows, in percent, for a load in the units of the profile."""
    return 100.0 * load * LIVE_DEVICE_SHARE[device]


def live_load(scheduler):
    """The load of every device as the live state sees it."""
    nodes = scheduler.find_nodes()
    return scheduler._live_utilisation(nodes, scheduler._utilisation(nodes))


@pytest.fixture(autouse=True)
def stop_patchers():
    yield
    patch.stopall()


def where(choice):
    return NODES[choice["id_node"]]["hostname"], choice["device"]


def test_weights_follow_the_use_case():
    for use_case, weights in UNIFIED_WEIGHTS.items():
        scheduler = make(use_case)
        assert (scheduler.w_time, scheduler.w_energy) == weights


def test_invalid_use_case_is_refused():
    with pytest.raises(ValueError):
        UnifiedScheduler(use_case="PINNED", profile=PROFILE)


def test_explicit_weights_override_the_use_case():
    scheduler = make(weights=(2.0, 0.5))
    assert (scheduler.w_time, scheduler.w_energy) == (2.0, 0.5)


def test_steady_profile_accepts_the_file_wrapper_and_a_plain_dict():
    assert load_steady_profile({"steady": PROFILE}) == PROFILE
    assert load_steady_profile(PROFILE) == PROFILE
    with pytest.raises(ValueError):
        load_steady_profile(None)


def test_idle_cluster_every_use_case_picks_the_fastest_and_cheapest_npu():
    for use_case in UNIFIED_WEIGHTS:
        detection, _ = make(use_case).best_nodes_det_class()
        assert where(detection) == ("wadas2", "NPU")


def test_classification_never_goes_to_the_npu():
    for use_case in UNIFIED_WEIGHTS:
        _, classification = make(use_case).best_nodes_det_class()
        assert classification["device"] == "GPU"


def test_energy_weight_prefers_the_cheap_device_when_time_is_equal_enough():
    # wadas3's GPU is a bit slower than the Arc GPUs but costs 6 times the energy
    _, classification = make("MONITORING").best_nodes_det_class()
    assert where(classification)[0] in ("wadas1", "wadas2")


def test_a_busy_device_is_left_to_the_next_stream():
    # 15 streams on the NPU of wadas2: 15 * 0.0587 s per second, 88 % busy
    placements = [("id2", "NPU", "DETECTION")] * 15
    detection, _ = make("ACTUATOR", placements).best_nodes_det_class()
    assert where(detection) == ("wadas1", "NPU")


def test_load_is_per_device_not_per_node():
    # The NPU is full, the GPU of the same node is free: only the NPU is avoided
    placements = [("id2", "NPU", "DETECTION")] * 16
    detection, _ = make("ACTUATOR", placements, nodes={"id2": NODES["id2"]}).best_nodes_det_class()
    assert where(detection) == ("wadas2", "GPU")


def test_detection_load_counts_for_the_classification_on_the_same_gpu():
    scheduler = make("ACTUATOR", nodes={"id3": NODES["id3"]})
    scheduler.best_nodes_det_class()
    assert scheduler._load["wadas3:GPU"] == pytest.approx(0.1292 + 0.1835)


def test_load_of_the_fps_scales_the_utilisation():
    scheduler = make("ACTUATOR", nodes={"id3": NODES["id3"]}, fps=2.0)
    scheduler.best_nodes_det_class()
    assert scheduler._load["wadas3:GPU"] == pytest.approx(2.0 * (0.1292 + 0.1835))


def test_a_full_device_is_chosen_only_when_nothing_else_is_left():
    placements = [("id3", "GPU", "CLASSIFICATION")] * 6  # 6 * 0.1835 s per second: over 100 %
    nodes = {"id3": NODES["id3"]}
    _, classification = make("ACTUATOR", placements, nodes=nodes).best_nodes_det_class()
    assert where(classification) == ("wadas3", "GPU")


def test_models_on_nodes_that_are_gone_or_unknown_are_ignored():
    placements = [("gone", "NPU", "DETECTION")] * 20
    detection, _ = make("ACTUATOR", placements).best_nodes_det_class()
    assert where(detection) == ("wadas2", "NPU")


def test_nodes_without_the_device_are_not_candidates():
    nodes = {"id3": NODES["id3"]}  # a GPU only: no NPU
    detection, _ = make("MONITORING", nodes=nodes).best_nodes_det_class()
    assert where(detection) == ("wadas3", "GPU")


def test_no_candidate_gives_an_empty_choice():
    scheduler = make("MONITORING", nodes={})
    assert scheduler.best_nodes_det_class() == ({}, {})


def test_zero_energy_weight_does_not_divide_by_zero():
    scheduler = make(weights=(1.0, 0.0))
    detection, _ = scheduler.best_nodes_det_class()
    assert detection


def test_max_utilisation_is_a_fraction():
    assert 0 < MAX_UTILISATION < 1


def test_streams_spread_over_the_devices_as_they_come():
    """Placing streams one after the other, each seeing the previous ones, shares them among the
    devices instead of piling them on one: the two NPUs take the detections about evenly and the
    classifications go to more than one GPU."""
    placements = []
    detections, classifications = {}, {}
    for _ in range(12):
        detection, classification = make("ACTUATOR", placements).best_nodes_det_class()
        placements.append((detection["id_node"], detection["device"], "DETECTION"))
        placements.append((classification["id_node"], classification["device"], "CLASSIFICATION"))
        detections[where(detection)] = detections.get(where(detection), 0) + 1
        classifications[where(classification)] = classifications.get(where(classification), 0) + 1
    assert set(detections) == {("wadas1", "NPU"), ("wadas2", "NPU")}
    assert abs(detections[("wadas1", "NPU")] - detections[("wadas2", "NPU")]) <= 1
    assert len(classifications) >= 2


def test_when_every_device_is_full_the_least_bad_one_is_still_chosen():
    """With only three GPUs the classification of this profile saturates after about 20 streams:
    the 30th still gets a place, as the cluster is not able to refuse a camera."""
    placements = []
    for _ in range(30):
        detection, classification = make("ACTUATOR", placements).best_nodes_det_class()
        assert detection and classification
        placements.append((detection["id_node"], detection["device"], "DETECTION"))
        placements.append((classification["id_node"], classification["device"], "CLASSIFICATION"))


def test_actor_name_round_trips():
    name = actor_name("DETECTION", "NPU", "abc123")
    assert parse_actor_name(name) == {"role": "DETECTION", "device": "NPU", "node_id": "abc123"}
    assert actor_name("DETECTION", "NPU", "abc123") != name


def test_parse_actor_name_ignores_other_actors():
    assert parse_actor_name("something-else") is None
    assert parse_actor_name("wadas-model|DETECTION|NPU") is None


def test_active_placements_reads_the_named_actors_of_every_namespace():
    names = [
        {"name": actor_name("DETECTION", "NPU", "n1"), "namespace": "ns-a"},
        {"name": actor_name("CLASSIFICATION", "GPU", "n2"), "namespace": "ns-b"},
        {"name": "wadas_pending_load_v2", "namespace": "wadas"},
    ]
    with patch("ray.util.list_named_actors", return_value=names) as listing:
        assert active_placements() == [
            ("n1", "NPU", "DETECTION"),
            ("n2", "GPU", "CLASSIFICATION"),
        ]
    listing.assert_called_once_with(all_namespaces=True)


def test_active_placements_survives_a_ray_failure():
    with patch("ray.util.list_named_actors", side_effect=RuntimeError("no cluster")):
        assert active_placements() == []


def test_the_state_is_static_by_default_and_validated():
    assert make().state == "static"
    with pytest.raises(ValueError):
        UnifiedScheduler(use_case="MONITORING", profile=PROFILE, state="hybrid")


def test_static_state_ignores_the_exporters(exporters):
    exporters[("10.0.0.2", 8000)] = 95.0  # the NPU of wadas2 reads full
    detection, _ = make("ACTUATOR").best_nodes_det_class()
    assert where(detection) == ("wadas2", "NPU")


def test_live_state_falls_back_to_the_placed_models_when_an_exporter_is_down(exporters):
    # Nothing can be read; 15 streams are placed on the NPU of wadas2: it still looks busy
    placements = [("id2", "NPU", "DETECTION")] * 15
    detection, _ = make("ACTUATOR", placements, state="live").best_nodes_det_class()
    assert where(detection) == ("wadas1", "NPU")


def read_log(path):
    import json

    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def test_decision_log_records_the_load_seen_and_the_choice(tmp_path):
    log = tmp_path / "decisions.jsonl"
    scheduler = make("MONITORING", placements=[("id2", "NPU", "DETECTION")], decision_log=str(log))
    detection, classification = scheduler.best_nodes_det_class()
    records = read_log(log)
    assert [r["role"] for r in records] == ["DETECTION", "CLASSIFICATION"]
    first = records[0]
    assert first["state"] == "static" and first["n_placed"] == 1
    assert first["chosen"] == "%s:%s" % where(detection)
    seen = {c["key"]: c for c in first["candidates"]}
    assert seen["wadas2:NPU"]["u_seen"] == pytest.approx(0.0587)
    assert seen["wadas2:NPU"]["source"] == "placed"
    assert seen["wadas1:NPU"]["u_seen"] == 0.0 and seen["wadas1:NPU"]["source"] == "none"
    assert seen["wadas1:NPU"]["u_after"] == pytest.approx(0.0619)


def test_decision_log_shows_the_detection_counted_for_the_classification(tmp_path):
    log = tmp_path / "decisions.jsonl"
    scheduler = make("ACTUATOR", decision_log=str(log))
    detection, _ = scheduler.best_nodes_det_class()
    detection_record, classification_record = read_log(log)
    key = detection_record["chosen"]
    seen = {c["key"]: c["u_seen"] for c in classification_record["candidates"]}
    if key in seen:  # the classification may share the GPU of the detection
        assert seen[key] > 0.0


def test_no_log_without_a_path(tmp_path, monkeypatch):
    monkeypatch.delenv("WADAS_DECISION_LOG", raising=False)
    scheduler = make("MONITORING")
    scheduler.best_nodes_det_class()
    assert scheduler.decision_log is None


def test_the_log_path_can_come_from_the_environment(tmp_path, monkeypatch):
    log = tmp_path / "env.jsonl"
    monkeypatch.setenv("WADAS_DECISION_LOG", str(log))
    make("MONITORING").best_nodes_det_class()
    assert len(read_log(log)) == 2


def test_name_age_reads_the_time_in_the_name():
    name = actor_name("DETECTION", "NPU", "abc")
    assert 0.0 <= name_age(name) < 2.0
    assert name_age(name, now=__import__("time").time() + 30) == pytest.approx(30.0, abs=2.0)
    assert name_age("wadas-model|DETECTION|NPU|abc|oldstyle") is None


def test_placement_ages_says_how_long_ago_each_model_was_placed():
    fresh = actor_name("DETECTION", "NPU", "n1")
    old = fresh.rsplit("|", 1)[0] + "|" + f"{int((time.time() - 60) * 1000):x}-deadbeef"
    entries = [fresh, old, "wadas-model|DETECTION|NPU|n1|oldstyle", "another-actor"]
    with patch("ray.util.list_named_actors", return_value=entries):
        ages = [age for *_, age in placement_ages()]
        assert len(active_placements()) == 3
    assert ages[0] == pytest.approx(0.0, abs=2.0)
    assert ages[1] == pytest.approx(60.0, abs=2.0)
    assert ages[2] is None


NPU_MODEL = ("id2", "NPU", "DETECTION")  # adds 0.0587 to the NPU of wadas2


def test_live_reading_is_converted_to_the_units_of_the_profile(exporters):
    # The device is busy for a third of what the profile says: that is ten models at full work
    exporters[("10.0.0.2", 8000)] = reading("NPU", 10 * 0.0587)
    scheduler = make("ACTUATOR", [NPU_MODEL] * 10, state="live")
    assert live_load(scheduler)["wadas2:NPU"] == pytest.approx(10 * 0.0587)


def test_live_load_equals_the_static_one_when_the_models_work_as_in_the_profile(exporters):
    placements = [NPU_MODEL] * 5 + [("id1", "NPU", "DETECTION")] * 4
    placements += [("id1", "GPU", "CLASSIFICATION")] * 5
    exporters[("10.0.0.2", 8000)] = reading("NPU", 5 * 0.0587)
    exporters[("10.0.0.1", 8000)] = reading("NPU", 4 * 0.0619)
    exporters[("10.0.0.1", 8002)] = reading("GPU", 5 * 0.118)
    scheduler = make("MONITORING", placements, state="live")
    static = scheduler._utilisation(dict(NODES))
    live = live_load(scheduler)
    assert {key: live[key] for key in static} == pytest.approx(static)


def test_live_load_is_lower_when_the_cameras_see_few_animals(exporters):
    exporters[("10.0.0.1", 8002)] = reading("GPU", 0.1)  # the classifications hardly ever run
    scheduler = make("MONITORING", [("id1", "GPU", "CLASSIFICATION")] * 6, state="live")
    assert live_load(scheduler)["wadas1:GPU"] == pytest.approx(0.1)


def test_quiet_cameras_keep_the_classification_on_the_cheap_gpus(exporters):
    placements = [("id1", "GPU", "CLASSIFICATION")] * 8 + [("id2", "GPU", "CLASSIFICATION")] * 7
    exporters[("10.0.0.1", 8002)] = reading("GPU", 0.1)
    exporters[("10.0.0.2", 8002)] = reading("GPU", 0.1)
    _, static = make("MONITORING", placements).best_nodes_det_class()
    _, live = make("MONITORING", placements, state="live").best_nodes_det_class()
    assert where(static) == ("wadas3", "GPU")
    assert where(live)[0] in ("wadas1", "wadas2")


@pytest.mark.parametrize("percent", [100.0, 250.0])
def test_live_load_never_goes_above_the_static_one(exporters, percent):
    exporters[("10.0.0.2", 8000)] = percent
    scheduler = make("ACTUATOR", [NPU_MODEL] * 3, state="live")
    assert live_load(scheduler)["wadas2:NPU"] == pytest.approx(3 * 0.0587)


def test_a_negative_reading_counts_as_idle(exporters):
    exporters[("10.0.0.2", 8000)] = -5.0
    assert live_load(make("ACTUATOR", [NPU_MODEL], state="live"))["wadas2:NPU"] == 0.0


def test_live_state_counts_the_models_the_average_does_not_show_yet(exporters):
    exporters[("10.0.0.2", 8000)] = 0.0
    scheduler = make("ACTUATOR", [NPU_MODEL] * 3, ages=[0.0, 1.0, 2.0], state="live")
    assert live_load(scheduler)["wadas2:NPU"] == pytest.approx(3 * 0.0587)


def test_young_and_old_models_are_not_counted_twice(exporters):
    # Four old models at full work, one placed half a window ago: half of it is in the average
    exporters[("10.0.0.2", 8000)] = reading("NPU", 4.5 * 0.0587)
    ages = [600.0] * 4 + [LIVE_WINDOW / 2]
    scheduler = make("ACTUATOR", [NPU_MODEL] * 5, ages=ages, state="live")
    assert live_load(scheduler)["wadas2:NPU"] == pytest.approx(5 * 0.0587)


def test_the_load_does_not_jump_when_a_model_leaves_the_window(exporters):
    seen = []
    for age in (LIVE_WINDOW - 0.01, LIVE_WINDOW + 0.01):
        exporters[("10.0.0.2", 8000)] = reading("NPU", 0.0587)
        scheduler = make("ACTUATOR", [NPU_MODEL], ages=[age], state="live")
        seen.append(live_load(scheduler)["wadas2:NPU"])
    assert seen[0] == pytest.approx(seen[1], abs=1e-3)


def test_a_model_of_unknown_age_is_taken_as_old(exporters):
    exporters[("10.0.0.2", 8000)] = 0.0
    scheduler = make("ACTUATOR", [NPU_MODEL], ages=[None], state="live")
    assert live_load(scheduler)["wadas2:NPU"] == 0.0


def test_the_device_share_can_be_set_for_one_device_only(exporters):
    exporters[("10.0.0.2", 8000)] = 5.0
    scheduler = make("ACTUATOR", [NPU_MODEL] * 5, state="live", live_device_share={"NPU": 0.5})
    assert live_load(scheduler)["wadas2:NPU"] == pytest.approx(0.10)
    assert scheduler.live_device_share["GPU"] == LIVE_DEVICE_SHARE["GPU"]


def test_an_exporter_without_the_average_leaves_the_placed_models(exporters):
    exporters[("10.0.0.2", 8000)] = {"npu_utilization": 0.0}  # the exporter before the average
    scheduler = make("ACTUATOR", [NPU_MODEL] * 4, state="live")
    assert live_load(scheduler)["wadas2:NPU"] == pytest.approx(4 * 0.0587)


def test_live_state_reads_the_npu_only_where_there_is_one(exporters):
    exporters[("10.0.0.3", 8000)] = 50.0  # wadas3 has no NPU: this reading must not be used
    assert "wadas3:NPU" not in live_load(make("ACTUATOR", state="live"))


def test_a_stream_every_20_s_spreads_the_detections_as_in_the_static_state(exporters):
    """The case that failed on the cluster: 12 streams 20 s apart, each NPU showing the real work
    of its models. The live state had put 10 detections of 12 on one NPU, the static one 7."""
    seconds = {"id1": 0.0619, "id2": 0.0587}
    counts = {}
    for state in ("static", "live"):
        placed = []  # (node, start)
        for i in range(12):
            now = 20.0 * i
            for node, ip in (("id1", "10.0.0.1"), ("id2", "10.0.0.2")):
                in_average = sum(min((now - t) / LIVE_WINDOW, 1.0) for n, t in placed if n == node)
                exporters[(ip, 8000)] = reading("NPU", in_average * seconds[node])
            models = [(node, "NPU", "DETECTION") for node, _ in placed]
            scheduler = make("MONITORING", models, ages=[now - t for _, t in placed], state=state)
            detection, _ = scheduler.best_nodes_det_class()
            assert detection["device"] == "NPU"
            placed.append((detection["id_node"], now))
        counts[state] = sum(node == "id2" for node, _ in placed)
    assert counts["live"] == counts["static"] == 7


def test_the_decision_log_records_the_reading_and_the_young_models(tmp_path, exporters):
    exporters[("10.0.0.2", 8000)] = reading("NPU", 0.0587)
    log = tmp_path / "decisions.jsonl"
    ages = [600.0, 0.0]
    scheduler = make("MONITORING", [NPU_MODEL] * 2, ages=ages, state="live", decision_log=str(log))
    scheduler.best_nodes_det_class()
    seen = {c["key"]: c for c in read_log(log)[0]["candidates"]}
    assert seen["wadas2:NPU"]["source"] == "exporter"
    assert seen["wadas2:NPU"]["u_read"] == pytest.approx(0.0587, abs=1e-3)
    assert seen["wadas2:NPU"]["u_recent"] == pytest.approx(0.0587)
    assert seen["wadas2:NPU"]["u_seen"] == pytest.approx(2 * 0.0587)
    assert seen["wadas1:NPU"]["source"] == "none"  # no reading and no placed model
    assert seen["wadas1:NPU"]["u_read"] is None


def with_entry(key, role, **changes):
    """PROFILE with some fields of one entry changed."""
    entry = {**PROFILE[key][role], **changes}
    return {**PROFILE, key: {**PROFILE[key], role: entry}}


def test_occupancy_is_the_time_per_item_unless_it_was_measured():
    assert occupancy({"s": 0.1}) == 0.1
    assert occupancy({"s": 0.1, "d": 0.25}) == 0.25


def test_the_load_and_the_wait_use_the_occupancy(tmp_path):
    log = tmp_path / "decisions.jsonl"
    profile = with_entry("wadas3:GPU", "CLASSIFICATION", d=0.27)
    placements = [("id3", "GPU", "CLASSIFICATION")] * 2
    make("MONITORING", placements, decision_log=str(log))
    scheduler = UnifiedScheduler(use_case="MONITORING", profile=profile, decision_log=str(log))
    scheduler.find_nodes = lambda: dict(NODES)
    scheduler.best_nodes_det_class()
    seen = {c["key"]: c for c in read_log(log)[1]["candidates"]}["wadas3:GPU"]
    assert seen["u_seen"] == pytest.approx(2 * 0.27)
    assert seen["u_after"] == pytest.approx(3 * 0.27)
    assert seen["wait"] == pytest.approx(0.1835 + 0.27 * 0.81 / 0.19, abs=1e-4)


def test_the_wait_is_the_old_formula_when_the_occupancy_is_not_measured(tmp_path):
    log = tmp_path / "decisions.jsonl"
    placements = [("id1", "GPU", "CLASSIFICATION")] * 3
    make("MONITORING", placements, decision_log=str(log)).best_nodes_det_class()
    seen = {c["key"]: c for c in read_log(log)[1]["candidates"]}["wadas1:GPU"]
    assert seen["wait"] == pytest.approx(0.118 / (1 - 4 * 0.118), abs=1e-4)


def test_a_gpu_that_is_slower_than_it_seems_gets_fewer_models():
    """wadas3 takes 0.27 s per frame, not the 0.18 s of a frame with one animal: the fourth
    classification would overload it, which the time per item alone does not show."""
    taken = {}
    slow = with_entry("wadas3:GPU", "CLASSIFICATION", d=0.27)
    for name, profile in (("s", PROFILE), ("d", slow)):
        placements = [("id3", "GPU", "CLASSIFICATION")] * 3
        make("ACTUATOR", placements)
        scheduler = UnifiedScheduler(use_case="ACTUATOR", profile=profile)
        scheduler.find_nodes = lambda: dict(NODES)
        nodes = scheduler.find_nodes()
        scheduler._load = scheduler._utilisation(nodes)
        taken[name] = {c[2]: c[5] for c in scheduler._candidates(nodes, "CLASSIFICATION")}
    assert taken["s"]["wadas3:GPU"] < MAX_UTILISATION < taken["d"]["wadas3:GPU"]


def test_the_reading_is_converted_with_what_was_measured_on_that_device(exporters):
    # The exporter of wadas3 reads 0.09 s per classification, a third of its occupancy
    exporters[("10.0.0.3", 8002)] = 18.0  # that is two classifications per second
    placements = [("id3", "GPU", "CLASSIFICATION")] * 3
    make("MONITORING", placements)
    profile = with_entry("wadas3:GPU", "CLASSIFICATION", d=0.27, r=0.09)
    scheduler = UnifiedScheduler(use_case="MONITORING", profile=profile, state="live")
    scheduler.find_nodes = lambda: dict(NODES)
    assert live_load(scheduler)["wadas3:GPU"] == pytest.approx(2 * 0.27)


@pytest.mark.parametrize(
    "host, most", [("wadas1", 10), ("wadas2", 8), ("wadas3", 3), ("wadas4", 3), ("wadas5", 3)]
)
def test_the_default_profile_stops_where_each_gpu_was_seen_to_hold(host, most):
    """The most classifications at 1 frame/s that each GPU sustained in the experiments."""
    path = Path(__file__).resolve().parents[1] / DEFAULT_STEADY_PROFILE
    busy = occupancy(load_steady_profile(path)[f"{host}:GPU"]["CLASSIFICATION"])
    assert most * busy <= MAX_UTILISATION < (most + 1) * busy
