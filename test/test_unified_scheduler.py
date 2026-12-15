from unittest.mock import patch

import pytest

from wadas.ai.placements import actor_name, active_placements, parse_actor_name
from wadas.ai.schedulers import (
    MAX_UTILISATION,
    UNIFIED_WEIGHTS,
    Scheduler,
    UnifiedScheduler,
    load_steady_profile,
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
    host, _, port = url.removeprefix("http://").partition(":")
    value = EXPORTERS.get((host, int(port)))
    if value is None:
        return {}
    return {next(iter(target_metrics)): value}


@pytest.fixture
def exporters():
    EXPORTERS.clear()
    with patch.object(Scheduler, "url_to_metric", fake_url_to_metric):
        yield EXPORTERS
    EXPORTERS.clear()


def make(use_case="MONITORING", placements=(), nodes=None, **kwargs):
    """A scheduler on a fake cluster with the models `placements` [(node, device, role)] alive."""
    scheduler = UnifiedScheduler(use_case=use_case, profile=PROFILE, **kwargs)
    scheduler.find_nodes = lambda: dict(NODES if nodes is None else nodes)
    patcher = patch("wadas.ai.schedulers.active_placements", return_value=list(placements))
    patcher.start()
    scheduler._patcher = patcher
    return scheduler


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


def test_live_state_leaves_a_busy_device_to_the_next_stream(exporters):
    exporters[("10.0.0.2", 8000)] = 90.0  # the NPU of wadas2 is 90 % busy, no model placed on it
    detection, _ = make("ACTUATOR", state="live").best_nodes_det_class()
    assert where(detection) == ("wadas1", "NPU")


def test_live_utilisation_is_a_percentage_and_is_clamped(exporters):
    exporters[("10.0.0.1", 8002)] = 250.0
    exporters[("10.0.0.2", 8002)] = -5.0
    scheduler = make("ACTUATOR", state="live")
    live = scheduler._live_utilisation(dict(NODES), {})
    assert live["wadas1:GPU"] == 1.0
    assert live["wadas2:GPU"] == 0.0


def test_live_state_reads_the_npu_only_where_there_is_one(exporters):
    exporters[("10.0.0.3", 8000)] = 50.0  # wadas3 has no NPU: this reading must not be used
    live = make("ACTUATOR", state="live")._live_utilisation(dict(NODES), {})
    assert "wadas3:NPU" not in live


def test_live_state_falls_back_to_the_placed_models_when_an_exporter_is_down(exporters):
    # Nothing can be read; 15 streams are placed on the NPU of wadas2: it still looks busy
    placements = [("id2", "NPU", "DETECTION")] * 15
    detection, _ = make("ACTUATOR", placements, state="live").best_nodes_det_class()
    assert where(detection) == ("wadas1", "NPU")


def test_live_reading_replaces_the_count_of_the_placed_models(exporters):
    # 15 streams are placed on the NPU of wadas2, but the device reads idle: live trusts it
    exporters[("10.0.0.2", 8000)] = 0.0
    placements = [("id2", "NPU", "DETECTION")] * 15
    detection, _ = make("ACTUATOR", placements, state="live").best_nodes_det_class()
    assert where(detection) == ("wadas2", "NPU")


def test_live_state_counts_the_detection_for_the_classification(exporters):
    exporters[("10.0.0.3", 8002)] = 10.0
    scheduler = make("ACTUATOR", nodes={"id3": NODES["id3"]}, state="live")
    scheduler.best_nodes_det_class()
    assert scheduler._load["wadas3:GPU"] == pytest.approx(0.10 + 0.1292 + 0.1835)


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


def test_decision_log_marks_the_load_read_from_the_exporters(tmp_path, exporters):
    exporters[("10.0.0.1", 8000)] = 40.0
    log = tmp_path / "decisions.jsonl"
    scheduler = make("MONITORING", state="live", decision_log=str(log))
    scheduler.best_nodes_det_class()
    seen = {c["key"]: c for c in read_log(log)[0]["candidates"]}
    assert seen["wadas1:NPU"]["source"] == "exporter"
    assert seen["wadas1:NPU"]["u_seen"] == pytest.approx(0.4)
    assert seen["wadas2:NPU"]["source"] == "none"  # no reading and no placed model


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
