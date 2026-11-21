from evaluate import BETTER, real_time, summary

MACHINE = {"cpu": "test CPU", "cores": 4, "memory_mb": 8000, "gpu": None}


def test_fast_live_config_is_real_time():
    r = real_time("live", [{"stage": "live chroma key", "seconds_per_frame": 0.007}], {"frame_ms_p95": 33.4}, 30, MACHINE)
    assert r["real_time"] == "yes" and r["machine"] == MACHINE
    assert r["object_stages"]["live chroma key"]["fast_enough"] and r["page"]["fast_enough"]


def test_slow_live_config_is_not():
    slow_key = real_time("live", [{"stage": "key", "seconds_per_frame": 0.05}], {"frame_ms_p95": 33.4}, 30, MACHINE)
    assert slow_key["real_time"] == "no" and not slow_key["object_stages"]["key"]["fast_enough"]
    assert slow_key["object_stages"]["key"]["fps"] == 20.0
    slow_page = real_time("live", [{"stage": "key", "seconds_per_frame": 0.007}], {"frame_ms_p95": 50}, 30, MACHINE)
    assert slow_page["real_time"] == "no" and not slow_page["page"]["fast_enough"]


def test_prepared_config_is_prepared_ahead():
    stages = [{"stage": "matte", "seconds_per_frame": 17.779}, {"stage": "normals", "seconds_per_frame": 1.014}]
    r = real_time("prepared", stages, {"frame_ms_p95": 33.3}, 30, MACHINE)
    assert r["real_time"] == "no (prepared ahead)" and r["page"]["fast_enough"]
    assert not r["object_stages"]["matte"]["fast_enough"] and r["object_stages"]["matte"]["times_over_budget"] == 533.37


def test_summary_has_every_score_and_nothing_else():
    assert set(summary({})) == set(BETTER) and set(BETTER.values()) == {"lower", "higher"}
