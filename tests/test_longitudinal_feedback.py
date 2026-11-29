import math

import pytest

import uc_automail as uc_al


def test_empty_lane_uses_limited_speed_feedback():
    result = uc_al.simulate_longitudinal_feedback(uc_al.LongitudinalScenario(4.0), duration_s=2)
    trace = result["trace"]
    assert result["outcome"] == "horizon"
    assert result["emergency_time_s"] is None
    assert len(trace) == 20
    assert all(row["mode"] == "cruise" and row["decision_gap_lower_m"] is None for row in trace)
    assert max(row["acceleration_mps2"] for row in trace) <= 1.200000000001
    assert max(abs(row["jerk_mps3"]) for row in trace) <= 1.000000000001
    assert trace[-1]["speed_mps"] > 4.0


def test_observation_age_and_braking_confirmation_are_causal():
    scene = uc_al.LongitudinalScenario(10, 35, 9, 1, 4.0, visible_from_s=0.6)
    full = uc_al.simulate_longitudinal_feedback(scene, duration_s=3, assumed_lead_deceleration_mps2=4.5)
    confirmed = uc_al.simulate_longitudinal_feedback(scene, duration_s=3, assumed_lead_deceleration_mps2=4.5,
                                                     confirm_lead_braking=True)
    assert all(row["decision_gap_lower_m"] is None for row in confirmed["trace"][:9])
    assert confirmed["trace"][9]["decision_time_s"] == pytest.approx(0.9)
    assert confirmed["trace"][9]["decision_gap_lower_m"] is not None
    assert all(row["forecast_lead_deceleration_mps2"] == 0 for row in confirmed["trace"][9:13])
    assert full["trace"][9]["forecast_lead_deceleration_mps2"] == 4.5
    assert any(row["forecast_lead_deceleration_mps2"] == 4.5 for row in confirmed["trace"][13:])


def test_contact_preserves_aligned_trace_and_impact_speed():
    scene = uc_al.LongitudinalScenario(11.0, 4.0, visible_from_s=2.0, brake_scale=0.65)
    result = uc_al.simulate_longitudinal_feedback(scene, seed=12)
    assert result["outcome"] == "contact"
    assert result["emergency_time_s"] is None
    assert result["contact_relative_speed_mps"] == pytest.approx(11.02758, abs=0.05)
    final = result["trace"][-1]
    assert final["true_gap_m"] == 0
    assert final["position_m"] == 4.0
    assert final["decision_time_s"] < final["time_s"] < final["decision_time_s"] + 0.1
    assert final["speed_mps"] == result["contact_relative_speed_mps"]


def test_profile_keeps_seeded_trajectory_identical():
    scene = uc_al.LongitudinalScenario(9, 15, 8, 1, 4.2, range_bias_m=2, brake_scale=0.65)
    plain = uc_al.simulate_longitudinal_feedback(scene, seed=92, duration_s=2)
    timed = uc_al.simulate_longitudinal_feedback(scene, seed=92, duration_s=2, profile=True)
    samples = timed.pop("update_elapsed_ms")
    assert plain == timed
    assert len(samples) == len(plain["trace"])
    assert all(math.isfinite(ms) and ms >= 0 for ms in samples)


@pytest.mark.parametrize("options", [{"lead_gap_m": -1}, {"lead_speed_mps": 71}, {"brake_scale": 0},
                                       {"visible_from_s": 2, "clears_at_s": 1}])
def test_invalid_scenarios_are_rejected(options):
    with pytest.raises(ValueError):
        uc_al.LongitudinalScenario(10, **options)
