"""Unit tests for FinOps rate_card.py, budget_guard.py, and kill_switch.py (ADR-03 / ADR-07)."""

from __future__ import annotations

import json

import pytest

from core.vsr_cloud.budget_guard import (
    BudgetExceededError,
    BudgetPolicy,
    IntelligenceLevelPolicy,
    SongEstimateInput,
    TemporalPolicy,
    VsrRoutingPolicy,
    enforce_budget_guard,
    estimate_batch_cost,
    evaluate_budget_guard,
    validate_modal_finops_spec,
)
from core.vsr_cloud.kill_switch import KillSwitchExecutor, redact_secrets
from core.vsr_cloud.rate_card import (
    RateCardSource,
    load_rate_card,
)


def test_rate_card_verified_starter_tariffs() -> None:
    """Primary local rate card matches exact Modal SDK 1.7.0 Starter verified rates."""
    rc = load_rate_card(try_live_modal=False)
    assert rc.source == RateCardSource.LOCAL_VERIFIED
    assert rc.gpu_rate("RTX-PRO-6000") == pytest.approx(0.000942)
    assert rc.cpu_usd_per_core_sec == pytest.approx(0.0000131)
    assert rc.ram_usd_per_gib_sec == pytest.approx(0.00000222)

    with pytest.raises(ValueError, match="A10G"):
        rc.gpu_rate("A10G")


def test_rate_card_falls_back_gracefully_when_starter_billing_returns_null() -> None:
    """When Modal Starter billing API returns None/False, local rate_card remains intact."""
    rc_none = load_rate_card(try_live_modal=True, live_fetcher=lambda: None)
    assert rc_none.source == RateCardSource.LOCAL_VERIFIED
    assert rc_none.gpu_rate("RTX-PRO-6000") == pytest.approx(0.000942)

    rc_live = load_rate_card(
        try_live_modal=True,
        live_fetcher=lambda: {"gpu_usd_per_sec": {"RTX-PRO-6000": 0.000900}},
    )
    assert rc_live.source == RateCardSource.MODAL_LIVE
    assert rc_live.gpu_rate("RTX-PRO-6000") == pytest.approx(0.000900)


def test_ivtc_23976p_saves_20_percent_stage2_cost_vs_2997p() -> None:
    """ADR-04: Telecine IVTC 23.976p must reduce Stage 2 GPU cost by exactly 20% vs 29.97p."""
    s_30 = SongEstimateInput(
        song_id="song_30", duration_s=240.0, temporal_policy=TemporalPolicy.STANDARD_2997
    )
    s_24 = SongEstimateInput(
        song_id="song_24", duration_s=240.0, temporal_policy=TemporalPolicy.IVTC_23976
    )
    est_30 = estimate_batch_cost([s_30])
    est_24 = estimate_batch_cost([s_24])
    assert est_24.stage2_gpu_usd == pytest.approx(est_30.stage2_gpu_usd * 0.80, rel=1e-5)


def test_budget_guard_blocks_when_est_times_115_exceeds_max_usd_cap() -> None:
    """ADR-03 / ADR-07: est_usd * 1.15 > max_usd_cap must return 409 and raise BudgetExceededError."""
    song = SongEstimateInput(song_id="concert_track_01", duration_s=300.0, enable_rife_vfi=True)
    base_est = estimate_batch_cost([song])

    # Set cap strictly between estimated_usd and estimated_usd * 1.15
    tight_cap = base_est.estimated_usd * 1.05
    assert base_est.estimated_usd < tight_cap < base_est.buffered_usd

    policy = BudgetPolicy(max_usd_cap=tight_cap, max_daily_usd=50.0)
    decision = evaluate_budget_guard([song], policy)
    assert decision.allowed is False
    assert decision.http_status == 409
    assert any("max_usd_cap" in r for r in decision.reasons)

    with pytest.raises(BudgetExceededError) as exc_info:
        enforce_budget_guard([song], policy)
    assert exc_info.value.http_status == 409

    # Explicit override ack unlocks batch cap
    policy_override = policy.model_copy(update={"budget_override_ack": True})
    assert evaluate_budget_guard([song], policy_override).allowed is True


def test_budget_guard_hard_blocks_volume_over_850_gib() -> None:
    """Volume v2 projection > 850 GiB must hard-block even with budget_override_ack=True."""
    song = SongEstimateInput(song_id="s1", duration_s=180.0, estimated_temp_gib=60.0)
    policy = BudgetPolicy(
        max_usd_cap=100.0,
        max_daily_usd=100.0,
        current_volume_gib=800.0,
        max_volume_gib=850.0,
        budget_override_ack=True,
    )
    decision = evaluate_budget_guard([song], policy)
    assert decision.allowed is False
    assert decision.http_status == 409
    assert any("Volumen v2" in r for r in decision.reasons)


def test_validate_modal_finops_spec_catches_banned_multipliers() -> None:
    """Reject nonpreemptible, sandbox, region pinning, GPU snapshot, A10G, and high scaledown."""
    good_spec = {
        "gpu": "RTX-PRO-6000",
        "cpu": (2.0, 4.0),
        "memory": (16384, 24576),
        "scaledown_window": 5,
        "enable_memory_snapshot": True,
    }
    assert validate_modal_finops_spec(good_spec) == []

    bad_spec = {
        "gpu": ["L4", "A10G"],
        "nonpreemptible": True,
        "sandbox": True,
        "region": "us-east",
        "enable_gpu_snapshot": True,
        "scaledown_window": 300,
    }
    violations = validate_modal_finops_spec(bad_spec)
    assert len(violations) == 6


def test_kill_switch_4_stages_force_stops_until_live_containers_zero() -> None:
    """Kill-Switch must run all 4 stages and loop force-stop until live_containers == 0."""
    events: list[str] = []
    poll_responses = [
        json.dumps(
            [
                {"Container ID": "ta-01AAA", "App Name": "concert-remaster-studio-v2"},
                {"Container ID": "ta-02BBB", "App Name": "concert-remaster-studio-v2"},
                {"Container ID": "ta-99OTHER", "App Name": "unrelated-app"},
            ]
        ),
        json.dumps([]),
    ]
    poll_idx = {"i": 0}

    def fake_runner(cmd: list[str], timeout: float) -> tuple[int, str, str]:
        events.append(" ".join(cmd))
        if cmd[:3] == ["modal", "container", "list"]:
            out = poll_responses[min(poll_idx["i"], len(poll_responses) - 1)]
            poll_idx["i"] += 1
            return 0, out, ""
        if cmd[:3] == ["modal", "container", "stop"]:
            return 0, "stopped", ""
        if cmd[:3] == ["modal", "app", "stop"]:
            return 0, "app stopped", ""
        return 1, "", "unexpected"

    executor = KillSwitchExecutor(
        app_name="concert-remaster-studio-v2",
        freeze_queue_cb=lambda: events.append("freeze_queue"),
        cancel_call_cb=lambda cid: events.append(f"cancel:{cid}"),
        secondary_stop_cbs=[("runpod", lambda: events.append("stop:runpod"))],
        cmd_runner=fake_runner,
        sleep_fn=lambda _: None,
        max_poll_attempts=4,
    )

    report = executor.execute(active_call_ids=["fc-001", "fc-002"])

    assert report.verified_zero is True
    assert report.live_containers == 0
    assert report.remaining_container_ids == []
    assert report.cancelled_call_ids == ["fc-001", "fc-002"]
    assert report.stopped_container_ids == ["ta-01AAA", "ta-02BBB"]
    assert [s.stage for s in report.stages] == [1, 2, 3, 4]
    assert all(s.status == "ok" for s in report.stages)
    assert "freeze_queue" in events
    assert "cancel:fc-001" in events
    assert "stop:runpod" in events
    assert "modal app stop concert-remaster-studio-v2 -y" in events
    assert "modal container stop ta-01AAA -y" in events
    assert "modal container stop ta-99OTHER -y" not in events


def test_kill_switch_reports_failure_and_redacts_secrets() -> None:
    """If containers stay alive, Kill-Switch reports verified_zero=False and redacts tokens."""
    leaked_err = (
        "auth error with ak-1234567890abcdef and as-secret999999 "
        "hf_AbCdEf123456 rpa_987654321 ya29.a0AfH6SMBg"
    )
    redacted = redact_secrets(leaked_err)
    for prefix in ("ak-", "as-", "hf_", "rpa_", "ya29."):
        assert prefix not in redacted

    def stuck_runner(cmd: list[str], timeout: float) -> tuple[int, str, str]:
        if cmd[:3] == ["modal", "container", "list"]:
            return (
                0,
                json.dumps([{"Container ID": "ta-STUCK", "App Name": "concert-remaster-studio-v2"}]),
                "",
            )
        return 1, "", leaked_err

    executor = KillSwitchExecutor(
        app_name="concert-remaster-studio-v2",
        cmd_runner=stuck_runner,
        sleep_fn=lambda _: None,
        max_poll_attempts=2,
    )
    report = executor.execute()
    assert report.verified_zero is False
    assert report.live_containers == 1
    assert report.remaining_container_ids == ["ta-STUCK"]
    for stage in report.stages:
        for prefix in ("ak-", "as-", "hf_", "rpa_", "ya29."):
            assert prefix not in stage.detail


def test_full_song_16_segments_bills_cumulative_gpu_time_and_eta_uses_parallelism() -> None:
    est = estimate_batch_cost([SongEstimateInput(song_id="s", duration_s=317.0)])
    assert est.total_segments == 16
    assert est.estimated_usd >= 3.40
    assert est.estimated_usd != pytest.approx(0.2427, abs=0.05)
    assert est.max_parallel_gpus == 9
    seg = 270.5
    assert est.gpu_seconds_billable == pytest.approx(16 * seg)
    # ceil(16/9) = 2 waves + 38s container boot
    assert est.eta_wall_s == pytest.approx(2 * seg + 38.0)

def test_batch_shares_wave_capacity_without_changing_stage2_compute_usd() -> None:
    songs = [
        SongEstimateInput(song_id="ntsc", duration_s=160.16, total_frames=4800),
        SongEstimateInput(song_id="ivtc", duration_s=50.05, total_frames=1200, temporal_policy=TemporalPolicy.IVTC_23976),
    ]
    rate_card = load_rate_card(try_live_modal=False)
    parallel = estimate_batch_cost(songs, rate_card=rate_card)
    serial = estimate_batch_cost(songs, rate_card=rate_card.model_copy(update={"max_parallel_gpus": 1}))

    assert parallel.total_segments == 10
    assert parallel.gpu_seconds_billable == serial.gpu_seconds_billable == pytest.approx(10 * 270.5)
    assert parallel.stage2_gpu_usd == serial.stage2_gpu_usd == pytest.approx(
        10 * 270.5 * rate_card.gpu_rate("RTX-PRO-6000")
    )
    assert parallel.eta_wall_s == pytest.approx(2 * 270.5 + 38.0)
    assert serial.eta_wall_s == pytest.approx(10 * 270.5 + 38.0)


def test_blackwell_finops_calibration_canary_and_5m_song_modes() -> None:
    """Validate calibrated RTX PRO 6000 costs: canary ~$0.11-$0.14 and 5m song ~$3.40-$5.80."""
    rc = load_rate_card(try_live_modal=False)
    worker_rate = rc.worker_usd_per_sec()

    # 1. Calibrated 129f Canary matches real measured Blackwell telemetry (~$0.1375 in Nivel 3 Ultra eager 2.5x)
    c_ultra_comp, c_boot = rc.compute_canary_129f_gpu_sec(
        routing_multiplier=1.0,
        vae_accel_mode="eager",
        vae_decoder_backend="compiled_graph",
        intelligence_level="span_ultra",
    )
    assert c_ultra_comp == pytest.approx(96.30, abs=0.05)
    canary_ultra_usd = (c_ultra_comp + c_boot) * worker_rate
    assert 0.130 <= canary_ultra_usd <= 0.145

    c_l1_comp, _ = rc.compute_canary_129f_gpu_sec(
        routing_multiplier=1.0,
        vae_accel_mode="eager",
        vae_decoder_backend="compiled_graph",
        intelligence_level="analytic_v1",
    )
    canary_l1_usd = (c_l1_comp + c_boot) * worker_rate
    assert 0.110 <= canary_l1_usd <= 0.130
    assert canary_l1_usd < canary_ultra_usd

    c_trt_comp, _ = rc.compute_canary_129f_gpu_sec(
        routing_multiplier=1.0,
        vae_accel_mode="compiled_graph",
        vae_decoder_backend="tensorrt_fp16",
        intelligence_level="span_ultra",
    )
    canary_trt_usd = (c_trt_comp + c_boot) * worker_rate
    assert 0.110 <= canary_trt_usd <= 0.135
    assert canary_trt_usd < canary_ultra_usd

    # 2. Calibrated 5-minute song (300s @ 29.97p = 15 segments): ~$3.40-$5.80 across modes
    est_trt_l1 = estimate_batch_cost(
        [
            SongEstimateInput(
                song_id="s5m",
                duration_s=300.0,
                vsr_routing_mode=VsrRoutingPolicy.FIXED_2_5X,
                intelligence_level=IntelligenceLevelPolicy.ANALYTIC_V1,
                vae_accel_mode="compiled_graph",
                vae_decoder_backend="tensorrt_fp16",
            )
        ],
        rate_card=rc,
    )
    est_adapt_l1 = estimate_batch_cost(
        [
            SongEstimateInput(
                song_id="s5m",
                duration_s=300.0,
                vsr_routing_mode=VsrRoutingPolicy.ADAPTIVE_2X_2_5X,
                intelligence_level=IntelligenceLevelPolicy.ANALYTIC_V1,
                vae_accel_mode="eager",
            )
        ],
        rate_card=rc,
    )
    est_eager_l1 = estimate_batch_cost(
        [
            SongEstimateInput(
                song_id="s5m",
                duration_s=300.0,
                vsr_routing_mode=VsrRoutingPolicy.FIXED_2_5X,
                intelligence_level=IntelligenceLevelPolicy.ANALYTIC_V1,
                vae_accel_mode="eager",
            )
        ],
        rate_card=rc,
    )
    est_eager_l2 = estimate_batch_cost(
        [
            SongEstimateInput(
                song_id="s5m",
                duration_s=300.0,
                vsr_routing_mode=VsrRoutingPolicy.FIXED_2_5X,
                intelligence_level=IntelligenceLevelPolicy.NEURAL_3D_V2,
                vae_accel_mode="eager",
            )
        ],
        rate_card=rc,
    )
    est_eager_l3 = estimate_batch_cost(
        [
            SongEstimateInput(
                song_id="s5m",
                duration_s=300.0,
                vsr_routing_mode=VsrRoutingPolicy.FIXED_2_5X,
                intelligence_level=IntelligenceLevelPolicy.SPAN_ULTRA,
                vae_accel_mode="eager",
            )
        ],
        rate_card=rc,
    )

    for est in (est_trt_l1, est_adapt_l1, est_eager_l1, est_eager_l2, est_eager_l3):
        assert 3.40 <= est.estimated_usd <= 5.80, f"Fuera de rango 5m: {est.estimated_usd}"

    assert est_trt_l1.estimated_usd < est_eager_l1.estimated_usd
    assert est_adapt_l1.estimated_usd < est_eager_l1.estimated_usd
    assert est_eager_l1.estimated_usd < est_eager_l2.estimated_usd < est_eager_l3.estimated_usd


def test_multi_song_batch_amortizes_boot_overhead_discount() -> None:
    """Batching 2+ songs together amortizes cold-start boot and costs strictly less than separate runs."""
    s1 = SongEstimateInput(song_id="track_01", duration_s=300.0)
    s2 = SongEstimateInput(song_id="track_02", duration_s=300.0)
    s3 = SongEstimateInput(song_id="track_03", duration_s=300.0)

    est_single = estimate_batch_cost([s1])
    est_pair = estimate_batch_cost([s1, s2])
    est_triple = estimate_batch_cost([s1, s2, s3])

    assert est_single.boot_amortization_savings_usd == 0.0
    assert est_pair.boot_amortization_savings_usd > 0.30
    assert est_pair.estimated_usd < (est_single.estimated_usd * 2.0)
    assert est_pair.estimated_usd == pytest.approx(
        est_single.estimated_usd * 2.0 - est_pair.boot_amortization_savings_usd,
        abs=1e-4,
    )
    assert est_triple.boot_amortization_savings_usd > est_pair.boot_amortization_savings_usd
    assert est_triple.estimated_usd < (est_single.estimated_usd * 3.0)
