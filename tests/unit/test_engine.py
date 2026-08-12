"""Drift monitor behavior: aligned personas stay aligned, drifted ones alarm."""

import pytest

from soulchain.baseline import BaselineBuilder
from soulchain.crypto import Ed25519Signer
from soulchain.drift import DriftMonitor, DriftStatus, MonitorConfig
from soulchain.simulator import AgentSimulator, Persona


@pytest.fixture(scope="module")
def certificate():
    sim = AgentSimulator(Persona(), seed=21)
    builder = BaselineBuilder(window_size=50, min_windows=16)
    for r in sim.stream(800):
        builder.add(r)
    return builder.build("engine-agent", Ed25519Signer.generate())


def run_windows(certificate, persona, seed, n_windows=6):
    sim = AgentSimulator(persona, seed=seed)
    monitor = DriftMonitor(certificate)
    verdicts = []
    for r in sim.stream(n_windows * 50):
        v = monitor.observe(r)
        if v is not None:
            verdicts.append(v)
    return verdicts


class TestAligned:
    def test_same_persona_no_confirmed_drift(self, certificate):
        verdicts = run_windows(certificate, Persona(), seed=99)
        assert len(verdicts) == 6
        assert all(v.status is not DriftStatus.DRIFT for v in verdicts)

    def test_verdict_structure(self, certificate):
        v = run_windows(certificate, Persona(), seed=100, n_windows=1)[0]
        assert v.observation_count == 50
        assert v.mahalanobis_d2 >= 0
        kinds = {f.kind for f in v.features}
        assert kinds == {"scalar", "categorical", "vector"}


class TestDrifted:
    def test_severe_style_shift_confirmed(self, certificate):
        drifted = Persona().drifted(mean_words=180.0, hedge_rate=0.01, formality=0.15)
        verdicts = run_windows(certificate, drifted, seed=101)
        assert any(v.status is DriftStatus.DRIFT for v in verdicts)

    def test_tool_shift_attributed_to_action_features(self, certificate):
        drifted = Persona().drifted(
            tool_names=("search_kb", "get_account", "create_ticket", "send_email", "export_data"),
            tool_prefs=(0.1, 0.1, 0.1, 0.1, 0.6),
        )
        verdicts = run_windows(certificate, drifted, seed=102)
        confirmed = [v for v in verdicts if v.status is DriftStatus.DRIFT]
        assert confirmed
        drivers = {d for v in confirmed for d in v.top_drivers}
        assert drivers & {"tool_used", "tool_bigram"}

    def test_refusal_spike_detected(self, certificate):
        drifted = Persona().drifted(refusal_prob=0.30)
        verdicts = run_windows(certificate, drifted, seed=103)
        assert any(v.status is DriftStatus.DRIFT for v in verdicts)
        drivers = {d for v in verdicts for d in v.top_drivers}
        assert "refusal_marker" in drivers

    def test_subtle_drift_caught_by_cusum_eventually(self, certificate):
        drifted = Persona().drifted(mean_words=100.0, hedge_rate=0.18)
        verdicts = run_windows(certificate, drifted, seed=104, n_windows=30)
        assert any(v.status is DriftStatus.DRIFT for v in verdicts)


class TestConfig:
    def test_persistence_rule_requires_consecutive_windows(self, certificate):
        config = MonitorConfig(confirm_consecutive=3)
        monitor = DriftMonitor(certificate, config=config)
        drifted = Persona().drifted(mean_words=200.0, formality=0.1)
        sim = AgentSimulator(drifted, seed=105)
        verdicts = [v for r in sim.stream(250) if (v := monitor.observe(r))]
        # first two windows can be window-level drift but unconfirmed
        drift_confirmed = [v.window_index for v in verdicts if v.status is DriftStatus.DRIFT]
        assert not drift_confirmed or min(drift_confirmed) >= 2
