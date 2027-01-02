"""Explicit settings for tests that exercise the original movement thresholds."""
import pytest


@pytest.fixture
def reference_risk(monkeypatch):
    from brotato_ai.control import battle_tactics, trades, trajectory

    for policy in (battle_tactics, trades, trajectory):
        monkeypatch.setattr(policy, "RISK_APPETITE", 1.0)
