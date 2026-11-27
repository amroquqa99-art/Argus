"""Regression tests for Auto model routing in both TUI policy entry points."""

import json
from unittest.mock import patch

import pytest

from argus.config import ArgusConfig
from argus.tui.app import ArgusTUIApp

TIERS = {
    "t1": {"name": "T1 FAST", "model": "gpt-4o-mini"},
    "t2": {"name": "T2 STRONG", "model": "gpt-4o"},
    "t3": {"name": "T3 FRONTIER", "model": "gpt-4o"},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("escalation_enabled", [True, False])
async def test_auto_policy_roundtrip(tmp_path, monkeypatch, escalation_enabled):
    monkeypatch.setenv("ARGUS_CONFIG_DIR", str(tmp_path))
    config = ArgusConfig(provider="openai", model="gpt-4o-mini", escalation_enabled=escalation_enabled)
    app = ArgusTUIApp(workspace=str(tmp_path), config=config)
    with patch("argus.providers.discovery.resolve_dynamic_tiers", return_value=TIERS), patch(
        "argus.tui.modals.policy.resolve_dynamic_tiers", return_value=TIERS
    ):
        async with app.run_test() as pilot:
            app.open_policy_modal()
            await pilot.pause()
            app.screen.dismiss({
                "tier": "argus/auto", "budget": 0.03, "attempts": 3,
                "t1_model": TIERS["t1"]["model"], "t2_model": TIERS["t2"]["model"],
                "t3_model": TIERS["t3"]["model"],
            })
            await pilot.pause()

        expected = "gpt-4o" if escalation_enabled else "gpt-4o-mini"
        assert config.model_for_tier(1) == "gpt-4o-mini"
        assert config.model_for_tier(3) == expected
        reloaded = ArgusTUIApp(
            workspace=str(tmp_path),
            config=ArgusConfig(provider="openai", model="gpt-4o-mini", escalation_enabled=escalation_enabled),
        )
        assert reloaded.current_tier == "argus/auto"
        assert reloaded.config.model_for_tier(1) == "gpt-4o-mini"
        assert reloaded.config.model_for_tier(3) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("tier,expected", [("argus/auto", "gpt-4o"), ("argus/cheap", "gpt-4o-mini")])
async def test_tier_modal_routing(tmp_path, tier, expected):
    config = ArgusConfig(provider="openai", model="gpt-4o-mini")
    app = ArgusTUIApp(workspace=str(tmp_path), config=config)
    with patch("argus.providers.discovery.resolve_dynamic_tiers", return_value=TIERS):
        async with app.run_test() as pilot:
            app._open_config_modal("tier")
            await pilot.pause()
            app.screen.dismiss({"type": "tier", "value": tier})
            await pilot.pause()
    assert config.model_for_tier(1) == "gpt-4o-mini"
    assert config.model_for_tier(3) == expected

@pytest.mark.asyncio
async def test_switch_to_pinned_policy_clears_saved_ladder(tmp_path, monkeypatch):
    monkeypatch.setenv("ARGUS_CONFIG_DIR", str(tmp_path))
    config = ArgusConfig(provider="openai", model="gpt-4o-mini")
    app = ArgusTUIApp(workspace=str(tmp_path), config=config)
    with patch("argus.providers.discovery.resolve_dynamic_tiers", return_value=TIERS), patch(
        "argus.tui.modals.policy.resolve_dynamic_tiers", return_value=TIERS
    ):
        async with app.run_test() as pilot:
            for tier in ("argus/auto", "argus/cheap"):
                app.open_policy_modal()
                await pilot.pause()
                app.screen.dismiss({
                    "tier": tier, "budget": 0.03, "attempts": 3,
                    "t1_model": TIERS["t1"]["model"], "t2_model": TIERS["t2"]["model"],
                    "t3_model": TIERS["t3"]["model"],
                })
                await pilot.pause()
                assert config.model_for_tier(3) == (
                    "gpt-4o" if tier == "argus/auto" else "gpt-4o-mini"
                )

    saved = json.loads((tmp_path / "policy.json").read_text(encoding="utf-8"))
    assert "small_model" not in saved
    assert "large_model" not in saved
    reloaded = ArgusTUIApp(
        workspace=str(tmp_path), config=ArgusConfig(provider="openai", model="gpt-4o")
    )
    assert reloaded.current_tier == "argus/cheap"
    assert reloaded.config.model_for_tier(3) == "gpt-4o-mini"


@pytest.mark.parametrize("extra", [{}, {"small_model": "gpt-4o-mini", "large_model": None}])
def test_incomplete_saved_auto_ladder_preserves_known_model(tmp_path, monkeypatch, extra):
    monkeypatch.setenv("ARGUS_CONFIG_DIR", str(tmp_path))
    (tmp_path / "policy.json").write_text(
        json.dumps({"tier": "argus/auto", "provider": "openai", "model": "gpt-4o-mini", **extra}),
        encoding="utf-8",
    )
    app = ArgusTUIApp(workspace=str(tmp_path), config=ArgusConfig(provider="openai"))
    assert app.config.model_for_tier(1) == "gpt-4o-mini"
    assert app.config.model_for_tier(3) == "gpt-4o-mini"
