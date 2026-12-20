"""``provider_routing.zdr`` asks OpenRouter to route only to Zero Data Retention endpoints.

The flag is read from config (flat and per model) and can only tighten routing: a per-model
``zdr: false`` never lifts a flat ``zdr: true``.
"""
from types import SimpleNamespace

import pytest

from agent import chat_completion_helpers as cch


def _agent(model, **flat):
    base = dict(providers_allowed=None, providers_ignored=None, providers_order=None, provider_sort=None,
                provider_require_parameters=False, provider_data_collection=None)
    base.update(flat)
    return SimpleNamespace(model=model, **base)


@pytest.fixture
def set_routing(monkeypatch):
    import hermes_cli.config as config_mod

    def _set(provider_routing):
        monkeypatch.setattr(config_mod, "load_config_readonly", lambda: {"provider_routing": provider_routing})

    return _set


def test_flat_zdr_true_is_sent_for_every_model(set_routing):
    set_routing({"zdr": True})
    assert cch._provider_preferences_for_agent(_agent("anthropic/claude-opus-5.5")) == {"zdr": True}
    assert cch._provider_preferences_for_agent(_agent("openai/gpt-6-luna")) == {"zdr": True}


def test_zdr_absent_or_false_sends_nothing(set_routing):
    set_routing({})
    assert "zdr" not in cch._provider_preferences_for_agent(_agent("openai/gpt-6-luna"))
    set_routing({"zdr": False})
    assert "zdr" not in cch._provider_preferences_for_agent(_agent("openai/gpt-6-luna"))


def test_zdr_accepts_truthy_strings(set_routing):
    set_routing({"zdr": "true"})
    assert cch._provider_preferences_for_agent(_agent("openai/gpt-6-luna"))["zdr"] is True


def test_per_model_zdr_applies_to_that_model_only(set_routing):
    set_routing({"models": {"openai/gpt-6-luna": {"zdr": True}}})
    assert cch._provider_preferences_for_agent(_agent("openai/gpt-6-luna")) == {"zdr": True}
    assert "zdr" not in cch._provider_preferences_for_agent(_agent("moonshotai/kimi-k3.1-pro"))


def test_per_model_false_cannot_lift_flat_zdr(set_routing):
    set_routing({"zdr": True, "models": {"openai/gpt-6-luna": {"zdr": False, "only": ["azure"]}}})
    assert cch._provider_preferences_for_agent(_agent("openai/gpt-6-luna")) == {"only": ["azure"], "zdr": True}


def test_zdr_combines_with_flat_constructor_routing(set_routing):
    set_routing({"zdr": True})
    agent = _agent("openai/gpt-6-luna", provider_sort="price", provider_data_collection="deny")
    assert cch._provider_preferences_for_agent(agent) == {"sort": "price", "data_collection": "deny", "zdr": True}


def test_openrouter_profile_puts_zdr_on_the_wire():
    from providers import get_provider_profile

    profile = get_provider_profile("openrouter")
    body = profile.build_extra_body(provider_preferences={"zdr": True}, model="openai/gpt-6-luna")
    assert body["provider"] == {"zdr": True}
