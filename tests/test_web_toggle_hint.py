"""The agent must blame the «Веб» toggle, not claim search is broken.

2026-10-30: the owner asked Odysseus something that needed the internet and got
"веб-поиск сейчас не работает". Search was fine — the composer's «Веб» toggle was
off, `tool_policy.web_search_enabled_for_turn()` correctly removed web_search and
web_fetch, and the model, seeing no tool, reported a failure it could not see.
These tests pin the prompt block that names the toggle instead.
"""

from src.agent_loop import WEB_TOOL_NAMES, _assemble_prompt, _web_toggle_hint

HINT_MARK = "switched off for this turn"


def _prompt(**kwargs) -> str:
    return _assemble_prompt({"web_search", "web_fetch", "read_file"}, **kwargs)


def test_hint_when_web_requested_but_toggle_removed_every_web_tool():
    prompt = _prompt(disabled_tools=set(WEB_TOOL_NAMES), web_requested=True)

    assert HINT_MARK in prompt
    assert "«Веб»" in prompt
    # The point of the fix: the model must not repeat the false claim.
    assert "Never say that web search is broken" in prompt


def test_no_hint_when_the_turn_did_not_ask_for_the_web():
    """A coding turn with the toggle off must not explain the toggle."""
    prompt = _prompt(disabled_tools=set(WEB_TOOL_NAMES), web_requested=False)

    assert HINT_MARK not in prompt


def test_no_hint_when_web_tools_survived():
    prompt = _prompt(disabled_tools={"read_file"}, web_requested=True)

    assert HINT_MARK not in prompt


def test_no_hint_when_only_one_web_tool_survived():
    """Partial survival still leaves the agent able to reach the web."""
    prompt = _prompt(disabled_tools={"web_fetch"}, web_requested=True)

    assert HINT_MARK not in prompt


def test_compact_prompt_carries_the_same_hint():
    prompt = _assemble_prompt(
        {"web_search", "web_fetch"},
        disabled_tools=set(WEB_TOOL_NAMES),
        compact=True,
        web_requested=True,
    )

    assert HINT_MARK in prompt


def test_compact_prompt_omits_hint_without_a_web_request():
    prompt = _assemble_prompt(
        {"web_search", "web_fetch"},
        disabled_tools=set(WEB_TOOL_NAMES),
        compact=True,
        web_requested=False,
    )

    assert HINT_MARK not in prompt


def test_helper_returns_empty_string_rather_than_none():
    """Callers append the result unconditionally; None would render as 'None'."""
    assert _web_toggle_hint(False, set()) == ""
    assert _web_toggle_hint(True, {"web_search"}) == ""
