"""Headless checks for the pause/resume demo; no network or API key.

    cd learn/pause_agent_demo
    python test_demo.py
"""

from __future__ import annotations

import asyncio

from demo import (
    experiment_1_pause_and_resume,
    experiment_2_wrap_tool_call_replays_tool,
    experiment_3_update_state_is_lost,
)


async def test_pause_after_tool_and_append_message() -> None:
    """Pause parks the graph after A; resume appends one user message."""
    for resume_value, expected_text in (
        ({"message": "Skip B and summarize A."}, "Skip B and summarize A."),
        ("Skip B and summarize A.", "Skip B and summarize A."),
    ):
        result = await experiment_1_pause_and_resume(resume_value)

        assert result["paused_next"] == ("PauseGate.before_model",), result
        assert result["paused_flag"] is True, result
        assert len(result["pending"]) == 1, result
        _, payload = result["pending"][0]
        assert payload["kind"] == "PauseRequest", payload
        assert "paused" in payload["message"].lower(), payload

        # The tool that was running when pause was clicked finished once.
        assert result["tool_executions"] == ["A"], result
        assert [m["type"] for m in result["paused_messages"]] == [
            "human",
            "ai",
            "tool",
        ], result
        assert result["paused_messages"][-1]["content"] == "result:A", result

        events = result["events"]
        assert events.index("tool_start:A") < events.index("pause_clicked")
        assert events.index("pause_clicked") < events.index("tool_end:A")
        assert events.index("tool_end:A") < events.index("resume_sent")

        # Resume ended the graph, cleared the flag, appended a HumanMessage
        # after the ToolMessage, and skipped B based on that message.
        assert result["final_next"] == (), result
        assert result["final_flag"] is False, result
        assert [m["type"] for m in result["final_messages"]] == [
            "human",
            "ai",
            "tool",
            "human",
            "ai",
        ], result
        assert result["final_messages"][3]["content"] == expected_text, result
        assert "skipped" in result["final_messages"][-1]["content"].lower(), result
        assert result["tool_executions"] == ["A"], result
        assert result["model_last_input"][-1] == ("human", expected_text), result


async def test_wrap_tool_call_after_handler_replays_tool() -> None:
    """An interrupt inside wrap_tool_call after handler() replays the tool."""
    result = await experiment_2_wrap_tool_call_replays_tool()

    assert len(result["pending"]) == 1, result
    assert result["pending"][0][1]["kind"] == "PauseRequest", result
    # The bug this experiment demonstrates: two executions for one model call.
    assert result["executions"] == ["A", "A"], result
    assert result["final_next"] == (), result
    assert result["final_flag"] is False, result
    assert [m["type"] for m in result["final_messages"]] == [
        "human",
        "ai",
        "tool",
        "human",
        "ai",
    ], result


async def test_aupdate_state_during_run_is_lost() -> None:
    """External state update is visible in a snapshot but not in the live run."""
    result = await experiment_3_update_state_is_lost()

    assert result["update_visible"] is True, result
    assert result["final_pending"] == [], result
    assert result["final_next"] == (), result
    assert not result["final_flag"], result
    assert result["tool_executions"] == ["A"], result
    assert [m["type"] for m in result["final_messages"]] == [
        "human",
        "ai",
        "tool",
        "ai",
    ], result
    assert result["final_messages"][-1]["content"] == "done", result


async def main() -> None:
    for test in (
        test_pause_after_tool_and_append_message,
        test_wrap_tool_call_after_handler_replays_tool,
        test_aupdate_state_during_run_is_lost,
    ):
        await test()
        print(f"ok: {test.__name__}")
    print("PAUSE AGENT DEMO: OK")


if __name__ == "__main__":
    asyncio.run(main())
