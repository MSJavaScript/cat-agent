"""Regression test for unparseable tool calls in the orchestrator and StepNode.

Providers occasionally emit a tool call whose arguments are truncated or
otherwise invalid JSON.  LangChain keeps such a call in
``AIMessage.invalid_tool_calls`` and leaves ``tool_calls`` empty, so a loop that
only checks ``tool_calls`` treats the turn as finished:

* the orchestrator returns to the outer workflow without doing the work; the
  preparation request stays ``sent=True`` and the run waits forever;
* the StepNode skips the work and finalizes (reporting a result for a step
  that never ran).

The fix answers the malformed call with an error ``ToolMessage`` and asks the
model again, up to ``MAX_REPAIR_ROUNDS`` times.  This test covers:

* the real orchestrator graph (``recover_invalid_tool_calls`` middleware):
  one retry succeeds, and a model that keeps failing is bounded;
* the real StepNode graph: an invalid call is repaired before finalization;
* ``route_after_model`` routing for the edge cases (valid/mixed calls,
  already answered calls, exhausted retries, finalization).

Run from the repository root:

    python -m check.test_agent_invalid_tool_calls
"""

from __future__ import annotations

import asyncio

import httpx
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END

from catagent.invalid_tool_calls import (
    MAX_REPAIR_ROUNDS,
    REPAIR_TOOL_NAME,
    unanswered_invalid_tool_calls,
)
from catagent.stepnode.stepnode import create_stepnode_agent, route_after_model
from catagent.workflow.orchestrator import create_orchestrator_agent
from check.common import REPO_ROOT
from check.scripted_model import ScriptedModel

SYSTEM_SKILLS = REPO_ROOT / "src" / "catagent" / "system_skills"
JOB_MANAGER_URL = "http://mock-jobmanager"


def check(name: str, condition: bool, detail: str = "") -> None:
    if not condition:
        raise AssertionError(f"{name}: {detail}")
    print(f"  ok: {name}")


def system_skills(*names: str) -> list[str]:
    paths = [SYSTEM_SKILLS / name for name in names]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"missing system skill: {path}")
    return [str(path) for path in paths]


def mock_transport() -> httpx.MockTransport:
    """The job tools are built but never called in this test."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "not used"})
    return httpx.MockTransport(handler)


def invalid_ai(call_id: str, name: str = "edit_file") -> AIMessage:
    return AIMessage(content="", invalid_tool_calls=[{
        "type": "invalid_tool_call",
        "id": call_id,
        "name": name,
        "args": "{'path': 'run.sh', 'content': '#!/bin/bash\\n",
        "error": "JSONDecodeError: Expecting value",
    }])


async def test_orchestrator_valid_tool_call_still_runs() -> None:
    """The new after_model node must not disturb the normal tool loop."""
    model = (
        ScriptedModel()
        .call_tool("get_current_phase", {}, id="call_phase")
        .say("Preparation phase confirmed.")
    )
    async with httpx.AsyncClient(transport=mock_transport()) as client:
        agent = create_orchestrator_agent(
            model=model,
            system_skill_path=system_skills(
                "orchestrator_prompt.md", "bash_tips.md",
                "file_and_state_management.md"),
            job_manager_url=JOB_MANAGER_URL,
            http_client=client,
            checkpointer=InMemorySaver(),
        )
        config = {"configurable": {"thread_id": "valid-tool-orchestrator"}}
        await agent.ainvoke(
            {
                "messages": [HumanMessage(content="which phase is it?")],
                "loaded_skills": {},
                "steps": {},
                "raw_plan_dict": {},
                "phase": "preparation",
            },
            config,
        )
        state = await agent.aget_state(config)

    check("the valid call ran and the model answered",
          len(model.invoke_log) == 2, f"{model.invoke_log}")
    check(
        "the tool result is in the conversation",
        model.invoke_log[1]["tool_statuses"] == ["success"],
        f"{model.invoke_log[1]}",
    )
    tool_messages = [
        message for message in state.values.get("messages") or []
        if isinstance(message, ToolMessage)
    ]
    check(
        "the tool result answers the real call",
        len(tool_messages) == 1
        and tool_messages[0].tool_call_id == "call_phase"
        and "preparation phase" in str(tool_messages[0].content),
        f"{tool_messages}",
    )


async def test_orchestrator_retries_invalid_tool_call() -> None:
    """One malformed call is answered and the model gets a second turn."""
    model = (
        ScriptedModel()
        .call_invalid_tool(
            "edit_file",
            "{'path': 'run.sh', 'content': '#!/bin/bash\\n",
            error="JSONDecodeError: Expecting value: line 1 column 112",
            id="call_bad",
        )
        .say("Input generator written.")
    )
    async with httpx.AsyncClient(transport=mock_transport()) as client:
        agent = create_orchestrator_agent(
            model=model,
            system_skill_path=system_skills(
                "orchestrator_prompt.md", "bash_tips.md",
                "file_and_state_management.md"),
            job_manager_url=JOB_MANAGER_URL,
            http_client=client,
            checkpointer=InMemorySaver(),
        )
        config = {"configurable": {"thread_id": "invalid-tool-orchestrator"}}
        await agent.ainvoke(
            {
                "messages": [HumanMessage(content="write the input generator")],
                "loaded_skills": {},
                "steps": {},
                "raw_plan_dict": {},
                "phase": "preparation",
            },
            config,
        )
        state = await agent.aget_state(config)

    check("the model was called twice", len(model.invoke_log) == 2,
          f"{model.invoke_log}")
    check(
        "the retry saw the error reply",
        model.invoke_log[1]["tool_statuses"] == ["error"],
        f"{model.invoke_log[1]}",
    )
    messages = state.values.get("messages") or []
    kinds = [type(message).__name__ for message in messages]
    check(
        "the repair sits between the two model turns",
        kinds == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"],
        f"{kinds}",
    )
    repair = messages[2]
    check(
        "the repair answers the malformed call",
        repair.tool_call_id == "call_bad"
        and repair.status == "error"
        and repair.name == REPAIR_TOOL_NAME,
        f"{repair}",
    )
    check(
        "the turn ended (no pending continuation)",
        not state.next,
        f"next={state.next}",
    )


async def test_orchestrator_stops_after_repair_budget() -> None:
    """A model that keeps emitting invalid JSON cannot loop forever."""
    model = ScriptedModel()
    for index in range(MAX_REPAIR_ROUNDS + 2):
        model.call_invalid_tool("edit_file", "{broken", id=f"call_bad_{index}")

    async with httpx.AsyncClient(transport=mock_transport()) as client:
        agent = create_orchestrator_agent(
            model=model,
            system_skill_path=system_skills(
                "orchestrator_prompt.md", "bash_tips.md",
                "file_and_state_management.md"),
            job_manager_url=JOB_MANAGER_URL,
            http_client=client,
            checkpointer=InMemorySaver(),
        )
        config = {"configurable": {"thread_id": "invalid-tool-exhausted"}}
        await agent.ainvoke(
            {
                "messages": [HumanMessage(content="keep writing")],
                "loaded_skills": {},
                "steps": {},
                "raw_plan_dict": {},
                "phase": "preparation",
            },
            config,
        )
        state = await agent.aget_state(config)

    check(
        "the model is retried exactly MAX_REPAIR_ROUNDS times",
        len(model.invoke_log) == MAX_REPAIR_ROUNDS + 1,
        f"{len(model.invoke_log)} calls",
    )
    repairs = [
        message for message in state.values.get("messages") or []
        if isinstance(message, ToolMessage) and message.name == REPAIR_TOOL_NAME
    ]
    check(
        "every malformed call is recorded as an error reply",
        len(repairs) == len(model.invoke_log),
        f"{len(repairs)} repairs",
    )
    check("the turn ended", not state.next, f"next={state.next}")


async def test_stepnode_repairs_before_finalization() -> None:
    """The StepNode retries a malformed call instead of finalizing at once."""
    model = (
        ScriptedModel()
        .call_invalid_tool(
            "edit_file",
            "{'path': 'run.sh', 'content': '#!/bin/bash\\n",
            error="JSONDecodeError: Expecting value",
            id="call_bad",
        )
        .say("Input generator written.")
        .call_tool("RawStepResult",
                   {"status": "success", "summary": "wrote run.sh"},
                   id="call_final")
    )
    async with httpx.AsyncClient(transport=mock_transport()) as client:
        agent = create_stepnode_agent(
            model=model,
            checkpointer=InMemorySaver(),
            job_manager_url=JOB_MANAGER_URL,
            http_client=client,
            system_skill_pathes=system_skills(
                "stepnode_prompt.md", "file_and_state_management.md",
                "job_submission.md", "file_processing_for_step_node.md"),
        )
        config = {"configurable": {"thread_id": "invalid-tool-stepnode"}}
        await agent.ainvoke(
            {
                "messages": [HumanMessage(content="write run.sh")],
                "stepnode_finalization": False,
            },
            config,
        )
        state = await agent.aget_state(config)

    check("the model was called three times", len(model.invoke_log) == 3,
          f"{model.invoke_log}")
    check(
        "the retry saw the error reply",
        model.invoke_log[1]["tool_statuses"] == ["error"],
        f"{model.invoke_log[1]}",
    )
    messages = state.values.get("messages") or []
    kinds = [type(message).__name__ for message in messages]
    check(
        "the repair runs before the retried answer",
        kinds == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"],
        f"{kinds}",
    )
    check(
        "the repair answers the malformed call",
        messages[2].tool_call_id == "call_bad" and messages[2].status == "error",
        f"{messages[2]}",
    )
    step_result = state.values.get("step_result")
    check(
        "the step still finalizes with the model's summary",
        step_result is not None and step_result.status == "success",
        f"{step_result}",
    )


def test_route_after_model_edges() -> None:
    """Direct routing checks for the cases the integration tests do not cover."""
    valid = AIMessage(content="", tool_calls=[{
        "name": "edit_file", "args": {"path": "a"},
        "id": "call_ok", "type": "tool_call",
    }])

    command = route_after_model({
        "messages": [HumanMessage(content="x"), valid],
        "stepnode_finalization": False,
    })
    check("a valid tool call still goes to the tool node",
          command.goto == "tool_node", f"{command.goto}")

    mixed = AIMessage(
        content="",
        tool_calls=[{"name": "edit_file", "args": {"path": "a"},
                     "id": "call_ok", "type": "tool_call"}],
        invalid_tool_calls=[{"type": "invalid_tool_call", "id": "call_bad",
                             "name": "read_file", "args": "{", "error": "bad"}],
    )
    command = route_after_model({
        "messages": [HumanMessage(content="x"), mixed],
        "stepnode_finalization": False,
    })
    check("a mixed response is left to the regular tool loop",
          command.goto == "tool_node", f"{command.goto}")

    command = route_after_model({
        "messages": [HumanMessage(content="x"), invalid_ai("call_bad")],
        "stepnode_finalization": False,
    })
    repairs = [message for message in command.update["messages"]
               if isinstance(message, ToolMessage)]
    check("an invalid-only response is repaired and retried",
          command.goto == "model_node"
          and len(repairs) == 1
          and repairs[0].tool_call_id == "call_bad"
          and "stepnode_finalization" not in command.update,
          f"goto={command.goto} update={command.update}")

    history = [HumanMessage(content="x")]
    for index in range(MAX_REPAIR_ROUNDS):
        history.append(invalid_ai(f"call_bad_{index}"))
        history.append(ToolMessage(status="error", name=REPAIR_TOOL_NAME,
                                   tool_call_id=f"call_bad_{index}",
                                   content="retry"))
    history.append(invalid_ai("call_bad_last"))
    command = route_after_model({
        "messages": history,
        "stepnode_finalization": False,
    })
    check("the retry budget is bounded and finalization is forced",
          command.goto == "model_node"
          and command.update.get("stepnode_finalization") is True,
          f"goto={command.goto} update={command.update}")

    command = route_after_model({
        "messages": [HumanMessage(content="x"), invalid_ai("call_bad")],
        "stepnode_finalization": True,
    })
    check("finalization never re-enters the repair loop",
          command.goto == END and command.update is None,
          f"goto={command.goto} update={command.update}")

    answered = [
        HumanMessage(content="x"),
        invalid_ai("call_bad"),
        ToolMessage(status="error", name=REPAIR_TOOL_NAME,
                    tool_call_id="call_bad", content="retry"),
    ]
    command = route_after_model({
        "messages": answered,
        "stepnode_finalization": False,
    })
    check("an already answered invalid call is not repaired twice",
          not unanswered_invalid_tool_calls(answered),
          f"{unanswered_invalid_tool_calls(answered)}")
    check("the answered call moves on to finalization",
          command.goto == "model_node"
          and command.update == {"stepnode_finalization": True},
          f"goto={command.goto} update={command.update}")

    plain = AIMessage(content="All done.")
    command = route_after_model({
        "messages": [HumanMessage(content="x"), plain],
        "stepnode_finalization": False,
    })
    check("a plain answer keeps the old finalization behaviour",
          command.goto == "model_node"
          and command.update == {"stepnode_finalization": True},
          f"goto={command.goto} update={command.update}")


async def main() -> None:
    print("orchestrator: normal tool loop")
    await test_orchestrator_valid_tool_call_still_runs()
    print("orchestrator: single repair")
    await test_orchestrator_retries_invalid_tool_call()
    print("orchestrator: bounded repair")
    await test_orchestrator_stops_after_repair_budget()
    print("stepnode: repair before finalization")
    await test_stepnode_repairs_before_finalization()
    print("stepnode: route_after_model edges")
    test_route_after_model_edges()
    print("\nINVALID TOOL CALL RECOVERY TEST: OK")


if __name__ == "__main__":
    asyncio.run(main())
