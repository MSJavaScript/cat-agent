"""Pause a running agent after a tool call, then resume with a user message.

Run from this directory:

    python demo.py

Three experiments, all offline (a tiny deterministic chat model, no API key,
no network):

1. The working mechanism: an out-of-band ``PauseController`` is flipped while
   a tool is running.  A middleware staged before the next model call writes
   ``pause_requested=True`` into agent state; a second middleware sees that
   state flag and calls LangGraph's ``interrupt()``.  The SSE/stream ends with
   an interrupt.  Resuming with ``Command(resume={"message": ...})`` clears the
   flag and appends a ``HumanMessage`` before the next model call.

2. Why the pause cannot live in ``wrap_tool_call`` after ``handler(request)``:
   an interrupt suspends the ToolNode and LangGraph replays the node from the
   top when it resumes, so the tool side effect runs twice.

3. Why a concurrent ``aupdate_state({"pause_requested": True})`` is not enough:
   the update is visible in a state snapshot, but the running graph finishes
   its current node from its own checkpoint branch and overwrites it.  The
   agent never pauses.

The written explanation and the mapping onto cat-agent are in README.md.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional, Sequence, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.tools import tool
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt
from pydantic import Field
from typing_extensions import NotRequired


# ---------------------------------------------------------------------------
# Shared pieces: pause flag in graph state + a process-local request signal
# ---------------------------------------------------------------------------


class PauseController:
    """A one-shot pause request shared by the HTTP endpoint and the agent.

    The graph is already running when the user clicks pause, so this is an
    in-process signal object (provided through runtime context), not a graph
    invocation.  The middleware consumes it at the next model boundary.
    """

    def __init__(self) -> None:
        self._requested = False
        self.log: List[str] = []

    def request_pause(self) -> None:
        self._requested = True
        self.log.append("request_pause")

    def take_pause_request(self) -> bool:
        requested = self._requested
        self._requested = False
        if requested:
            self.log.append("take_pause_request")
        return requested


class PauseContext(TypedDict):
    controller: PauseController


class PauseState(AgentState):
    # Real flag in the checkpointed agent state.  It is True while the graph
    # is parked on the pause interrupt, and False again after the resume.
    pause_requested: NotRequired[bool]


def _controller(runtime: Any) -> PauseController:
    context = runtime.context
    if isinstance(context, dict):
        return context["controller"]
    return context.controller


def _pause_text(value: Any) -> str:
    """Accept either a plain string or ``{"message": "..."}`` from the UI."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("message", "content", "text"):
            if isinstance(value.get(key), str):
                return value[key]
    raise ValueError(f"unsupported pause resume payload: {value!r}")


class DetectPauseRequest(AgentMiddleware):
    """Copy an out-of-band pause request into checkpointed agent state.

    This runs in ``before_model``: in a tool-calling ``create_agent`` graph
    that node is the first hook after ``tools`` returns.  It is a separate
    middleware from the gate so the flag is a real state field visible in the
    paused snapshot.
    """

    state_schema = PauseState

    async def abefore_model(self, state: PauseState, runtime: Any):
        if state.get("pause_requested"):
            return None
        if _controller(runtime).take_pause_request():
            return {"pause_requested": True}
        return None


class PauseGate(AgentMiddleware):
    """Interrupt when the state flag is set and append the resume message."""

    state_schema = PauseState

    async def abefore_model(self, state: PauseState, runtime: Any):
        if not state.get("pause_requested"):
            return None

        answer = interrupt(
            {
                "kind": "PauseRequest",
                "message": "Agent is paused. Send a message to continue.",
            }
        )
        text = _pause_text(answer)
        update: Dict[str, Any] = {"pause_requested": False}
        if text.strip():
            # On resume, returning a HumanMessage appends it to the same
            # message list the next model call will see.
            update["messages"] = [HumanMessage(content=text)]
        return update


# ---------------------------------------------------------------------------
# Deterministic model and tools used by all three experiments
# ---------------------------------------------------------------------------


class DemoModel(BaseChatModel):
    """Runs A, then either obeys a pause message or runs B, then finishes."""

    seen_batches: List[List[tuple[str, str]]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "pause-demo-model"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(
        self,
        messages: Sequence[BaseMessage],
        stop: Optional[Sequence[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen_batches.append(
            [(message.type, str(message.content)) for message in messages]
        )
        tool_names = [m.name for m in messages if isinstance(m, ToolMessage)]
        last = messages[-1] if messages else None

        if not tool_names:
            message = self._call("A", "call_A")
        elif isinstance(last, HumanMessage):
            if "skip" in str(last.content).lower():
                message = AIMessage(content="A finished; skipped B as requested.")
            else:
                message = self._call("B", "call_B")
        elif len(tool_names) == 1:
            message = self._call("B", "call_B")
        else:
            message = AIMessage(content="Finished A and B.")

        return ChatResult(generations=[ChatGeneration(message=message)])

    @staticmethod
    def _call(step: str, call_id: str) -> AIMessage:
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "slow_tool",
                    "args": {"step": step},
                    "id": call_id,
                    "type": "tool_call",
                }
            ],
        )


class OneShotToolModel(BaseChatModel):
    """Call one tool once, then answer 'done'."""

    tool_name: str = "slow_tool"

    @property
    def _llm_type(self) -> str:
        return "one-shot-tool-model"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(
        self,
        messages: Sequence[BaseMessage],
        stop: Optional[Sequence[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if not any(isinstance(m, ToolMessage) for m in messages):
            message = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": self.tool_name,
                        "args": {"value": "A"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            )
        else:
            message = AIMessage(content="done")
        return ChatResult(generations=[ChatGeneration(message=message)])


def pending_interrupts(snapshot: Any) -> List[tuple[str, Any]]:
    return [
        (str(item.id), item.value)
        for task in (getattr(snapshot, "tasks", None) or ())
        for item in (getattr(task, "interrupts", None) or ())
    ]


def message_log(messages: Sequence[BaseMessage]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for message in messages:
        row: Dict[str, Any] = {"type": message.type, "content": message.content}
        if isinstance(message, ToolMessage):
            row["name"] = message.name
        if isinstance(message, AIMessage) and message.tool_calls:
            row["tool_calls"] = [call["name"] for call in message.tool_calls]
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# 1. Pause after the tool call, resume with an appended user message
# ---------------------------------------------------------------------------


async def experiment_1_pause_and_resume(
    resume_value: Any = None,
) -> Dict[str, Any]:
    """Click pause while tool A is running; resume with 'skip B'."""
    if resume_value is None:
        resume_value = {"message": "Skip B and summarize A."}

    controller = PauseController()
    tool_started = asyncio.Event()
    release_tool = asyncio.Event()
    executions: List[str] = []
    events: List[str] = []

    @tool
    async def slow_tool(step: str) -> str:
        """Perform one slow, observable step."""
        events.append(f"tool_start:{step}")
        executions.append(step)
        if step == "A":
            # Give the 'user' a window to press pause while the tool runs.
            tool_started.set()
            await release_tool.wait()
        events.append(f"tool_end:{step}")
        return f"result:{step}"

    model = DemoModel()
    graph = create_agent(
        model=model,
        tools=[slow_tool],
        middleware=[DetectPauseRequest(), PauseGate()],
        state_schema=PauseState,
        context_schema=PauseContext,
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "pause-demo-1"}}
    context: PauseContext = {"controller": controller}

    task = asyncio.create_task(
        graph.ainvoke(
            {"messages": [HumanMessage(content="Run A, then B.")]},
            config,
            context=context,
        )
    )
    await tool_started.wait()
    events.append("pause_clicked")
    controller.request_pause()
    release_tool.set()
    await task

    paused = await graph.aget_state(config)
    pending = pending_interrupts(paused)
    paused_next = paused.next
    paused_flag = paused.values.get("pause_requested")
    paused_messages = message_log(paused.values.get("messages", []))

    events.append("resume_sent")
    await graph.ainvoke(Command(resume=resume_value), config, context=context)
    final = await graph.aget_state(config)
    final_messages = message_log(final.values.get("messages", []))
    final_flag = final.values.get("pause_requested")

    return {
        "events": events,
        "controller_log": controller.log,
        "pending": pending,
        "paused_next": paused_next,
        "paused_flag": paused_flag,
        "paused_messages": paused_messages,
        "final_next": final.next,
        "final_flag": final_flag,
        "final_messages": final_messages,
        "tool_executions": executions,
        "model_last_input": model.seen_batches[-1] if model.seen_batches else [],
    }


# ---------------------------------------------------------------------------
# 2. The tempting "after_tool_call" place inside wrap_tool_call replays tools
# ---------------------------------------------------------------------------


class PauseAfterToolHandler(AgentMiddleware):
    """Naive middleware: check the flag after invoking the wrapped tool."""

    state_schema = PauseState

    async def awrap_tool_call(self, request: Any, handler: Any):
        result = await handler(request)
        if request.state.get("pause_requested"):
            answer = interrupt(
                {
                    "kind": "PauseRequest",
                    "message": "Agent is paused. Send a message to continue.",
                }
            )
            return Command(
                update={
                    "messages": [result, HumanMessage(content=_pause_text(answer))],
                    "pause_requested": False,
                }
            )
        return result


async def experiment_2_wrap_tool_call_replays_tool() -> Dict[str, Any]:
    """Interrupting after handler() inside wrap_tool_call runs the tool twice."""
    executions: List[str] = []

    @tool
    async def side_effect_tool(value: str) -> str:
        """Record one externally visible side effect."""
        executions.append(value)
        return f"done:{value}"

    graph = create_agent(
        model=OneShotToolModel(tool_name="side_effect_tool"),
        tools=[side_effect_tool],
        middleware=[PauseAfterToolHandler()],
        state_schema=PauseState,
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "pause-demo-2"}}

    # Flag is already True when the tool runs, so the wrapper interrupts right
    # after handler(request) returns.
    await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Run the side effect once.")],
            "pause_requested": True,
        },
        config,
    )
    paused = await graph.aget_state(config)
    pending = pending_interrupts(paused)

    await graph.ainvoke(Command(resume={"message": "continue"}), config)
    final = await graph.aget_state(config)
    return {
        "pending": pending,
        "executions": executions,
        "final_next": final.next,
        "final_flag": final.values.get("pause_requested"),
        "final_messages": message_log(final.values.get("messages", [])),
    }


# ---------------------------------------------------------------------------
# 3. aupdate_state() cannot flip the flag of a currently-running graph
# ---------------------------------------------------------------------------


async def experiment_3_update_state_is_lost() -> Dict[str, Any]:
    """External aupdate_state() is immediately overwritten by the live run."""
    tool_started = asyncio.Event()
    release_tool = asyncio.Event()
    executions: List[str] = []

    @tool
    async def slow_tool(value: str) -> str:
        """Wait until the external state update has been written."""
        executions.append(value)
        tool_started.set()
        await release_tool.wait()
        return f"done:{value}"

    controller = PauseController()
    graph = create_agent(
        model=OneShotToolModel(tool_name="slow_tool"),
        tools=[slow_tool],
        middleware=[DetectPauseRequest(), PauseGate()],
        state_schema=PauseState,
        context_schema=PauseContext,
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "pause-demo-3"}}
    context: PauseContext = {"controller": controller}

    task = asyncio.create_task(
        graph.ainvoke(
            {"messages": [HumanMessage(content="Run one tool.")]},
            config,
            context=context,
        )
    )
    await tool_started.wait()

    # This is the naive "front-end writes pause into agent state" attempt.
    await graph.aupdate_state(config, {"pause_requested": True})
    after_update = await graph.aget_state(config)
    update_visible = after_update.values.get("pause_requested") is True

    release_tool.set()
    await task

    final = await graph.aget_state(config)
    return {
        "update_visible": update_visible,
        "final_next": final.next,
        "final_flag": final.values.get("pause_requested"),
        "final_pending": pending_interrupts(final),
        "final_messages": message_log(final.values.get("messages", [])),
        "tool_executions": executions,
    }


# ---------------------------------------------------------------------------
# narrative output
# ---------------------------------------------------------------------------


async def main() -> None:
    print("=" * 78)
    print("1. Pause after tool A, then resume with an appended user message")
    result = await experiment_1_pause_and_resume()
    print(f"  events               : {result['events']}")
    print(f"  paused next          : {result['paused_next']}")
    print(f"  paused flag          : {result['paused_flag']!r}")
    print(f"  pending interrupts   : {[(i, v['kind'], v['message']) for i, v in result['pending']]}")
    print(f"  paused messages      : {[(m['type'], m['content']) for m in result['paused_messages']]}")
    print(f"  final next           : {result['final_next']}")
    print(f"  final flag           : {result['final_flag']!r}")
    print(f"  final messages       : {[(m['type'], m['content']) for m in result['final_messages']]}")
    print(f"  tool executions      : {result['tool_executions']}")
    print("  -> the tool is not replayed; the resumed HumanMessage is appended")
    print("     after the ToolMessage, so the next model call can change its plan.")
    assert result["paused_flag"] is True
    assert len(result["pending"]) == 1
    assert result["paused_next"]
    assert result["tool_executions"] == ["A"]
    assert result["final_next"] == ()
    assert result["final_flag"] is False

    print("=" * 78)
    print("2. Calling interrupt() after handler() inside wrap_tool_call")
    replay = await experiment_2_wrap_tool_call_replays_tool()
    print(f"  pending interrupts   : {[(i, v['kind']) for i, v in replay['pending']]}")
    print(f"  tool executions      : {replay['executions']}")
    print(f"  final messages       : {[(m['type'], m['content']) for m in replay['final_messages']]}")
    print("  -> the tool side effect ran twice: LangGraph re-executes the")
    print("     suspended ToolNode from the top on resume.")
    assert len(replay["pending"]) == 1
    assert replay["executions"] == ["A", "A"]
    assert replay["final_next"] == ()
    assert replay["final_flag"] is False

    print("=" * 78)
    print("3. aupdate_state({'pause_requested': True}) during the live run")
    lost = await experiment_3_update_state_is_lost()
    print(f"  visible right after update : {lost['update_visible']}")
    print(f"  final next                 : {lost['final_next']}")
    print(f"  final flag                 : {lost['final_flag']!r}")
    print(f"  final pending interrupts   : {lost['final_pending']}")
    print(f"  final messages             : {[(m['type'], m['content']) for m in lost['final_messages']]}")
    print("  -> the snapshot briefly shows True, but the live graph writes its")
    print("     next checkpoint without that update; no interrupt is raised.")
    assert lost["update_visible"] is True
    assert lost["final_next"] == ()
    assert not lost["final_pending"]
    assert not lost["final_flag"]

    print()
    print("SUMMARY")
    print("  * Put the pause flag in agent state, but feed it through a")
    print("    request signal observed at a graph boundary; do not aupdate_state")
    print("    a running thread.")
    print("  * In current LangChain there is no after_tool_call hook.  Use")
    print("    before_model (the boundary right after tools) to set the flag and")
    print("    interrupt; do not call interrupt after handler() in wrap_tool_call.")
    print("  * Resume with Command(resume=...); the gate clears the flag and")
    print("    appends a HumanMessage for the next model turn.")


if __name__ == "__main__":
    asyncio.run(main())
