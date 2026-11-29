"""Regression tests for the jobmanager agent's update-stream consumer.

``run_job_agent`` reads the inner agent graph with ``stream_mode="updates"``.
It used to assume every update was a dict, but a node may return ``None``
(``after_model`` middleware does that when it has nothing to add), and
LangGraph reports it as ``{node: None}``.  That raised ``AttributeError`` right
after the model turn, before the tool node ran.  In production the manager's
retry loop swallowed the exception and reported only the misleading
"Agent can not preprocess the job".

The tests also check that the middleware added for unparseable tool calls
(``recover_invalid_tool_calls``) actually works in the jobmanager graph.

Run from the repository root:

    python -m check.test_jobmanager_agent
"""

from __future__ import annotations

import asyncio
import tempfile

from langchain.messages import ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from catagent.invalid_tool_calls import REPAIR_TOOL_NAME
from catagent.jobmanager.agent.agent import JobManagerAgent, run_job_agent
from check.scripted_model import ScriptedModel


def check(name: str, condition: bool, detail: str = "") -> None:
    if not condition:
        raise AssertionError(f"{name}: {detail}")
    print(f"  ok: {name}")


class FakeProvider:
    """The tools only read provider metadata; nothing leaves the process."""

    def get_resources(self):
        return [{"machine_name": "fake", "n_cpu_core": 1}]

    def get_job_env(self, provider_id, job_env_name):
        return {"name": job_env_name, "softwares": []}

    def get_remote_files_list(self):
        return []


def structured_output_call(n_jobs: int = 1, batch: bool = False) -> dict:
    return {
        "phase": "preprocessing",
        "preprocessing_output": {
            "batch_job": batch,
            "n_jobs": n_jobs,
            "n_groups": None if not batch else n_jobs,
            "group_dirs": ["vol_*"] if batch else None,
        },
    }


def build_agent(model: ScriptedModel):
    job_agent = JobManagerAgent(providers={"fake": FakeProvider()})
    return job_agent.create(model=model, checkpointer=InMemorySaver())


async def run_preprocessing(agent, local_dir: str, thread_id: str) -> dict:
    return await run_job_agent(
        agent,
        phase="preprocessing",
        thread_id=thread_id,
        local_dir=local_dir,
        log_msg=False,
        provider_id="fake",
        job_env_name="fake",
    )


async def test_none_update_does_not_abort_the_turn() -> None:
    """A ``None`` after_model update must be skipped, not crash the reader."""
    with tempfile.TemporaryDirectory() as tmp:
        model = (
            ScriptedModel()
            .call_tool("execute_shell", {"command": "echo hello", "cwd": tmp},
                       id="call_ls")
            .call_tool("JobManagerAgentOutput", structured_output_call(),
                       id="call_final")
        )
        agent = build_agent(model)
        response = await run_preprocessing(agent, tmp, "jm-none-update")

        check(
            "the agent produced preprocessing output",
            (response.get("preprocessing_output") or {}).get("n_jobs") == 1,
            f"{response}",
        )
        check(
            "the model was called again after the tool ran",
            len(model.invoke_log) == 2,
            f"{model.invoke_log}",
        )
        check(
            "the tool result reached the second model call",
            model.invoke_log[1]["tool_statuses"] == ["success"],
            f"{model.invoke_log[1]}",
        )

        state = await agent.aget_state(
            {"configurable": {"thread_id": "jm-none-update"}}
        )
        tools = [
            message for message in state.values.get("messages") or []
            if isinstance(message, ToolMessage)
            and message.tool_call_id == "call_ls"
        ]
        check(
            "execute_shell really ran",
            len(tools) == 1 and "hello" in str(tools[0].content),
            f"{tools}",
        )
        check(
            "the structured response was extracted",
            state.values.get("structured_response") is not None,
            f"{state.values.get('structured_response')}",
        )


async def test_invalid_tool_call_is_repaired() -> None:
    """The invalid-call middleware also works in the jobmanager graph."""
    with tempfile.TemporaryDirectory() as tmp:
        model = (
            ScriptedModel()
            .call_invalid_tool(
                "edit_file",
                "{'file_path': 'run.sh', 'lines': ['",
                error="JSONDecodeError: Expecting value",
                id="call_bad",
            )
            .call_tool("JobManagerAgentOutput", structured_output_call(),
                       id="call_final")
        )
        agent = build_agent(model)
        response = await run_preprocessing(agent, tmp, "jm-invalid-call")

        check(
            "the malformed call did not end the run",
            (response.get("preprocessing_output") or {}).get("n_jobs") == 1,
            f"{response}",
        )
        check(
            "the model retried with the error reply",
            len(model.invoke_log) == 2
            and model.invoke_log[1]["tool_statuses"] == ["error"],
            f"{model.invoke_log}",
        )
        state = await agent.aget_state(
            {"configurable": {"thread_id": "jm-invalid-call"}}
        )
        repairs = [
            message for message in state.values.get("messages") or []
            if isinstance(message, ToolMessage)
            and message.name == REPAIR_TOOL_NAME
        ]
        check(
            "the error reply answers the malformed call",
            len(repairs) == 1
            and repairs[0].tool_call_id == "call_bad"
            and repairs[0].status == "error",
            f"{repairs}",
        )


async def main() -> None:
    print("jobmanager agent: None updates")
    await test_none_update_does_not_abort_the_turn()
    print("jobmanager agent: invalid tool call")
    await test_invalid_tool_call_is_repaired()
    print("\nJOBMANAGER AGENT STREAM TEST: OK")


if __name__ == "__main__":
    asyncio.run(main())
