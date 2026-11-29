from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from typing import List
from pydantic import Field

def _tool_names(tools) -> List[str]:
    names: List[str] = []
    for tool in tools:
        if isinstance(tool, dict):
            names.append((tool.get("function") or {}).get("name") or tool.get("name"))
        else:
            # A bound schema (``with_structured_output``) is a plain class.
            names.append(getattr(tool, "name", None) or getattr(tool, "__name__", str(tool)))
    return names

class ScriptedModel(BaseChatModel):
    """Chat model that replays a scripted list of responses.

    Builder helpers append to the script; the agent pops one response per
    model turn. Logs record what the agent actually did with the model.
    """
    responses: List[AIMessage] = Field(default_factory=list)
    bind_log: List[List[str]] = Field(default_factory=list)    # every bind_tools() call
    invoke_log: List[dict] = Field(default_factory=list)       # every _generate() call

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def say(self, content: str) -> "ScriptedModel":
        """Script a plain (final) answer."""
        self.responses.append(AIMessage(content=content))
        return self

    def call_tool(self, name: str, args: dict, id: str | None = None) -> "ScriptedModel":
        """Script a tool call — the agent will execute the REAL tool."""
        self.responses.append(AIMessage(content="", tool_calls=[{
            "name": name, "args": args,
            "id": id or f"call_{len(self.responses) + 1}", "type": "tool_call",
        }]))
        return self

    def call_invalid_tool(self, name: str, raw_args: str,
                          error: str = "argument parsing failed",
                          id: str | None = None) -> "ScriptedModel":
        """Script a tool call whose arguments are not valid JSON.

        Providers report these in ``AIMessage.invalid_tool_calls`` and leave
        ``tool_calls`` empty.  The agent must answer the call with an error
        ``ToolMessage`` instead of treating the turn as finished.
        """
        self.responses.append(AIMessage(content="", invalid_tool_calls=[{
            "name": name, "args": raw_args,
            "id": id or f"call_{len(self.responses) + 1}",
            "error": error, "type": "invalid_tool_call",
        }]))
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.invoke_log.append({
            "n_messages": len(messages),
            "kwargs_tools": _tool_names(kwargs.get("tools", [])),
            "message_types": [m.type for m in messages],
            "tool_statuses": [getattr(m, "status", None)
                              for m in messages if m.type == "tool"],
        })
        if not self.responses:
            raise RuntimeError(
                f"ScriptedModel ran out of scripted responses after "
                f"{len(self.invoke_log)} model calls — add more .say()/.call_tool()."
            )
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        # direct async path, so ainvoke() doesn't hop to a thread executor
        return self._generate(messages, stop, run_manager, **kwargs)

    def bind_tools(self, tools, **kwargs):
        # record what the agent binds (and WHEN — once or per turn), then
        # return self, i.e. the scripted model ignores tool schemas entirely.
        self.bind_log.append(_tool_names(tools))
        return self
