"""Recovery for model turns whose tool-call arguments could not be parsed.

Providers occasionally emit a truncated or otherwise malformed tool call.  The
LangChain adapter keeps such a call in ``AIMessage.invalid_tool_calls`` instead
of ``tool_calls``.  A loop that only looks at ``tool_calls`` therefore treats
the turn as finished:

* the orchestrator returns to the outer workflow without doing the requested
  work, so a preparation request stays ``sent=True`` and the step never runs;
* the StepNode jumps straight to finalization and reports a step result for
  work that never happened.

Both loops use the helpers here to answer every unparseable call with an error
``ToolMessage`` and call the model again, so it can repair its own output.
This mirrors what ``langchain.agents``' tool node does for the calls it is
asked to execute (``_patch_invalid_tool_calls``), but it also covers the much
more common case where *no* call was parseable and the tool node never runs.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage

logger = logging.getLogger(__name__)

# Marker put on the synthetic replies so an operator can grep for them.
REPAIR_TOOL_NAME = "_invalid_tool_call"

# Consecutive repair rounds allowed before the loop gives up.  A malformed call
# is usually a one-off truncation; repeating it three times means the model is
# stuck, and retrying forever would only burn tokens.
MAX_REPAIR_ROUNDS = 3


def _invalid_call_id(tool_call: Dict[str, Any], index: int) -> str:
    """Return the call id, inventing a stable one when the provider omitted it."""
    return tool_call.get("id") or f"invalid-tool-call-{index}"


def _last_ai_message(messages: Sequence[AnyMessage]) -> Optional[AIMessage]:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            return message
    return None


def unanswered_invalid_tool_calls(
    messages: Sequence[AnyMessage],
) -> List[Dict[str, Any]]:
    """Return the last AI message's malformed tool calls that have no reply yet.

    A mixed response (some calls parsed, some did not) is left alone: the
    regular tool loop executes the valid calls and LangChain answers the
    malformed ones before the next model request, so the model already gets a
    chance to recover.  Only a response with *no* usable call would silently
    end the turn, and that is what this function reports.
    """
    last_ai = _last_ai_message(messages)
    if last_ai is None or last_ai.tool_calls:
        return []

    invalid = list(getattr(last_ai, "invalid_tool_calls", None) or [])
    if not invalid:
        return []

    answered = {
        message.tool_call_id
        for message in messages
        if isinstance(message, ToolMessage)
    }
    return [
        tool_call
        for index, tool_call in enumerate(invalid)
        if _invalid_call_id(tool_call, index) not in answered
    ]


def repair_rounds(messages: Sequence[AnyMessage]) -> int:
    """Count the repair rounds still trailing at the end of the conversation.

    Walks back over the pairs this module appends (an ``AIMessage`` with only
    malformed calls followed by a repair ``ToolMessage``).  The first message
    that is not part of such a pair ends the count, so any real progress
    (a valid tool call, a plain answer, a new user message) resets it.
    """
    rounds = 0
    for message in reversed(messages):
        if isinstance(message, ToolMessage) and message.name == REPAIR_TOOL_NAME:
            rounds += 1
        elif (
            isinstance(message, AIMessage)
            and getattr(message, "invalid_tool_calls", None)
            and not message.tool_calls
        ):
            continue
        else:
            break
    return rounds


def _repair_message(tool_call: Dict[str, Any], index: int) -> ToolMessage:
    name = tool_call.get("name") or "unknown"
    error = tool_call.get("error") or "the arguments could not be parsed"
    return ToolMessage(
        status="error",
        name=REPAIR_TOOL_NAME,
        tool_call_id=_invalid_call_id(tool_call, index),
        content=(
            f"Your `{name}` call was NOT executed: its arguments could not be "
            f"parsed ({error}). The arguments must be one complete, valid JSON "
            "object. Call the tool again with the full arguments. If a value is "
            "too long (a whole file, a heredoc, ...), split the work into "
            "several smaller tool calls instead of truncating it."
        ),
    )


def invalid_tool_call_recovery(
    messages: Sequence[AnyMessage],
    *,
    source: str,
) -> Optional[Tuple[List[ToolMessage], bool]]:
    """Plan the recovery of a model turn with unparseable tool calls.

    Returns ``None`` when the last AI message has no malformed calls to answer.
    Otherwise returns ``(repair_messages, retry)``:

    * ``repair_messages`` answer the malformed calls with an error
      ``ToolMessage`` and must be added to the conversation;
    * ``retry`` is ``True`` while a repair round is still allowed and the model
      should be called again.  When it is ``False`` the budget is exhausted:
      the caller still records the error messages, but should end the turn
      instead of looping (the model is stuck producing invalid JSON).
    """
    pending = unanswered_invalid_tool_calls(messages)
    if not pending:
        return None

    names = [tool_call.get("name") or "unknown" for tool_call in pending]
    rounds = repair_rounds(messages)
    repairs = [
        _repair_message(tool_call, index)
        for index, tool_call in enumerate(pending)
    ]

    if rounds >= MAX_REPAIR_ROUNDS:
        logger.error(
            "%s model produced %d unparseable tool call(s) after %d repair "
            "round(s); giving up on them: %s",
            source, len(pending), rounds, names,
        )
        return repairs, False

    logger.warning(
        "%s model produced %d unparseable tool call(s); asking it to retry "
        "(round %d/%d): %s",
        source, len(pending), rounds + 1, MAX_REPAIR_ROUNDS, names,
    )
    return repairs, True
