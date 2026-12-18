# Pausing a running agent and appending a user message

A standalone `langchain.agents.create_agent` demo for the cat-agent "Pause"
button + dialog: click pause while the agent is working, let it stop at the next
model boundary, then resume with a new user message appended to the transcript.

```bash
cd learn/pause_agent_demo
python demo.py        # narrative output
python test_demo.py   # assertions only
```

No API key, network, or jobmanager is needed. The demo uses a deterministic
fake chat model and two small tools, with `langchain==1.3.15` /
`langgraph==1.2.11` (the versions pinned by this repo).

## Short answer

The proposed shape works, with two important corrections:

1. **Put the pause flag in agent state, but do not set it with
   `aupdate_state()` on a running thread.** A concurrent `aupdate_state()`
   writes a checkpoint that is immediately superseded by the live graph's next
   checkpoint; the flag disappears and the agent never pauses.
   Instead, keep a small process-local `PauseController` (a one-shot request
   signal) in runtime context. At a graph boundary a detector middleware
   consumes the request and writes `pause_requested=True` into agent state;
   a gate middleware sees the state flag and calls `interrupt()`.
2. **Current LangChain has no `after_tool_call` middleware hook, and
   `wrap_tool_call` is the wrong place to call `interrupt()` after
   `handler(request)`.** The middleware hooks in this version are
   `before_agent`, `after_agent`, `before_model`, `after_model`,
   `wrap_model_call`, and `wrap_tool_call`. An interrupt inside
   `wrap_tool_call` suspends the ToolNode, and LangGraph re-executes the node
   from the top on resume — the tool runs a second time. In the
   `create_agent` graph the hook right after tools is **`before_model`**
   (`model → after_model → tools → before_model → model`). Use that boundary.

## What the working mechanism does

```
run in progress:
  tool A running ── user clicks Pause ──► controller.request_pause()
       │
       ▼ (tool batch finishes)
  DetectPauseRequest.before_model   consumes request, writes
                                    {"pause_requested": True}
       │
       ▼
  PauseGate.before_model            sees state flag, calls interrupt({...})
       │
       ▼
  graph parked; stream emits type="interrupt", interrupt_id=...
  state: pause_requested=True, messages=[..., ToolMessage(A)]

resume:
  Command(resume={"message": "Skip B and summarize A."})
       │
       ▼
  PauseGate.before_model re-runs, interrupt() returns the answer:
      {"pause_requested": False,
       "messages": [HumanMessage("Skip B and summarize A.")]}
       │
       ▼
  model sees [... ToolMessage(A), HumanMessage(new instruction), ...]
  and continues (hello, tool A is not replayed).
```

The state field is a real checkpointed field:

```python
class PauseState(AgentState):
    pause_requested: NotRequired[bool]
```

Two middlewares share it. `DetectPauseRequest` copies the out-of-band signal
into state; `PauseGate` calls `interrupt()` and, on resume, clears the flag and
appends the user message:

```python
class DetectPauseRequest(AgentMiddleware):
    state_schema = PauseState

    async def abefore_model(self, state, runtime):
        if state.get("pause_requested"):
            return None
        if runtime.context["controller"].take_pause_request():
            return {"pause_requested": True}
        return None


class PauseGate(AgentMiddleware):
    state_schema = PauseState

    async def abefore_model(self, state, runtime):
        if not state.get("pause_requested"):
            return None
        answer = interrupt({
            "kind": "PauseRequest",
            "message": "Agent is paused. Send a message to continue.",
        })
        return {
            "pause_requested": False,
            "messages": [HumanMessage(content=_pause_text(answer))],
        }
```

A separate gate node is useful because returning a state update and raising
`interrupt()` in the same hook would not persist the `True` flag while parked;
with two ordered `before_model` hooks the paused snapshot actually has
`pause_requested=True`.

## What the three experiments show

### 1. Pause after a tool call, resume with a message

`experiment_1_pause_and_resume()`

```
events        : tool_start:A, pause_clicked, tool_end:A, resume_sent
paused next   : ('PauseGate.before_model',)
paused flag   : True
pending       : PauseRequest ("Agent is paused. Send a message to continue.")
paused msgs   : human("Run A, then B."), ai(tool_call A), tool("result:A")
final flag    : False
final msgs    : human, ai, tool(A), human("Skip B and summarize A."),
                ai("A finished; skipped B as requested.")
executions    : ['A']
```

Key properties:

- The pause is cooperative: the tool already running finishes first. The
  check happens at the next model boundary (after the current tool batch).
- Resuming does **not** replay tool A.
- The resumed message is appended as a `HumanMessage` after the `ToolMessage`;
  the next model call sees it and can change its remaining plan (here it skips
  tool B).
- Both a plain string and `{"message": "..."}` are accepted as the resume
  payload; pick one wire shape for the UI.

### 2. `wrap_tool_call` after `handler()` replays the tool

`experiment_2_wrap_tool_call_replays_tool()`

```
pending       : PauseRequest
tool executions: ['A', 'A']       # side effect happened twice
```

A middleware that does

```python
result = await handler(request)
if request.state.get("pause_requested"):
    interrupt(...)                # <-- do not do this here
```

suspends the ToolNode after the side effect. On resume LangGraph re-runs the
node containing `interrupt()`, which calls `handler(request)` again. Even if
the middleware returns `Command(update=...)` with the first result, the tool
has already executed twice.

### 3. `aupdate_state()` during a live run is lost

`experiment_3_update_state_is_lost()`

```
visible right after update : True
final next                 : ()
final flag                 : None
final pending interrupts   : []
final msgs                 : human, ai, tool, ai("done")
```

While the tool is blocked, `await graph.aupdate_state(config, {"pause_requested": True})`
writes a snapshot that briefly shows the flag. But the active graph continues
from its own checkpoint lineage; when the tool finishes, its next node commits
a checkpoint without the external update. The agent does not pause. This is
the same reason a front-end must not try to implement Pause by writing graph
state while a run is in flight.

## Mapping onto cat-agent (no product code changed here)

### Frontend + HTTP

1. Add a `POST /pause` route (or similar) that only flips the active run's
   `PauseController` for `thread_id`. **Do not** invoke or resume the graph from
   this endpoint: `catagent/app/streaming.py` holds `thread_run_lock(thread_id)`
   for the whole run, and a second graph run on the same checkpoint would
   either wait or fork the thread. The route should return 202 if a run is
   active, or 409/404 if the thread is idle.
2. Keep a registry of active controllers in the app layer, keyed by
   `thread_id`. `_stream_chat()` creates/registers the controller when it
   starts a run, places it in the runtime `context`, and unregisters it in a
   `finally`. (The existing per-thread lock and orchestrator locks are already
   process-local, so this fits the current single-process service; a
   multi-worker deployment would need a shared signal store instead.)
3. Propagate the controller through the existing context dicts:
   `WorkflowContext` → `OrchestratorContext` and `StepNodeContext`.
4. In the debug UI, enable Pause while an SSE run is active. Show "Pausing
   after current tool…" after the click, and open the message dialog when a
   payload with `message.kind == "PauseRequest"` arrives. Sending the dialog
   resumes through the existing interrupt path:

   ```json
   {
     "thread_id": "<thread>",
     "interrupt_id": "<outer interrupt id from the SSE payload>",
     "interrupt_resume": {"message": "Skip B and summarize A."}
   }
   ```

   `_resume_from_request()` in `service.py` already turns that into a
   `Command(resume={interrupt_id: response})`; the outer `interrupt_node` /
   `resume_collector_node` forwards `response` to the inner graph, where
   `PauseGate` receives `{"message": "..."}`.

### Orchestrator vs StepNode

- **Orchestrator** (`create_orchestrator_agent` uses `create_agent`): add
  `pause_requested` to `OrchestratorAgentState`, add the controller to
  `OrchestratorContext`, and register `DetectPauseRequest` + `PauseGate` in
  the existing middleware list next to `handle_tool_error` /
  `recover_invalid_tool_calls`. `PauseGate` appends the `HumanMessage` directly
  to the orchestrator's messages.
- **StepNode** (`create_stepnode_agent` is a hand-built `StateGraph`, not
  `create_agent`): middleware hooks do not apply here. Insert the equivalent
  check as a small node after `tool_node` and before `model_node` (or route
  through a pause/interrupt node before `model_node`), store the flag on
  `StepNodeState`, and on resume return the same
  `{"pause_requested": False, "messages": [HumanMessage(...)]}` update. Do not
  put `interrupt()` inside the existing tool wrapper; keep it in a node after
  the complete tool batch.

### Interrupt flow through the existing outer graph

A `PauseRequest` raised inside an inner orchestrator/StepNode is an ordinary
inner interrupt to cat-agent: `step_node()` / `orchestrator_node()` collect it
from `__interrupt__` and return `Send("interrupt_node", ...)`; the outer
`interrupt_node` re-emits it to the UI, and `resume_collector_node` resumes the
inner graph once with all answers. That means the pause dialog can reuse the
existing SSE interrupt payload and `/chat` resume path without a new resume
mechanism.

Two details to keep in mind:

- If several inner agents pause in the same superstep (for example two
  parallel StepNodes), the outer graph collects one `PauseRequest` per inner
  interrupt. Existing sibling semantics require answering all pending
  interrupts before the outer superstep advances; the UI should handle every
  pending `PauseRequest`, or the pause scope should be restricted to one agent.
- Pausing is not cancellation. A pause request is consumed at the next
  `before_model` boundary; it waits for the current tool batch to finish, and
  is simply ignored if the agent reaches its final answer before that boundary
  (or if a tool itself parks on an existing interrupt first).

## Files

| file | purpose |
| --- | --- |
| `demo.py` | working middleware mechanism + the two failed alternatives, plus narrative output |
| `test_demo.py` | assertions for all three experiments (`PAUSE AGENT DEMO: OK`) |
