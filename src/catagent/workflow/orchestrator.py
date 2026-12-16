from langchain.chat_models import BaseChatModel
from langchain.agents import create_agent, AgentState 
from langchain.agents.middleware import after_model, wrap_tool_call
from langgraph.errors import GraphBubbleUp
from langgraph.runtime import Runtime
from langgraph.types import Command, Checkpointer, interrupt
from langchain.messages import ToolMessage
from langchain.tools import tool, ToolRuntime

from .models import dict_reducer, Step, SkillMetadata, RawPlan
from catagent.invalid_tool_calls import invalid_tool_call_recovery
from catagent.stepnode.models import InterruptState

import httpx
from typing import List, Annotated, Dict, Literal, Callable, Any, TypedDict 
from catagent.tools.other.util_tools import execute_shell, edit_file, read_file, get_timestamp
from .skill_tool import init_load_skill_from_fs, get_skill_content, get_skill_summaries
from .planner_tool import init_planner_tool
from .job_tool import init_job_manager_tools
from .step_edit_tool import (get_steps_layout,
                            get_step_content,
                            set_step_status,
                            set_step_workdir,
                            set_step_preparation_done,
                            set_step_dependence,
                            set_step_content,
                            create_step)


@tool 
def pause_to_ask(runtime:ToolRuntime[Any], 
                 message:str, 
                 type: Literal["any", "confirmation", "choice-single", "choice-multiple"] = "any",
                 meta_data:Dict[str, Any] = None ):
    '''
    Emit an interrupt to pause the agent for obtaining authorization, confirmation, or supplementary information from the user. For example, pause to ask user for a python environment path or let them manually install a package, ask the user to set key calculation parameters, such as DFT functional, MD temperature, linear solver type, etc., if they didn't provide.
    Args:
        message: The message sent to user.
        type: Type of interrupt, can be
            - "confirmation": Ask the user to confirm something.
            - "choice-single": Ask the user to choice a single value from the given options. Options should be explained in `meta_data`, keys are the options, values are the meaning.
            - "choice-multiple": Ask the user to choice multiple values from the given options.
            - "any": For complex data, use "any". For example, ask the user to set a range or a list.
        meta_data: Extra metadata. Can be the choices requiring the user to select or data fields requiring the user to fill. Key is the choice or field name, value is the meaning.
    '''
 
    payload = {"type": type}
    if meta_data:
        payload.update(meta_data)
    interrupt_payload = InterruptState(kind="AgentInterrupt",
                                       message=message,
                                       tool_call_id=runtime.tool_call_id,
                                       tool_name="pause_to_ask",
                                       payload=payload)
    response = interrupt(interrupt_payload)
    return response 


@tool 
def set_finalization_flag(runtime:ToolRuntime[Any], finalization:bool):
    '''
    Set `finalization` flag of the agent. ONLY for replanning phase, before call this tool, please call `get_current_phase` to confirm the agent working phase. 
    Args:
        finalization: set `True` to finalize this run, the whole workflow will stop.
    '''
    return Command(update={
        "finalization": finalization,
        "messages": [ToolMessage(content=f"Set `finalization = {finalization}`.",
                                 tool_call_id = runtime.tool_call_id,
                                 name="set_finalization_flag")]
        }) 

@tool 
def get_current_phase(runtime:ToolRuntime[Any]):
    '''
    Get the current working phase.
    '''
    phase = runtime.state.get("phase", "user")
    if phase == "user":
        return "User request (fresh planning) phase."
    elif phase == "replanning":
        return "Replanning phase. Further decompose a step into sub-steps, or finalize the whole run and make a new plan."
    elif phase == "preparation":
        return "Step preparation phase. Make workdir for this step (if not exist) and copy required files to the workdir."
    elif phase == "correction":
        return "Correction phase. Fix the problem in the failed step."
    elif phase == "logging":
        return "We are not in a specific phase. Just waiting for user's request or logging the working state if `state.md` is not updated."
    else:
        raise ValueError(f"Unknow phase {phase}.")

 
@wrap_tool_call
async def handle_tool_error(request, handler):
    try:
        return await handler(request)
    except GraphBubbleUp:
        raise
    except Exception as e:
        return Command(update={
            "messages": [
                ToolMessage(status="error",
                            content=f"Tool error: {e}",
                            tool_call_id=request.tool_call["id"],
                            name=request.tool_call["name"])
            ]
        })


class OrchestratorAgentState(AgentState):
    role: Literal["Orchestrator"] = "Orchestrator"

    finalization: bool = False 
    loaded_skills: Annotated[Dict[str, SkillMetadata], dict_reducer]
    steps: Annotated[Dict[str, Step], dict_reducer]
    raw_plan_dict: Annotated[Dict[str, RawPlan], dict_reducer] 
    phase: Literal["user", "preparation", "correction", "replanning", "logging"] = "user"
    interrupt_resume: Dict[str, Any]

class OrchestratorContext(TypedDict):
    project_workdir: str  # 整个项目的工作路径
    # 键是目录绝对路径，值是目录说明，例如其中包含什么文件
    resource_dirs: Dict[str, str] 


@after_model(can_jump_to=["model"])
def recover_invalid_tool_calls(state: OrchestratorAgentState,
                               runtime: Runtime[OrchestratorContext]):
    """Retry the turn when the model emitted unparseable tool-call arguments.

    Without this, an ``AIMessage`` whose ``tool_calls`` is empty (because every
    call landed in ``invalid_tool_calls``) satisfies ``len(tool_calls) == 0`` in
    ``create_agent``'s model-to-tools edge, so the turn ends as if the model had
    answered.  The outer workflow then sees no state change and the dispatched
    request is never completed.  Answer the malformed calls and loop back to the
    model instead.
    """
    recovery = invalid_tool_call_recovery(
        state.get("messages") or [], source="orchestrator")
    if recovery is None:
        return None

    repairs, retry = recovery
    update: Dict[str, Any] = {"messages": repairs}
    if retry:
        update["jump_to"] = "model"
    return update


def create_orchestrator_agent(model:BaseChatModel, 
                              system_skill_path:List[str], 
                              job_manager_url:str,
                              http_client:httpx.AsyncClient,
                              checkpointer:Checkpointer = None):

    system_prompt = ""
    for path in system_skill_path:
        with open(path, mode="r") as f:
            system_prompt += ''.join(f.readlines())

    tools = [execute_shell, edit_file, read_file, pause_to_ask, get_current_phase,
             set_finalization_flag, get_timestamp,
             get_steps_layout, set_step_status, set_step_workdir,
             set_step_preparation_done, set_step_dependence,
             set_step_content, get_step_content, create_step] 

    tools.append(init_job_manager_tools(job_manager_url, http_client))
    tools.append(get_skill_summaries)
    tools.append(get_skill_content)
    tools.append(init_load_skill_from_fs(model=model))
    tools.extend(init_planner_tool(model=model))

    orchestrator_agent = create_agent(model=model,
                                      tools = tools,
                                      system_prompt=system_prompt,
                                      state_schema=OrchestratorAgentState,
                                      context_schema=OrchestratorContext,
                                      checkpointer=checkpointer,
                                      middleware=[handle_tool_error, recover_invalid_tool_calls]) 
    return orchestrator_agent
