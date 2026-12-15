from langchain.chat_models import BaseChatModel
from langchain.tools import tool, ToolRuntime
from langchain.messages import ToolMessage, HumanMessage, SystemMessage
from langgraph.types import Command 
from .models import SkillMetadata, Step, RawPlan, RawStep, Delete
from typing import List, Dict, Literal, Set, Any

def init_planner_tool(model:BaseChatModel):
    @tool 
    def planner(runtime:ToolRuntime[Any],
                related_skill_names:Set[str], 
                task_content:str,
                plan_steps_guidance: List[str],
                task_context:str = ""):
        '''
        Make a raw plan for solving a question/job. A guidance is required to guide the planner. For simple tasks, divide them into 1 to 5 steps, while complex tasks are divided into 5-8 steps, no more than 10 steps. If a certain step is too complex, or multi steps should be merged to limit the total number of steps, add "the step need further planning" in the corresponding entry of `plan_steps_guidance` to guide the planner set this step to be `need_further_planning = True`.
        Args:
            related_skill_names: Names of skills related to this question.
            task_content: Question/job content.
            plan_steps_guidance: Quidances for the plan, planner should generate the same number of steps. Add a prompt "the step need further planning" to set a RawStep `need_further_planning = True`. 
            task_context: The context of the question. Such as the file path and calculation setting specified by the user, the error message and possible correction of a step.
        '''

        system_prompt = "You are an agent responsible for planning the execution flow of scientific computing works. Please follow the guidance to make the plan. At last, make sure to generate a structued output `RawPlan` object, instead of plain text. **NOTE: The number of steps you generated should be exactly equal to the guidance steps.**"

        loaded_skills:Dict[str, SkillMetadata] = runtime.state["loaded_skills"]
        skill_doc = ""
        for skill_name in related_skill_names:
            skill_doc += f"Skill: {skill_name}\n"
            file_path = loaded_skills[skill_name]["path"]
            with open(file_path, 'r') as f:
                lines = f.readlines() 
                skill_doc += ''.join(lines)

            script_content = ""
            for script in loaded_skills[skill_name]["scripts"]:
                script_content += f"|{script['path']}|{script['purpose']}|\n"
            if len(script_content) > 0:
                script_content = '\nAvailable scripts:\n\n|Name|Purpose|\n|---|---|\n'+script_content

            reference_content = ""
            for reference in loaded_skills[skill_name]["references"]:
                #不要把提交任务相关的内容交给planner，它不需要知道
                if "job_submission" in reference['path']:
                    continue
                reference_content += f"|{reference['path']}|{reference['purpose']}|\n"
            if len(reference_content) > 0:
                reference_content = '\nAvailable reference files:\n\n|Name|Purpose|\n|---|---|\n'+reference_content

            skill_doc += script_content + reference_content


        guidance = f"**The plan step guidances you should follow (the number of plan steps your generated should be equal to {len(plan_steps_guidance)})**:\n"
        for i, item in enumerate(plan_steps_guidance):
            guidance += f"- Step{i}: {item}\n"


        prompt = f"Please make plan for the question/job below:\n {task_content}"
        if len(task_context) > 0:
            prompt += f"Additional informations:\n {task_context}"

        prompt += f"{skill_doc}\n\n{guidance}"

        for _ in range(3):
            try:
                response = model.with_structured_output(RawPlan).invoke([
                    SystemMessage(content=system_prompt), 
                    HumanMessage(content=prompt)])
                response = RawPlan.model_validate(response)
                break
            except Exception as e:
                pass 
        else:
            return Command(update={
                            "messages":[ ToolMessage(status="error",
                                                    content="Error: planner did not return a valid RawPlan object, please try again.", 
                                                    tool_call_id=runtime.tool_call_id,
                                                    name="planner")]
                        })


        warnning_message = ""
        if len(plan_steps_guidance) != len(response.steps):
            warnning_message = f"WARNNING: The number of guidance steps are {len(plan_steps_guidance)}, but {len(response.steps)} RawSteps are generated.\n"
        # Key 的格式为rawplan-id
        raw_plan_id_list = []
        for key in runtime.state["raw_plan_dict"].keys():
            _, b = key.rsplit('-', 1)
            raw_plan_id_list.append(int(b))
        rawplan_id = f"rawplan-{max(raw_plan_id_list)+1 if raw_plan_id_list else 0}"

        returned_message = f"{warnning_message}Raw plan overview(call `get_raw_plan_content` to get details):\nExecution flow (tuple with same elements, such as (idx, idx), represents an isolated node idx): {response.topology}\nSteps:\n"
        for i, raw_step in enumerate(response.steps):
            returned_message += f"Step {i}({raw_step.name}): {raw_step.content}\n"
        returned_message += (f"The raw plan has been written to the agent state under the id "
                             f"`{rawplan_id}`. Call `register_raw_plan` with "
                             f"`raw_plan_id=\"{rawplan_id}\"` to register it.")

        return Command(update={
            "raw_plan_dict": {rawplan_id: response },
            "messages":[ ToolMessage(content=returned_message, 
                                     tool_call_id=runtime.tool_call_id,
                                     name="planner")]
        })


    @tool 
    def get_raw_plan_content(runtime:ToolRuntime[Any], detailed:bool = False):
        '''
        Return all the unregistered `RawPlan` objects.
        Args:
            detailed: If the detailed content is returned. If `False`, fields `"related_skills", "solution",  "required_artifacts", "output_artifacts"` in `RawStep` will be omitted.
        Return the content of unregistered raw plan.
        Returns:
            A dict of `RawPlan` objects. Key is the id of `RawPlan`, value is the `RawPlan` object, each has the following keys:
            - steps(list): A list of `RawStep` object. Each one has the following fields:
                - need_further_planning(bool): If the step need further planning.
                - name(str): Step name.
                - content(str): Step content.
                - related_skills(set): Names of skills related to this step.
                - solution(str): The solution of the step.
                - required_artifacts(dict): Files required for this step.
                - output_artifacts(dict): Files expected to be generated in this step.
            - topology(list): A list of int tuples representing the execution topology of the workflow. Each int is the index of the step. For example, `[(0,1),(1,2)]` represents the sequential execution of '0→1→2'. `[(0,1),(0,2)]` represents parallel branches '0→1' and '0→2'. Optional.
        '''
        omit_keys = ["related_skills", "solution",  "required_artifacts", "output_artifacts"]
        raw_plan_dict:Dict[str, RawPlan] = runtime.state.get("raw_plan_dict") or dict()
        result = dict()
        for key in raw_plan_dict.keys():
            raw_plan = raw_plan_dict[key].model_dump(mode='python')

            info = {key:raw_plan[key] for key in raw_plan.keys() if key != "steps"}
            if detailed:
                info["steps"] = raw_plan["steps"]
            else:
                simple_steps = []
                for step in raw_plan["steps"]:
                    simple_steps.append({key:step[key] for key in step.keys() if not key in omit_keys})
                info["steps"] = simple_steps
            
            result[key] = info 
        return result 

    @tool 
    def delete_raw_plan(runtime:ToolRuntime[Any], raw_plan_id: str):
        '''
        Delete a raw plan.
        Args:
            raw_plan_id: Id of the raw plan you want to delete.
        '''
        raw_plan_dict:Dict[str, RawPlan] = runtime.state.get("raw_plan_dict", dict())
        if raw_plan_id in raw_plan_dict:
            return Command(update={
                "messages": [ToolMessage(content=f"{raw_plan_id} is deleted.", 
                                         tool_call_id=runtime.tool_call_id, 
                                         name="delete_raw_plan")],
                "raw_plan_dict": {raw_plan_id: None }
            })
        else:
            return Command(update={
                "messages": [ToolMessage(status="error",
                                         content=f"Error: {raw_plan_id} does not exist.", 
                                         tool_call_id=runtime.tool_call_id, 
                                         name="delete_raw_plan")]
            })



    @tool 
    def register_raw_plan(runtime:ToolRuntime[Any],
                          raw_plan_id: str,
                          action:Literal["append", "replace"] = "append",
                          depend_on_existing_stepids:List[List[str]] = None,
                          raw_step_indices_group:List[List[int]|int] = None,
                          step_ids_group:List[List[str]|str] = None): 
        '''
        Register a raw plan. After registration, this raw plan will be automatically deleted.
        
        For `"append"` mode, use `depend_on_existing_stepids` to set the external dependence of each raw step. For example, if raw step 0 depends `"plan-1:step-1:xxx", "plan-2:step-2:yyy"`, then the first list of `depend_on_existing_stepids` should be `["plan-1:step-1:xxx", "plan-2:step-2:yyy"]`. If a step depend the whole plan-x, just set `["plan-x"]`
         
        For `"replace"`, use `raw_step_indices_group` and `step_ids_group` to set the correspondence between raw steps and the steps to be replaced. The correspondence can ONLY be one-to-one (most recommended), many-to-one or one-to-many. Groups must be disjointed. For example, `raw_step_indices_group=[0,1]; step_ids_group=['a', 'b']` gives 0→'a', 1→'b'. `raw_step_indices_group=[[0,1],2]; step_ids_group=['a', ['b', 'c']]` gives [0,1]→'a', 2→['b', 'c']. 
        Args:
            raw_plan_id: Id of raw plan, the format is "rawplan-{id}", "{id}" is a int.
            action: registration action.
                - "append": Append raw steps to the agent state. 
                - "replace": Replace the steps in the agent state.
            depend_on_existing_stepids: Valid in `"append"` mode. Set the dependence between raw steps and existing steps. Each list corresponds to a raw step, each str is the `step_id` of an existing step which is not contained in the current raw plan.
            raw_step_indices_group: Valid in `"replace"` mode. The group of raw step indices.
            step_ids_group: Valid in `"replace"` mode. The group of step ids. 
        '''

        def _helper(step_id:str, 
                    raw_step:RawStep, 
                    depend_on:Set[str], 
                    required_by:Set[str]):
            
            step = Step(step_id=step_id,
                        status='pending',
                        workdir='',

                        need_further_planning=raw_step.need_further_planning,
                        content=raw_step.content or "",
                        # RawStep uses None for optional fields, while Step
                        # expects concrete containers/strings.
                        related_skills=raw_step.related_skills or set(),
                        solution=raw_step.solution or "",
                        required_artifacts=raw_step.required_artifacts or {},
                        output_artifacts=raw_step.output_artifacts or {},
  
                        depend_on=depend_on,
                        required_by=required_by)
            return step 

        def _new_step_id(raw_step_index: int, plan_id: int, raw_plan: RawPlan) -> str:
            return f"plan-{plan_id}:step-{raw_step_index}:{raw_plan.steps[raw_step_index].name}"

        def _deps_of(step_id: str,
                     new_depend_on: Dict[str, Set[str]],
                     step_dict: Dict[str, Step]) -> Set[str]:
            if step_id in new_depend_on:
                return new_depend_on[step_id]
            step = step_dict.get(step_id)
            return step.depend_on if step is not None else set()

        def _ancestors(step_id: str,
                       new_depend_on: Dict[str, Set[str]],
                       step_dict: Dict[str, Step],
                       deleted_ids: Set[str]) -> Set[str]:
            resolved = set()
            stack = list(_deps_of(step_id, new_depend_on, step_dict))
            while stack:
                dep_id = stack.pop()
                if dep_id in resolved or dep_id in deleted_ids:
                    continue
                resolved.add(dep_id)
                stack.extend(_deps_of(dep_id, new_depend_on, step_dict))
            return resolved

        def _drop_redundant(deps: Set[str],
                            candidates: Set[str],
                            new_depend_on: Dict[str, Set[str]],
                            step_dict: Dict[str, Step],
                            deleted_ids: Set[str]) -> Set[str]:
            """Drop `candidates` that another remaining dep already reaches."""
            result = set(deps)
            for candidate in candidates:
                if candidate not in result:
                    continue
                other_deps = result - {candidate}
                if any(candidate in _ancestors(other, new_depend_on, step_dict, deleted_ids)
                       for other in other_deps):
                    result.discard(candidate)
            return result

        raw_plan_dict:Dict[str, RawPlan] = runtime.state.get("raw_plan_dict", dict())
        raw_plan_keys = list(raw_plan_dict.keys())

        if not raw_plan_id in raw_plan_dict:
            # Return a ToolMessage instead of raising: the orchestrator can then
            # recover by retrying with the correct id.  Raising here aborts the
            # whole graph because tool errors are not handled by default.
            available = ", ".join(sorted(raw_plan_dict.keys())) or "(none)"
            return Command(update={
                "messages": [ToolMessage(
                    status="error",
                    content=(f"Error: raw plan `{raw_plan_id}` does not exist. "
                             f"Available raw plan ids: {available}. "
                             f"Call `get_raw_plan_content` to inspect them."),
                    tool_call_id=runtime.tool_call_id,
                    name="register_raw_plan")]
            })

        raw_plan = raw_plan_dict[raw_plan_id]
        n_steps = len(raw_plan.steps)

        steps_keys = list((runtime.state.get("steps") or {}).keys())
        plan_id_set = set()
        for key in steps_keys:
            a, _, _ = key.split(':') # plan-数字:step-数字:名字
            _, num = a.split('-') # plan-数字
            plan_id_set.add(int(num))
        plan_id = max(plan_id_set) + 1 if len(plan_id_set) > 0 else 0

        if depend_on_existing_stepids:
            bad_step_id = []
            for item in depend_on_existing_stepids:
                for sid in item:
                    if not ':' in sid:
                        if not sid in plan_id_set:
                            bad_step_id.append(sid)
                    elif not sid in steps_keys:
                        bad_step_id.append(sid)
            if len(bad_step_id) > 0:
                return Command(update={
                                "messages": [ToolMessage(
                                    status="error",
                                    content=f"step ids or plan ids {bad_step_id} does not exist.",
                                    tool_call_id=runtime.tool_call_id,
                                    name="register_raw_plan")]
                            })


        depend_on = {i:[] for i in range(n_steps)}
        required_by = {i:[] for i in range(n_steps)}
        topology = raw_plan.topology
        if topology:
            for i,j in topology: # i → j
                if i != j:
                    required_by[i].append(j)
                    depend_on[j].append(i)

        if action == "append":
            update = dict()

            raw_plan_keys.remove(raw_plan_id)

            message = f"Raw plan {raw_plan_id} is registered and removed. {len(raw_plan_keys)} raw plan(s) lefted in agent state: {raw_plan_keys}. Call `get_step_content` to get the content of a registered step.\n"

            message += "Workflow topology of added steps:\n\n|step_id|name|depend_on|required_by|\n|---|---|---|---|\n"
            for i in range(n_steps):
                step_id = f"plan-{plan_id}:step-{i}:{raw_plan.steps[i].name}"

                _depend_on = [f"plan-{plan_id}:step-{k}:{raw_plan.steps[k].name}" for k in depend_on[i]] 

                if depend_on_existing_stepids and depend_on_existing_stepids[i]:
                    _depend_on = _depend_on + depend_on_existing_stepids[i]

                _required_by = [f"plan-{plan_id}:step-{k}:{raw_plan.steps[k].name}" for k in required_by[i]]

                message += f"|{step_id}|{raw_plan.steps[i].name}|{',\n'.join(_depend_on)}|{',\n'.join(_required_by)}|\n"
                update[step_id] = _helper(step_id, 
                                          raw_plan.steps[i], 
                                          set(_depend_on), 
                                          set(_required_by))
            message += "If this is a fresh run, call `pause_to_ask` to let the user confirm this plan."
            return Command(update={
                "messages": [ToolMessage(content=message, 
                                         tool_call_id=runtime.tool_call_id,
                                         name="register_raw_plan")],
                "steps": update,
                "raw_plan_dict": { raw_plan_id: None }
            })

        else:
            # Replace mode rebuilds the dependence around the replaced region.
            #
            # The old implementation attached the whole `depend_on` of a
            # replaced step (or the union over several replaced steps) to
            # *every* new step.  That is wrong for one-to-many / many-to-one
            # replacements: an interior new step already reaches the old
            # external dependencies through its new predecessor, so the old
            # edges become redundant and can make the new topology look like a
            # full join.  Instead, inherit the old edges first, then drop the
            # ones that are transitively implied by the new topology.
            
            if (not raw_step_indices_group) or (not step_ids_group):
                raise ValueError("You should set `raw_step_indices_group` and `step_ids_group` in \"replace\" mode. ")
            if len(raw_step_indices_group) != len(step_ids_group):
                raise ValueError("`raw_step_indices_group` and `step_ids_group` must have the same length.")

            raw_plan_keys.remove(raw_plan_id)

            message = f"Raw plan {raw_plan_id} is registered and removed. {len(raw_plan_keys)} raw plan(s) lefted in agent state:{raw_plan_keys}. Call `get_step_content` to get the content of a registered step. \nStep object replacement ( old → new ):\n"

            step_dict:Dict[str, Step] = runtime.state.get("steps") or dict()

            # Normalize the groups and collect the deleted ids up front.  We
            # need them while building the new dependence, no longer at the very
            # end of the function.
            groups = []
            step_ids_will_be_deleted:Set[str] = set()
            for rg, sg in zip(raw_step_indices_group, step_ids_group):
                rg = [rg] if isinstance(rg, int) else list(rg)
                sg = [sg] if isinstance(sg, str) else list(sg)

                if len(rg) == 0 or len(sg) == 0:
                    raise RuntimeError(f"Empty replacement group: {rg}→{sg}.")
                if len(rg) > 1 and len(sg) > 1:
                    raise RuntimeError(f"The correspondence between raw steps indices and step ids must be one-to-one, one-to-many or many-to-one, got {rg}→{sg}.")

                missing = [item for item in sg if item not in step_dict]
                if missing:
                    return Command(update={
                        "messages": [ToolMessage(
                            status="error",
                            content=(f"Error: step id(s) {missing} do not exist. "
                                     f"Call `get_steps_layout` to get the current step ids."),
                            tool_call_id=runtime.tool_call_id,
                            name="register_raw_plan")]
                    })

                new_id_list = [_new_step_id(k, plan_id, raw_plan) for k in rg]
                groups.append((rg, sg, new_id_list))
                step_ids_will_be_deleted.update(sg)

            # Initial `depend_on` of every new step: the new-plan topology plus
            # the external dependence of the steps it replaces.  Deleted steps
            # (including the other steps in the same replacement group) are not
            # external dependence and are removed here.
            new_depend_on:Dict[str, Set[str]] = {}
            new_inherited_depend_on:Dict[str, Set[str]] = {}
            old_id_to_new_ids:Dict[str, Set[str]] = dict()
            for rg, sg, new_id_list in groups:
                inherited = set()
                for step_id in sg:
                    inherited.update(step_dict[step_id].depend_on)
                inherited.difference_update(step_ids_will_be_deleted)

                for step_id in sg:
                    old_id_to_new_ids[step_id] = set(new_id_list)

                for raw_step_index, new_id in zip(rg, new_id_list):
                    internal = {_new_step_id(k, plan_id, raw_plan)
                                for k in depend_on[raw_step_index]}
                    new_inherited_depend_on[new_id] = set(inherited)
                    new_depend_on[new_id] = internal | inherited

                old_display = sg[0] if len(sg) == 1 else sg
                new_display = new_id_list[0] if len(new_id_list) == 1 else new_id_list
                message += f"{old_display} → {new_display}\n"

            # An inherited external edge is redundant when one of the other
            # dependencies of the new step already reaches it.  This is what
            # removes e.g. `A0` from an interior step that already depends on
            # `b0`, while keeping it for the entry step `b0` itself.
            for new_id in new_depend_on:
                new_depend_on[new_id] = _drop_redundant(
                    new_depend_on[new_id], new_inherited_depend_on[new_id],
                    new_depend_on, step_dict, step_ids_will_be_deleted)

            # Rewire the surviving dependents of the replaced steps.  A
            # dependent used to wait for the old step(s); now it must wait only
            # for the boundary (sink) steps of the new group(s), not for every
            # new step.  `_drop_redundant` removes the interior new steps whose
            # successors are already in the dependency set.
            new_external_depend_on:Dict[str, Set[str]] = dict()
            for step_id, step in step_dict.items():
                if step_id in step_ids_will_be_deleted:
                    continue
                if not (step.depend_on & step_ids_will_be_deleted):
                    continue

                deps = set(step.depend_on)
                added = set()
                for old_id in list(deps):
                    if old_id not in step_ids_will_be_deleted:
                        continue
                    deps.discard(old_id)
                    replacements = old_id_to_new_ids.get(old_id, set())
                    deps.update(replacements)
                    added.update(replacements)
                if added:
                    # Also drop an old dependency that the new steps already
                    # reach (e.g. the dependent waited for both `A1` and its
                    # predecessor `P`, and the replacement of `A1` still
                    # depends on `P`).
                    deps = _drop_redundant(deps, deps, new_depend_on,
                                           step_dict, step_ids_will_be_deleted)
                new_external_depend_on[step_id] = deps

            # Materialize the final step objects.  Start from the surviving
            # steps, then overwrite the new steps and the rewired dependents.
            final_steps:Dict[str, Step] = {
                step_id: step.model_copy(deep=True)
                for step_id, step in step_dict.items()
                if step_id not in step_ids_will_be_deleted
            }
            for rg, sg, new_id_list in groups:
                for raw_step_index, new_id in zip(rg, new_id_list):
                    final_steps[new_id] = _helper(
                        new_id, raw_plan.steps[raw_step_index],
                        new_depend_on[new_id], set())
            for step_id, deps in new_external_depend_on.items():
                final_steps[step_id].depend_on = deps

            # Rebuild `required_by` as the exact inverse of `depend_on`.
            # References to steps that are not in the state (external ids) are
            # preserved; stale references to replaced steps are dropped.
            for step in final_steps.values():
                step.required_by = {
                    req_id for req_id in step.required_by if req_id not in step_dict
                }
            for step_id, step in final_steps.items():
                for dep_id in step.depend_on:
                    if dep_id in final_steps:
                        final_steps[dep_id].required_by.add(step_id)

            update = dict()
            for step_id, step in final_steps.items():
                old_step = step_dict.get(step_id)
                if (old_step is None
                        or old_step.depend_on != step.depend_on
                        or old_step.required_by != step.required_by):
                    update[step_id] = step

            new_add_message = "Below are the newly added steps:\n\n|step_id|name|depend_on|required_by|\n|---|---|---|---|\n"
            modified_message = "Below are the steps whose dependence changed:\n\n|step_id|name|depend_on|required_by|\n|---|---|---|---|\n"
            plan_key = f"plan-{plan_id}"
            for key in update.keys():
                row_msg = f"|{key}|{update[key].step_id}|{', '.join(update[key].depend_on)}|{', '.join(update[key].required_by)}|\n"
                if key.startswith(f"{plan_key}:"):
                    new_add_message += row_msg
                else:
                    modified_message += row_msg
            message += f"\n {new_add_message}\n{modified_message}\n"
            message += f"Below are steps that have been deleted:\n {step_ids_will_be_deleted}"

            for key in step_ids_will_be_deleted:
                update[key] = None 

            message += "If this is a fresh run, call `pause_to_ask` to let the user confirm this plan."
            return Command(
                update={
                    "messages": [ToolMessage(content=message, 
                                             tool_call_id=runtime.tool_call_id,
                                             name="register_raw_plan")],
                    "steps": update,
                    "raw_plan_dict": { raw_plan_id:None }
                }
            )

    return [planner, get_raw_plan_content, register_raw_plan, delete_raw_plan]