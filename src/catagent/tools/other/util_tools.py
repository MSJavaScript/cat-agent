"""File read/edit tools designed to survive line-number drift.

Same tool surface as before (`read_file` + `edit_file`), but `edit_file` now
supports content-anchored replacement in `mode="replace"`:

    edit_file(file_path=..., mode="replace",
              old_string="def parse_config(...):", new_string="def load_config(...):")

The node accepts `old_string`/`new_string` (exact block, immune to line drift)
or `start_line`/`end_line` + `lines` (classic line-range replacement).

Other improvements over the original implementation:
- `read_file` returns a `file_hash`; pass it as `expected_hash` to edits.
- Line modes are strictly validated (no silent clamping, no implicit EOF).
- Every successful edit returns the new hash + a numbered preview + diff, so
  the agent does not need to re-read the file to verify the result.
- CRLF/LF, BOM and final-newline state are preserved; writes are atomic.
"""

from langchain.tools import tool
from langchain.messages import ToolMessage
from langgraph.types import Command
from langchain.tools import  ToolRuntime, tool

import asyncio, aiofiles, os, shlex 
import difflib
import hashlib
import json
import os
import tempfile
from collections import OrderedDict
from datetime import datetime
from typing import List, Literal, Optional, Union, Any


from .parse_path import parse_path
from catagent.workflow.models import skill_artifacts_from_skills
from pathlib import Path

_HASH_LEN = 16
_PREVIEW_CONTEXT = 2
_MAX_PREVIEW_LINES = 60
_MAX_DIFF_LINES = 80

_SAFE_DEVICE_PATHS = {
    "/dev/null",
    "/dev/stdin",
    "/dev/stdout",
    "/dev/stderr",
}


def _context_value(runtime: Any, key: str) -> Any:
    """Read a key from a dict-like or model-like runtime context."""
    context = getattr(runtime, "context", None)
    if context is None:
        return None
    if isinstance(context, dict):
        return context.get(key)
    return getattr(context, key, None)


def _resolved(path: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(path))).resolve()


def _allowed_dirs(runtime: Any) -> list[Path]:
    """Directories an agent tool may access for this run.

    ``project_workdir`` is always allowed.  Skill artifacts live outside the
    project, so their directories are added for the run; both the orchestrator
    and StepNode use the same allow-list (skill references are needed while
    preparing a step, and scripts while running it).
    """
    project = _context_value(runtime, "project_workdir")
    if not project:
        # Fail closed instead of silently disabling the policy.
        raise KeyError("project_workdir")
    allowed = [_resolved(project)]
    allowed.append(_resolved('/tmp'))

    resource_dirs = _context_value(runtime, "resource_dirs") or {}
    for directory in resource_dirs:
        if directory:
            allowed.append(_resolved(directory))

    state = getattr(runtime, "state", None) or {}
    artifacts = set(state.get("skill_artifacts_pathes") or set())
    # The orchestrator state has `loaded_skills` but not the flattened
    # `skill_artifacts_pathes` field, which is derived for StepNodes.  Derive it
    # here as well so both agents see the same skill files.
    artifacts.update(skill_artifacts_from_skills(state.get("loaded_skills") or {}))
    for artifact in artifacts:
        if artifact:
            # Artifacts are files; allow their directory so helper modules and
            # sibling scripts can be imported/executed.
            directory = _resolved(os.path.dirname(artifact))
            if directory not in allowed:
                allowed.append(directory)
    return allowed


def _is_executable_on_path(path: Path) -> bool:
    """True when ``path`` is an executable that PATH resolves to.

    Shell commands routinely call ``/usr/bin/python3`` or a conda interpreter
    by absolute path.  Those are legitimate even though they are outside the
    project; allow them without opening up the directory they live in.
    """
    try:
        resolved = path.resolve()
    except OSError:
        return False
    if not resolved.is_file() or not os.access(resolved, os.X_OK):
        return False
    for entry in (os.environ.get("PATH") or "").split(os.pathsep):
        if not entry:
            continue
        try:
            if (Path(entry).resolve() / resolved.name) == resolved:
                return True
        except OSError:
            continue
    return False


def _path_policy_error(runtime: Any, cwd: str, command: str) -> Optional[str]:
    """Return an error message if ``command`` touches a path outside the roots.

    The parser is regex based (``parse_path``), so this is a guard against
    accidental wandering, not a sandbox: an obfuscated command can still read
    outside paths.  See DEVELOPMENT.md for the remaining limitations.
    """
    allowed = _allowed_dirs(runtime)
    project = allowed[0]

    checked = [cwd, *parse_path(command, cwd)]
    for raw in checked:
        if not raw or raw in _SAFE_DEVICE_PATHS:
            continue
        # ``parse_path`` sees the ``//host`` in a URL as an absolute path.
        # Network access is rejected separately by ``execute_shell``, so do not
        # turn a harmless local ``--api-url http://...`` option into a denial.
        if "://" in raw:
            continue

        if raw == '/' or range == '//':
            continue

        expanded = os.path.expandvars(os.path.expanduser(raw))
        if not os.path.isabs(expanded):
            expanded = os.path.join(cwd, expanded)
        path = Path(expanded)
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path.absolute()

        if (not path.is_dir()) and (not path.is_file()):
            continue 

        if any(resolved == root or resolved.is_relative_to(root) for root in allowed):
            continue
        if _is_executable_on_path(path):
            continue

        return f"Access denied. Cannot access {raw}. `execute_shell` is only allowed to access the content under project workdir {project} and the files of loaded skills.\nYou get this error because `execute_shell` detected that you are accessing outside of the workdir. Please focus on the computation task. If this is a misjudgment, rewrite the command with a different format or write them into a script file then execute."
    
    return None


def _file_policy_error(
    runtime: Any,
    file_path: str,
    action: str,
    allow_skill_dirs: bool = False,
) -> Optional[str]:
    """Return an error message when ``file_path`` is outside the allowed roots.

    ``project_workdir`` is the boundary for file tools.  Reading skill files is
    allowed because the orchestrator and StepNode are given those references;
    writing them is not, because installed skills are shared by every thread.
    """
    allowed = _allowed_dirs(runtime)
    project = allowed[0]
    if not allow_skill_dirs:
        allowed = [project]

    resolved = _resolved(file_path)
    if any(resolved == root or resolved.is_relative_to(root) for root in allowed):
        return None
    return f"Access denied. You are only allowed to {action} files under project dir {project}."




@tool
async def execute_shell(runtime:ToolRuntime[Any], 
                        command: str,  
                        cwd:str, 
                        timeout:float = None) -> dict:
    """
    Execute a shell command. Tips: Use `cat`, `head`, `grep`, `sed`, `awk` or `echo` etc. to quickly read or edit files. 
    Args:
        command: The command you want to execute.
        cwd: Current working directory. Defaults to the step workdir (the project workdir for the orchestrator).
        timeout: Time limit for command execution (in seconds).
    """
    if not cwd or not os.path.isdir(cwd):
        return Command(update={
            "messages": [ToolMessage(
                            status="error",
                            content=f"Error: {cwd} is not a valid workdir.",
                            tool_call_id=runtime.tool_call_id,
                            name="execute_shell"
                        )]
        })
    # Resolve a relative `cwd` against the step workdir.  Resolving it against
    # the server cwd would silently run in the repository checkout.
    cwd = os.path.expandvars(os.path.expanduser(cwd))
    if not os.path.isabs(cwd):
        base = (_context_value(runtime, "step_workdir")
                or _context_value(runtime, "project_workdir"))
        cwd = os.path.join(base, cwd)
    cwd = os.path.abspath(cwd)
    forbidden = {'curl', 'wget', 'requests', 'httpx', 'aiohttp', 'urllib3'}
    for item in shlex.split(command):
        for forbid_item in forbidden:
            if forbid_item in item:
                return Command(update={
                    "messages": [ToolMessage(
                                    status="error",
                                    content=f"Error: Find {forbid_item} in command, you are not allowed to send requests by execute_shell. Please focus on the computation task. ",
                                    tool_call_id=runtime.tool_call_id,
                                    name="execute_shell"
                                )]
                })

    if not os.path.isdir(cwd):
        return Command(update={
            "messages": [ToolMessage(
                            status="error",
                            content=f"Error: {cwd} is not a directory.",
                            tool_call_id=runtime.tool_call_id,
                            name="execute_shell"
                        )]
        })

    # Both agents are bound by the project workdir.  The orchestrator needs to
    # inspect and prepare files, but it can do that inside the project; the
    # only outside files it may touch are the loaded skill artifacts.
    policy_error = _path_policy_error(runtime, cwd, command)
    if policy_error:
        return Command(update={
                        "messages": [ToolMessage(
                            status="error",
                            content=policy_error,
                            tool_call_id=runtime.tool_call_id,
                            name="execute_shell"
                        )]
            })

    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError as e:
            proc.kill()
            await proc.wait()
            return Command(update={
                "messages": [ToolMessage(
                    status="error",
                    content=f"Error, timeout: {e}",
                    tool_call_id=runtime.tool_call_id,
                    name="execute_shell"
                )]
            })

        content = {
            "return_code": proc.returncode,
            "stdout": stdout.decode() if stdout else "",
            "stderr": stderr.decode() if stderr else "",
        }

        # 对于包引用错误，提示向用户寻求帮助，否则agent会像coding agent一样开始debug
        inject_message = ""
        if "ImportError" in content["stderr"] or "ModuleNotFoundError" in content["stderr"]:
            inject_message = "You may call `pause_to_ask` to ask user for help." 

        return Command(update={
            "messages":[
                ToolMessage(
                    content=f"{content}\n{inject_message}",
                    tool_call_id=runtime.tool_call_id,
                    name="execute_shell"
                )
            ]
        })
        
    except Exception as e:
        return Command(update={
            "messages": [ToolMessage(
                status="error",
                content=f"Error: {e}",
                tool_call_id=runtime.tool_call_id,
                name="execute_shell"
            )]
        })





class ToolError(ValueError):
    """Error whose message is written for the LLM to act on."""


class StaleFileError(ToolError):
    """The file changed after the agent last read it."""


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:_HASH_LEN]


def _read_text(path: str) -> tuple[str, bool]:
    with open(path, "rb") as f:
        raw = f.read()
    bom = raw.startswith(b"\xef\xbb\xbf")
    if bom:
        raw = raw[3:]
    try:
        return raw.decode("utf-8"), bom
    except UnicodeDecodeError as exc:
        raise ToolError(
            f"{path} is not valid UTF-8 ({exc}). Convert it to UTF-8 before editing."
        ) from exc


def _detect_newline(text: str) -> str:
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf
    return "\r\n" if crlf > lf else "\n"


def _split(text: str) -> tuple[List[str], bool]:
    """Split file text into lines, dropping the final newline.

    Returns (lines, ends_with_newline). `"a\\n"` -> (["a"], True);
    `"a"` -> (["a"], False); `""` -> ([], False); `"\\n"` -> ([""], True).
    """
    if text == "":
        return [], False
    trailing = text.endswith("\n")
    body = text[:-1] if trailing else text
    parts = body.split("\n")
    return [p[:-1] if p.endswith("\r") else p for p in parts], trailing


def _join(lines: List[str], newline: str, trailing: bool) -> str:
    if not lines:
        return ""
    text = newline.join(lines)
    return text + newline if trailing else text


def _adapt_newlines(value: str, newline: str) -> str:
    value = value.replace("\r\n", "\n")
    return value.replace("\n", "\r\n") if newline == "\r\n" else value


def _atomic_write(path: str, text: str, bom: bool) -> None:
    # Follow symlinks so we edit the target, not the link.
    target = os.path.realpath(path)
    directory = os.path.dirname(target) or "."
    os.makedirs(directory, exist_ok=True)
    data = (b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8")
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".edit_", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if os.path.exists(target):
            try:
                os.chmod(tmp, os.stat(target).st_mode)
            except OSError:
                pass
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class _VersionCache:
    """Remembers the last hash an agent saw, so line edits are safe by default.

    Process-local and best-effort: it only strengthens the check; callers can
    always pass an explicit `expected_hash`.
    """

    def __init__(self, limit: int = 256) -> None:
        self._limit = limit
        self._data: "OrderedDict[str, str]" = OrderedDict()

    def get(self, path: str) -> Optional[str]:
        key = os.path.realpath(path)
        value = self._data.get(key)
        if value is not None:
            self._data.move_to_end(key)
        return value

    def put(self, path: str, digest: str) -> None:
        key = os.path.realpath(path)
        self._data[key] = digest
        self._data.move_to_end(key)
        while len(self._data) > self._limit:
            self._data.popitem(last=False)


_versions = _VersionCache()


def _check_version(path: str, text: str, expected: Optional[str],
                   require_known: bool = False) -> None:
    current = _sha(text)
    if expected is not None:
        if expected != current:
            raise StaleFileError(
                f"{path} changed since you read it (expected hash {expected}, "
                f"current hash {current}, {len(_split(text)[0])} lines). "
                "Re-read the file before editing; do not reuse old line numbers."
            )
        return
    known = _versions.get(path)
    if known is None:
        if require_known:
            raise StaleFileError(
                f"No verified version of {path} is known (current hash {current}). "
                "Call read_file first, or pass its file_hash as expected_hash."
            )
        return
    if known != current:
        raise StaleFileError(
            f"{path} changed since you last read or edited it (last known hash "
            f"{known}, current hash {current}, {len(_split(text)[0])} lines). "
            "Re-read the file before editing; do not reuse old line numbers."
        )


def _number(lines: List[str], first: int = 1, width: int = 4) -> str:
    return "\n".join(
        f"{first + i:>{width}}| {line}" for i, line in enumerate(lines)
    )


def _width(total: int) -> int:
    return max(4, len(str(max(total, 1))))


def _clip(lines: List[str], limit: int) -> str:
    if len(lines) <= limit:
        return "\n".join(lines)
    return "\n".join(lines[:limit]) + f"\n... ({len(lines) - limit} more lines)"


def _near_miss(text_lines: List[str], needle_lines: List[str]) -> str:
    """Best-effort diagnostic for a failed anchor match."""
    n = len(needle_lines)
    if not text_lines:
        return "The file is empty."
    n = max(1, min(n, len(text_lines)))
    best_ratio, best_i = -1.0, 0
    for i in range(0, len(text_lines) - n + 1):
        ratio = difflib.SequenceMatcher(
            None, needle_lines, text_lines[i:i + n], autojunk=False
        ).ratio()
        if ratio > best_ratio:
            best_ratio, best_i = ratio, i
    if best_ratio < 0.45:
        return ""
    lo = max(0, best_i - 2)
    hi = min(len(text_lines), best_i + n + 2)
    return (
        f"Closest text is at lines {best_i + 1}-{best_i + n} "
        f"({best_ratio:.0%} similar):\n"
        + _number(text_lines[lo:hi], lo + 1, _width(len(text_lines)))
    )


def _make_result(path: str, old_text: str, new_text: str,
                 match: str = "exact", warning: Optional[str] = None) -> dict:
    old_lines, _ = _split(old_text)
    new_lines, _ = _split(new_text)
    sm = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    ops = [op for op in sm.get_opcodes() if op[0] != "equal"]

    added = sum(j2 - j1 for tag, i1, i2, j1, j2 in ops
                if tag in ("insert", "replace"))
    removed = sum(i2 - i1 for tag, i1, i2, j1, j2 in ops
                  if tag in ("delete", "replace"))
    changed_range = None
    if ops:
        first_new = min(o[3] for o in ops) + 1
        last_new = max(o[4] for o in ops)
        changed_range = [first_new, max(first_new, last_new)]

    # Numbered preview of the post-edit region(s), marking added/changed lines.
    preview = ""
    if ops:
        changed_new = set()
        ranges = []
        for tag, i1, i2, j1, j2 in ops:
            if tag != "delete":
                changed_new.update(range(j1, j2))
            lo = max(0, j1 - _PREVIEW_CONTEXT)
            hi = min(len(new_lines), j2 + _PREVIEW_CONTEXT)
            if lo == hi:  # pure deletion: show surrounding lines
                lo, hi = max(0, j1 - _PREVIEW_CONTEXT), min(
                    len(new_lines), j1 + _PREVIEW_CONTEXT
                )
            ranges.append((lo, hi))
        merged: List[list] = []
        for lo, hi in sorted(ranges):
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        merged = merged[:3]
        width = _width(len(new_lines))
        out: List[str] = []
        for lo, hi in merged:
            if out and len(out) < _MAX_PREVIEW_LINES:
                out.append("...")
            for idx in range(lo, hi):
                if len(out) >= _MAX_PREVIEW_LINES:
                    out.append("... (preview truncated)")
                    break
                mark = ">" if idx in changed_new else " "
                out.append(f"{idx + 1:>{width}}{mark}| {new_lines[idx]}")
            if len(out) >= _MAX_PREVIEW_LINES:
                break
        preview = "\n".join(out)

    diff = ""
    if ops and removed > 0:
        diff = "\n".join(difflib.unified_diff(
            old_lines, new_lines,
            fromfile=f"a/{os.path.basename(path)}",
            tofile=f"b/{os.path.basename(path)}",
            n=_PREVIEW_CONTEXT, lineterm="",
        ))
        diff = _clip(diff.split("\n"), _MAX_DIFF_LINES) if diff else ""

    return {
        "ok": True,
        "file_path": os.path.abspath(path),
        "file_hash": _sha(new_text),
        "total_lines": len(new_lines),
        "changed_range": changed_range,
        "lines_added": added,
        "lines_removed": removed,
        "match": match,
        "preview": preview,
        "diff": diff,
        "note": "Applied to disk. `preview` shows the new content with line "
                "numbers; no re-read is needed to verify it.",
        **({"warning": warning} if warning else {}),
    }


def _normalize_content(lines: Union[str, List[str], None]) -> List[str]:
    """Accept a list of lines, or a string with embedded newlines.

    Models sometimes serialise a list as a JSON string (e.g. "[]" or
    '["a", "b"]'); accept that too instead of writing a literal `[]` line.
    """
    if lines is None:
        return []
    if isinstance(lines, str):
        value = lines.replace("\r\n", "\n")
        stripped = value.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list) and all(
                    isinstance(item, str) for item in parsed
                ):
                    return _normalize_content(parsed)
            except (json.JSONDecodeError, TypeError):
                pass
        if value.endswith("\n"):
            value = value[:-1]
        return [] if value == "" else value.split("\n")
    out: List[str] = []
    for item in lines:
        if not isinstance(item, str):
            item = str(item)
        item = item.replace("\r\n", "\n")
        if item.endswith("\n"):
            item = item[:-1]
        out.extend(item.split("\n"))
    return out


def _with_timestamp(lines: List[str], add_timestamp: bool) -> List[str]:
    if not add_timestamp or not lines:
        return lines
    ts = datetime.now().strftime("[%Y-%m-%d %H:%M:%S] ")
    return [ts + lines[0], *lines[1:]]


def _require_file(path: str) -> None:
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"File not found: {path}. Use edit_file(mode='overwrite') to create it."
        )


# ---------------------------------------------------------------------------
# read_file
# ---------------------------------------------------------------------------

@tool 
def get_timestamp() -> str:
    '''
    Return the timestamp of current moment.
    '''
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@tool
def read_file(
    runtime:ToolRuntime[Any],
    file_path: str,
    start_line: Optional[int] = None,
    end_line: Optional[int] = None,
    max_lines: Optional[int] = None,
) -> dict:
    '''
    Read a UTF-8 text file by line number. Counterpart of `edit_file`.

    Args:
        file_path: Absolute path to the file.
        start_line: First line to read (1-based). `None` reads from line 1.
        end_line: Last line to read (inclusive). `None` reads to EOF.
        max_lines: Optional cap on the number of returned lines. When the
            range is longer, `truncated=True` and `next_start_line` is set.

    Returns:
        A dict with `file_hash` (pass it as `expected_hash` to edit_file),
        `total_lines`, the returned range, `lines` as `[line_number, content]`
        pairs, `truncated`, and `next_start_line`.
    '''
    policy_error = _file_policy_error(runtime, file_path, "read", allow_skill_dirs=True)
    if policy_error:
        return policy_error
    
    path = os.path.abspath(os.path.expanduser(file_path))
    _require_file(path)

    text, _bom = _read_text(path)
    file_lines, _trailing = _split(text)
    total = len(file_lines)

    first = 1 if start_line is None else start_line
    if first < 1:
        raise ToolError("start_line must be >= 1 (line numbers are 1-based).")
    if first > total + 1:
        raise ToolError(
            f"start_line={first} is past EOF: {path} has {total} lines. "
            f"Valid range is 1..{total}."
        )

    last = total if end_line is None else end_line
    if last < first - 1:
        raise ToolError("end_line must be >= start_line.")
    last = min(last, total)

    truncated = False
    if max_lines is not None and max_lines > 0 and last - first + 1 > max_lines:
        last = first + max_lines - 1
        truncated = last < total

    chunk = file_lines[first - 1:last] if last >= first else []
    _versions.put(path, _sha(text))

    return {
        "file_path": path,
        "file_hash": _sha(text),
        "total_lines": total,
        "start_line": first if chunk else None,
        "end_line": last if chunk else None,
        "returned_lines": len(chunk),
        "truncated": truncated,
        "next_start_line": (last + 1) if truncated else None,
        "lines": [[first + i, line] for i, line in enumerate(chunk)],
    }


# ---------------------------------------------------------------------------
# edit_file -- content-anchored replacement
# ---------------------------------------------------------------------------

def _anchor_replace(path: str, old_string: str, new_string: str,
                    replace_all: bool, expected_hash: Optional[str]) -> dict:
    """Replace an exact text block; safe against line-number drift."""
    _require_file(path)
    if old_string == "":
        raise ToolError(
            "old_string must not be empty. Use edit_file(mode='overwrite') to "
            "rewrite a whole file."
        )

    text, bom = _read_text(path)
    newline = _detect_newline(text)

    # Hash is a safety net, not a lock: agents often batch several edits that
    # were all prepared against the same version. If the anchor still matches
    # uniquely, applying the edit is safe; we just report the stale hash.
    stale = None
    try:
        _check_version(path, text, expected_hash)
    except StaleFileError as exc:
        stale = str(exc)

    old = _adapt_newlines(old_string, newline)
    new = _adapt_newlines(new_string, newline)

    file_lines, trailing = _split(text)
    width = _width(len(file_lines))
    count = text.count(old)

    if count == 1:
        idx = text.index(old)
        new_text = text[:idx] + new + text[idx + len(old):]
        match = "exact"
    elif count > 1 and replace_all:
        new_text = text.replace(old, new)
        match = "exact_all"
    elif count > 1:
        line_numbers = []
        start = 0
        while len(line_numbers) < 5:
            idx = text.find(old, start)
            if idx < 0:
                break
            line_numbers.append(text.count("\n", 0, idx) + 1)
            start = idx + max(1, len(old))
        snippets = []
        for line_no in line_numbers[:3]:
            lo, hi = max(1, line_no - 1), min(len(file_lines), line_no + 1)
            snippets.append(_number(file_lines[lo - 1:hi], lo, width))
        raise ToolError(
            f"old_string occurs {count} times in {path} (lines "
            f"{', '.join(map(str, line_numbers))}{', ...' if count > 5 else ''}). "
            "Add surrounding context so it matches exactly once, or pass "
            "replace_all=True if every occurrence should change.\n"
            + "\n---\n".join(snippets)
        )
    else:
        # Whitespace-tolerant fallback for whole-line blocks. Deliberately
        # conservative: it must match complete lines, using stripped content.
        needle = old[:-1] if old.endswith(newline) else old
        needle_lines = needle.split(newline)
        norm_needle = [line.strip() for line in needle_lines]
        candidates = [
            i for i in range(0, len(file_lines) - len(needle_lines) + 1)
            if [line.strip() for line in file_lines[i:i + len(needle_lines)]]
            == norm_needle
        ]
        if len(candidates) == 1 or (candidates and replace_all):
            new_lines = _normalize_content(new_string)
            if replace_all:
                for i in reversed(candidates):
                    file_lines[i:i + len(needle_lines)] = new_lines
            else:
                i = candidates[0]
                file_lines[i:i + len(needle_lines)] = new_lines
            new_text = _join(file_lines, newline, trailing)
            match = "whitespace_insensitive"
        elif len(candidates) > 1:
            raise ToolError(
                f"old_string matches {len(candidates)} places in {path} after "
                f"ignoring indentation (lines "
                f"{', '.join(str(i + 1) for i in candidates[:5])}). "
                "Include more context or pass replace_all=True.\n"
                + _number(file_lines[max(0, candidates[0] - 1):
                                     candidates[0] + len(needle_lines) + 1],
                          max(1, candidates[0]), width)
            )
        else:
            hint = _near_miss(file_lines, norm_needle)
            raise ToolError(
                f"old_string was not found in {path}. Copy it exactly from "
                "read_file, including indentation and blank lines."
                + (f"\n{hint}" if hint else "")
            )

    if new_text == text:
        result = _make_result(path, text, text)
        result["note"] = "new_string is identical to the matched text; file unchanged."
        return result

    _atomic_write(path, new_text, bom)
    _versions.put(path, _sha(new_text))
    warning = None
    if stale:
        warning = (
            stale + " The anchor still matched exactly, so the edit was applied; "
            "use the returned file_hash for subsequent edits."
        )
    return _make_result(path, text, new_text, match=match, warning=warning)


# ---------------------------------------------------------------------------
# edit_file -- line-oriented operations
# ---------------------------------------------------------------------------

@tool
def edit_file(
    runtime:ToolRuntime[Any],
    file_path: str,
    lines: Optional[Union[str, List[str]]] = None,
    mode: Literal[
        "append", "overwrite", "replace", "insert", "insert_after"
    ] = "append",
    start_line: Optional[int] = None,
    end_line: Optional[int] = None,
    old_string: Optional[str] = None,
    new_string: Optional[str] = None,
    replace_all: bool = False,
    expected_hash: Optional[str] = None,
    expected_old_text: Optional[str] = None
) -> dict:
    '''
    Edit a text file. PREFERRED: pass `old_string`/`new_string` for an exact
    content-anchored replacement; it is immune to line-number drift. `mode` is
    only needed for line/append/overwrite operations.

    Args:
        file_path: Absolute path to the file.
        lines: Content for line modes, as a list or one string with newlines.
        mode:
            - 'replace': replace an exact block if `old_string` is given
              (PREFERRED), otherwise replace lines start_line..end_line with
              `lines` (both bounds required). If `old_string` is supplied,
              anchor mode is used even when `mode` is omitted.
            - 'insert': insert `lines` before start_line.
            - 'insert_after': insert `lines` after start_line (0 = top).
            - 'append': append `lines` at end of file (only when old_string is
              not supplied).
            - 'overwrite': replace the whole file (requires expected_hash
              unless the file does not exist yet).
        start_line: 1-based anchor line for line modes.
        end_line: Last line to replace (inclusive), for line-range 'replace'.
        old_string: Exact text to replace for anchor mode, copied verbatim from
            read_file, including indentation. Must be unique unless
            replace_all=True.
        new_string: Replacement for anchor mode. Use "" to delete the block.
        replace_all: Replace every exact anchor occurrence (default False).
        expected_hash: `file_hash` from read_file or the previous edit. For
            line modes this rejects stale line numbers; for anchor mode a
            stale hash is only a warning if the anchor still matches uniquely.
        expected_old_text: Optional guard for line-range 'replace': refuse the
            edit if the current text of the range differs.

    Returns:
        On success: the new `file_hash` for the next edit, `changed_range`,
        line counts, and a numbered `preview` + unified `diff` of the result.
        No re-read is needed to verify the edit.
    '''
    policy_error = _file_policy_error(runtime, file_path, "edit")
    if policy_error:
        return policy_error
    
    path = os.path.abspath(os.path.expanduser(file_path))

    # ---- anchor mode (preferred) ------------------------------------------
    # Models often omit `mode` when they pass old_string/new_string; treat an
    # explicit old_string as an anchor edit even if the default mode is append.
    if old_string is not None:
        if mode not in ("append", "replace"):
            raise ToolError(
                "old_string is only valid for mode='replace' (or with the "
                "default mode). Remove start_line/end_line for anchor edits."
            )
        if new_string is None:
            new_string = (
                "\n".join(_normalize_content(lines)) if lines is not None else ""
            )
        return _anchor_replace(
            path, old_string, new_string, replace_all, expected_hash
        )

    if mode != "append" and lines is None:
        raise ToolError(
            f"{mode} requires `lines`. Pass [] for an empty insertion or deletion; "
            "this guard prevents an omitted argument from wiping content."
        )

    content = _normalize_content(lines)

    # ---- overwrite / create ------------------------------------------------
    if mode == "overwrite":
        exists = os.path.isfile(path)
        if exists:
            old_text, bom = _read_text(path)
            if expected_hash is None:
                raise ToolError(
                    f"Refusing to overwrite {path} without expected_hash. "
                    "Pass the file_hash from read_file (or use mode='replace' "
                    "with old_string for partial edits)."
                )
            _check_version(path, old_text, expected_hash)
        else:
            old_text, bom = "", False
        newline = _detect_newline(old_text) if old_text else "\n"
        new_text = _join(content, newline, True)
        _atomic_write(path, new_text, bom)
        _versions.put(path, _sha(new_text))
        return _make_result(path, old_text, new_text, match="overwrite")

    # ---- everything else needs an existing file ---------------------------
    _require_file(path)
    text, bom = _read_text(path)
    newline = _detect_newline(text)
    file_lines, trailing = _split(text)
    total = len(file_lines)
    width = _width(total)

    _check_version(path, text, expected_hash, require_known=(
        mode in ("replace", "insert", "insert_after")
    ))

    if mode == "append":
        if not content:
            result = _make_result(path, text, text)
            result["note"] = "No lines supplied; file unchanged."
            return result
        new_lines = list(file_lines) + content
        new_text = _join(new_lines, newline, True)
        match = "append"

    elif mode == "insert":
        if start_line is None:
            raise ToolError("insert requires start_line (insert before it).")
        if not 1 <= start_line <= total + 1:
            raise ToolError(
                f"start_line={start_line} is out of range for insert: "
                f"{path} has {total} lines (valid 1..{total + 1})."
                + (f"\n{_number(file_lines[-5:], max(1, total - 4), width)}"
                   if file_lines else "")
            )
        idx = start_line - 1
        new_lines = file_lines[:idx] + content + file_lines[idx:]
        new_text = _join(new_lines, newline, trailing)
        match = "insert"

    elif mode == "insert_after":
        if start_line is None:
            raise ToolError("insert_after requires start_line (0 = before line 1).")
        if not 0 <= start_line <= total:
            raise ToolError(
                f"start_line={start_line} is out of range for insert_after: "
                f"{path} has {total} lines (valid 0..{total})."
            )
        idx = start_line
        new_lines = file_lines[:idx] + content + file_lines[idx:]
        new_text = _join(new_lines, newline, trailing)
        match = "insert_after"

    elif mode == "replace":
        if start_line is None or end_line is None:
            raise ToolError(
                "Line-range replace requires both start_line and end_line "
                "(inclusive). To replace an exact text block, pass old_string "
                "and new_string instead."
            )
        if not 1 <= start_line <= end_line <= total:
            raise ToolError(
                f"Line range {start_line}-{end_line} is invalid for {path} "
                f"({total} lines). Valid range is 1..{total}, inclusive."
                + (f"\n{_number(file_lines[-5:], max(1, total - 4), width)}"
                   if file_lines else "")
            )
        if expected_old_text is not None and expected_old_text != "":
            expected_lines, _ = _split(
                _adapt_newlines(expected_old_text, newline)
            )
            actual = file_lines[start_line - 1:end_line]
            # Compare content, not incidental indentation: models routinely
            # omit leading spaces when they quote a line in the guard.
            if [line.strip() for line in expected_lines] != [
                line.strip() for line in actual
            ]:
                raise ToolError(
                    f"expected_old_text does not match lines "
                    f"{start_line}-{end_line} of {path}. Actual content:\n"
                    + _number(actual, start_line, width)
                    + "\nRe-read the file and retry with the correct range."
                )
        new_lines = (
            file_lines[:start_line - 1] + content + file_lines[end_line:]
        )
        new_text = _join(new_lines, newline, trailing)
        match = "replace_lines"

    else:  # pragma: no cover - Literal constrains this
        raise ToolError(f"Unknown mode: {mode}")

    if new_text == text:
        result = _make_result(path, text, text)
        result["note"] = "Edit produced no change."
        return result

    _atomic_write(path, new_text, bom)
    _versions.put(path, _sha(new_text))
    return _make_result(path, text, new_text, match=match)
