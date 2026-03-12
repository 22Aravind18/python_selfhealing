"""
Self-Healing Bot — Logic-Aware Healer  v4
==========================================
Extends v3 with LOGICAL BUG DETECTION on top of crash detection.

The core problem:
  Syntax/runtime errors → Python crashes → easy to detect
  Logical errors        → Python succeeds → output is silently wrong ← NEW

Four strategies to catch logical bugs (can use one or all):

  STRATEGY 1 — Assertions file  (assert_<script>.py)
      You write simple assertions about what the output should be.
      Healer runs them after every execution. If they fail → logic bug found.
      Example: assert result["total"] > 0, "Total must be positive"

  STRATEGY 2 — Expected output snapshot  (.expected_output)
      You save a known-good output once. Healer compares every run to it.
      If output drifts → logic bug found.

  STRATEGY 3 — LLM output review  (LOGIC_REVIEW=True)
      After every successful run, the LLM reads the script + output and
      asks: "Does this output make logical sense for what the script intends?"
      Catches obvious nonsense: negative prices, empty DataFrames, wrong types.

  STRATEGY 4 — Sanity rules  (sanity_<script>.json)
      You define simple JSON rules: min/max values, required keys, non-empty checks.
      Zero Python knowledge needed to write these.
      Example: {"total_revenue": {"min": 0}, "rows": {"min_count": 1}}

USAGE
-----
  python healer.py run myscript.py                    ← all strategies auto-detected
  python healer.py run myscript.py --snapshot         ← save current output as expected
  python healer.py run myscript.py --no-logic-review  ← skip LLM review (faster)

SETUP
-----
  pip install langgraph langchain-openai watchdog
  export OPENROUTER_API_KEY="sk-or-..."
"""

import os
import re
import sys
import json
import time
import logging
import subprocess
import shutil
import difflib
from datetime import datetime
from pathlib import Path
from typing import TypedDict, Optional, List

from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
MAX_RETRIES        = 6
BACKUP_ORIGINALS   = True
CONFIRM_FIX        = False
ALLOW_PIP          = True
FILE_SEARCH_DEPTH  = 4

# Logic detection strategies — set False to disable individually
STRATEGY_ASSERTIONS   = True   # run assert_<script>.py if it exists
STRATEGY_SNAPSHOT     = True   # compare output to .expected_output if it exists
STRATEGY_LLM_REVIEW   = True   # ask LLM "does this output make sense?"
STRATEGY_SANITY_RULES = True   # check sanity_<script>.json rules if it exists

# LLM review is skipped if script ran in under this many milliseconds
# (avoid reviewing trivial 1-line scripts)
LLM_REVIEW_MIN_OUTPUT_CHARS = 10


# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────
LOG_FILE = f"healer_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
log = logging.getLogger("Healer")
log.setLevel(logging.DEBUG)
log.propagate = False
fmt = logging.Formatter("%(asctime)s [%(levelname)-8s] %(message)s")
_ch = logging.StreamHandler(sys.stdout)
_ch.setFormatter(fmt)
log.addHandler(_ch)
_fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
_fh.setFormatter(fmt)
log.addHandler(_fh)


# ─────────────────────────────────────────────────────────────────────────────
# LLM
# ─────────────────────────────────────────────────────────────────────────────
def get_llm():
    return ChatOpenAI(
        model="arcee-ai/trinity-large-preview:free",
        openai_api_base="https://openrouter.ai/api/v1",
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    )


# ─────────────────────────────────────────────────────────────────────────────
# STATE
# ─────────────────────────────────────────────────────────────────────────────
class HealerState(TypedDict):
    script_path:        str
    source_code:        str
    error_output:       str
    run_output:         str
    error_type:         str   # "missing_module"|"missing_file"|"missing_dir"|
                              # "logic_assertion"|"logic_snapshot"|"logic_llm"|
                              # "logic_sanity"|"code_error"|""
    logic_issue:        str   # human-readable description of the logic problem
    missing_modules:    List[str]
    missing_filename:   str
    found_file_path:    str
    packages_installed: List[str]
    diagnosis:          Optional[str]
    fixed_code:         Optional[str]
    retry_count:        int
    max_retries:        int
    status:             str   # "running"|"success"|"failed"


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS — shared utilities
# ─────────────────────────────────────────────────────────────────────────────
def _strip_fences(code: str) -> str:
    lines = code.strip().splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _classify_runtime_error(stderr: str) -> tuple[str, List[str], str]:
    modules = []
    for pat in [r"ModuleNotFoundError: No module named '([^']+)'",
                r"ModuleNotFoundError: No module named \"([^\"]+)\""]:
        for m in re.findall(pat, stderr):
            top = m.split(".")[0]
            if top not in modules:
                modules.append(top)
    if modules:
        return "missing_module", modules, ""

    fnf = re.search(r"\[Errno 2\] No such file or directory: '([^']+)'", stderr)
    if not fnf:
        fnf = re.search(r"\[Errno 2\] No such file or directory: \"([^\"]+)\"", stderr)
    if fnf:
        missing_path = fnf.group(1)
        filename = Path(missing_path).name
        output_signals = ["/output", "/outputs", "/results", "/reports", "/dist"]
        is_output = (
            any(sig in missing_path.replace("\\", "/").lower() for sig in output_signals)
            or not Path(missing_path).suffix
        )
        return ("missing_dir" if is_output else "missing_file"), [], filename

    return "code_error", [], ""


def _pypi_name(name: str) -> str:
    return {
        "sklearn": "scikit-learn", "cv2": "opencv-python",
        "PIL": "Pillow", "bs4": "beautifulsoup4",
        "yaml": "PyYAML", "dotenv": "python-dotenv",
        "dateutil": "python-dateutil", "attr": "attrs",
    }.get(name, name)


def run_script(path: str) -> tuple[bool, str, str]:
    script_dir = str(Path(path).parent.resolve())
    try:
        r = subprocess.run(
            [sys.executable, path],
            capture_output=True, text=True, timeout=120,
            cwd=script_dir,
        )
        return r.returncode == 0, r.stdout.strip(), r.stderr.strip()
    except subprocess.TimeoutExpired:
        return False, "", "TimeoutExpired: script ran >120s."


def read_source(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def write_source(path: str, code: str):
    if BACKUP_ORIGINALS:
        bak = path + ".bak"
        shutil.copy2(path, bak)
        log.info("    💾 Backup → %s", bak)
    with open(path, "w", encoding="utf-8") as f:
        f.write(code)
    log.info("    ✏️  Patched → %s", path)


def pip_install(packages: List[str]) -> tuple[bool, str]:
    cmd = [sys.executable, "-m", "pip", "install"] + packages
    log.info("    Running: %s", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def _search_for_file(filename: str, start_dir: str, depth: int = FILE_SEARCH_DEPTH) -> Optional[str]:
    skip = {".venv", "venv", "env", "__pycache__", ".git", "node_modules"}
    p = Path(start_dir).resolve()
    roots = []
    for _ in range(depth + 1):
        roots.append(p)
        if p.parent == p:
            break
        p = p.parent
    for root in roots:
        try:
            for found in root.rglob(filename):
                if not any(d in skip for d in found.parts):
                    return str(found.resolve())
        except PermissionError:
            continue
    return None


# ─────────────────────────────────────────────────────────────────────────────
# LOGIC DETECTION — the new layer
# ─────────────────────────────────────────────────────────────────────────────

def _get_sidecar_path(script_path: str, suffix: str) -> Path:
    """Return path to a sidecar file next to the script."""
    p = Path(script_path)
    return p.parent / (p.stem + suffix)


def _check_assertions(script_path: str, stdout: str) -> tuple[bool, str]:
    """
    STRATEGY 1: Run assert_<scriptname>.py if it exists.

    The assertions file receives the script's stdout via an env var
    HEALER_OUTPUT so it can parse and assert on the actual output.

    Example assert_main.py:
        import os, json
        out = os.environ.get("HEALER_OUTPUT", "")
        data = json.loads(out)
        assert data["total"] > 0, "Total revenue must be positive"
        assert len(data["rows"]) >= 1, "Must have at least 1 row"
    """
    assert_file = _get_sidecar_path(script_path, "_assert.py")
    if not assert_file.exists():
        return True, ""

    log.info("    🧪 Running assertions: %s", assert_file)
    env = os.environ.copy()
    env["HEALER_OUTPUT"] = stdout

    r = subprocess.run(
        [sys.executable, str(assert_file)],
        capture_output=True, text=True, timeout=30,
        cwd=str(assert_file.parent),
        env=env,
    )
    if r.returncode != 0:
        msg = (r.stdout + r.stderr).strip()
        log.warning("    ❌ Assertions FAILED:\n%s", msg)
        return False, f"Assertion failure:\n{msg}"

    log.info("    ✅ Assertions passed")
    return True, ""


def _check_snapshot(script_path: str, stdout: str) -> tuple[bool, str]:
    """
    STRATEGY 2: Compare output to a saved .expected_output snapshot.
    Run with --snapshot flag once to save the known-good output.
    """
    snap_file = _get_sidecar_path(script_path, ".expected_output")
    if not snap_file.exists():
        return True, ""

    expected = snap_file.read_text(encoding="utf-8").strip()
    actual   = stdout.strip()

    if actual == expected:
        log.info("    ✅ Output matches snapshot")
        return True, ""

    # Show a readable diff
    diff = "\n".join(difflib.unified_diff(
        expected.splitlines(), actual.splitlines(),
        fromfile="expected", tofile="actual", lineterm=""
    ))
    log.warning("    ❌ Output differs from snapshot:\n%s", diff)
    return False, (
        f"Output does not match saved snapshot.\n\n"
        f"Expected:\n{expected}\n\n"
        f"Actual:\n{actual}\n\n"
        f"Diff:\n{diff}"
    )


def _check_sanity_rules(script_path: str, stdout: str) -> tuple[bool, str]:
    """
    STRATEGY 3: Check sanity_<scriptname>.json rules.

    The JSON rules file defines simple checks on the script's printed output.
    The script must print a JSON object for this to work.

    Example sanity_main.json:
    {
      "total_revenue":   { "type": "number", "min": 0, "max": 1000000 },
      "row_count":       { "type": "number", "min": 1 },
      "status":          { "type": "string", "equals": "success" },
      "results":         { "type": "list",   "min_count": 1 },
      "customer_name":   { "type": "string", "not_empty": true }
    }
    """
    rules_file = _get_sidecar_path(script_path, "_sanity.json")
    if not rules_file.exists():
        return True, ""

    try:
        rules = json.loads(rules_file.read_text())
    except json.JSONDecodeError as e:
        log.warning("    ⚠️  Could not parse sanity rules: %s", e)
        return True, ""

    # Try to parse the script output as JSON
    try:
        # Try to extract JSON from stdout (even if there's extra print noise)
        json_match = re.search(r'\{.*\}|\[.*\]', stdout, re.DOTALL)
        if not json_match:
            log.warning("    ⚠️  Sanity rules exist but output is not JSON — skipping")
            return True, ""
        data = json.loads(json_match.group())
    except json.JSONDecodeError:
        log.warning("    ⚠️  Could not parse output as JSON for sanity check — skipping")
        return True, ""

    violations = []
    for key, rule in rules.items():
        val = data.get(key)
        if val is None:
            violations.append(f"  • '{key}' is missing from output")
            continue

        rtype = rule.get("type")

        if rtype == "number":
            try:
                v = float(val)
                if "min" in rule and v < rule["min"]:
                    violations.append(f"  • '{key}' = {v} is below minimum {rule['min']}")
                if "max" in rule and v > rule["max"]:
                    violations.append(f"  • '{key}' = {v} exceeds maximum {rule['max']}")
            except (TypeError, ValueError):
                violations.append(f"  • '{key}' should be a number, got: {type(val).__name__}")

        elif rtype == "string":
            if rule.get("not_empty") and not str(val).strip():
                violations.append(f"  • '{key}' is empty string")
            if "equals" in rule and str(val) != str(rule["equals"]):
                violations.append(f"  • '{key}' = '{val}' expected '{rule['equals']}'")
            if "contains" in rule and rule["contains"] not in str(val):
                violations.append(f"  • '{key}' = '{val}' must contain '{rule['contains']}'")

        elif rtype == "list":
            if not isinstance(val, list):
                violations.append(f"  • '{key}' should be a list, got: {type(val).__name__}")
            elif "min_count" in rule and len(val) < rule["min_count"]:
                violations.append(f"  • '{key}' has {len(val)} items, minimum is {rule['min_count']}")
            elif "max_count" in rule and len(val) > rule["max_count"]:
                violations.append(f"  • '{key}' has {len(val)} items, maximum is {rule['max_count']}")

        elif rtype == "bool":
            if "equals" in rule and bool(val) != bool(rule["equals"]):
                violations.append(f"  • '{key}' = {val} expected {rule['equals']}")

    if violations:
        msg = "Sanity rule violations:\n" + "\n".join(violations)
        log.warning("    ❌ %s", msg)
        return False, msg

    log.info("    ✅ Sanity rules passed")
    return True, ""


def _check_llm_review(script_path: str, source_code: str, stdout: str) -> tuple[bool, str]:
    """
    STRATEGY 4: Ask the LLM to review the output for logical correctness.

    The LLM reads the script's intent + actual output and decides if the
    output makes logical sense. This catches:
    - Negative prices/counts
    - Empty DataFrames when data exists
    - Wrong aggregations
    - Off-by-one errors
    - Division that should not produce 0
    """
    if not stdout or len(stdout) < LLM_REVIEW_MIN_OUTPUT_CHARS:
        return True, ""

    log.info("    🤖 Asking LLM to review output for logical correctness...")
    llm = get_llm()

    prompt = (
        "You are a code reviewer checking if a script's output is logically correct.\n\n"
        f"Script:\n```python\n{source_code}\n```\n\n"
        f"Actual output produced:\n{stdout}\n\n"
        "Answer ONLY in this exact JSON format (no markdown, no extra text):\n"
        "{\n"
        '  "is_correct": true or false,\n'
        '  "issues": "describe any logical problems, or empty string if none"\n'
        "}\n\n"
        "Flag as incorrect if you see:\n"
        "- Numbers that should be positive but are negative or zero\n"
        "- Empty results when the script clearly expects data\n"
        "- Aggregations that produce obviously wrong totals\n"
        "- Wrong data types in output\n"
        "- Results that contradict the script's clear intent\n"
        "- Calculations that are mathematically impossible given the inputs\n"
        "If you are NOT sure, set is_correct to true (don't flag healthy scripts).\n"
    )

    try:
        resp = llm.invoke(prompt).content.strip()
        # strip fences if model adds them
        clean = re.sub(r"```[a-z]*", "", resp).strip()
        result = json.loads(clean)
        is_correct = bool(result.get("is_correct", True))
        issues     = result.get("issues", "").strip()

        if is_correct:
            log.info("    ✅ LLM review: output looks correct")
            return True, ""
        else:
            log.warning("    ❌ LLM review found logical issue: %s", issues)
            return False, f"LLM logic review flagged an issue:\n{issues}"

    except (json.JSONDecodeError, Exception) as e:
        log.warning("    ⚠️  LLM review parse failed (%s) — skipping", e)
        return True, ""   # fail open: don't block on parse errors


def check_all_logic_strategies(
    script_path: str, source_code: str, stdout: str
) -> tuple[bool, str, str]:
    """
    Run all enabled logic strategies.
    Returns (all_passed, error_type, issue_description).
    """
    if STRATEGY_ASSERTIONS:
        ok, issue = _check_assertions(script_path, stdout)
        if not ok:
            return False, "logic_assertion", issue

    if STRATEGY_SNAPSHOT:
        ok, issue = _check_snapshot(script_path, stdout)
        if not ok:
            return False, "logic_snapshot", issue

    if STRATEGY_SANITY_RULES:
        ok, issue = _check_sanity_rules(script_path, stdout)
        if not ok:
            return False, "logic_sanity", issue

    if STRATEGY_LLM_REVIEW:
        ok, issue = _check_llm_review(script_path, source_code, stdout)
        if not ok:
            return False, "logic_llm", issue

    return True, "", ""


# ─────────────────────────────────────────────────────────────────────────────
# NODE 1 — run_script  (now includes logic checking after success)
# ─────────────────────────────────────────────────────────────────────────────
def run_script_node(state: HealerState) -> HealerState:
    attempt = state["retry_count"] + 1
    log.info("━" * 62)
    log.info("▶   NODE  run_script  (attempt %d / %d)",
             attempt, state["max_retries"] + 1)
    log.info("    Script : %s", state["script_path"])
    log.info("    cwd    : %s", str(Path(state["script_path"]).parent.resolve()))

    source = read_source(state["script_path"])
    ok, stdout, stderr = run_script(state["script_path"])

    # ── Script crashed — runtime error ────────────────────────────────────────
    if not ok:
        log.warning("    ❌ Script CRASHED")
        log.warning("    stderr:\n%s", stderr)
        error_type, modules, missing_filename = _classify_runtime_error(stderr)
        log.info("    🔎 Classified as: [%s]", error_type)
        return {
            **state,
            "source_code":      source,
            "run_output":       "",
            "error_output":     stderr,
            "error_type":       error_type,
            "missing_modules":  modules,
            "missing_filename": missing_filename,
            "found_file_path":  "",
            "logic_issue":      "",
            "status":           "running",
        }

    # ── Script ran — now check logic ──────────────────────────────────────────
    log.info("    ✅ Script ran (no crash) — checking logic...")
    if stdout:
        log.info("    Output:\n%s", stdout)

    logic_ok, logic_error_type, logic_issue = check_all_logic_strategies(
        state["script_path"], source, stdout
    )

    if logic_ok:
        log.info("    ✅ All logic checks passed — DONE")
        return {
            **state,
            "source_code":    source,
            "run_output":     stdout,
            "error_output":   "",
            "error_type":     "",
            "logic_issue":    "",
            "missing_modules": [],
            "missing_filename": "",
            "found_file_path":  "",
            "status":         "success",
        }
    else:
        log.warning("    ❌ Logic issue detected [%s]: %s", logic_error_type, logic_issue)
        return {
            **state,
            "source_code":    source,
            "run_output":     stdout,
            "error_output":   "",         # no crash, so stderr is empty
            "error_type":     logic_error_type,
            "logic_issue":    logic_issue,
            "missing_modules": [],
            "missing_filename": "",
            "found_file_path":  "",
            "status":         "running",
        }


# ─────────────────────────────────────────────────────────────────────────────
# NODE 2 — install_packages
# ─────────────────────────────────────────────────────────────────────────────
def install_packages_node(state: HealerState) -> HealerState:
    log.info("━" * 62)
    log.info("📦  NODE  install_packages")

    if not ALLOW_PIP:
        log.warning("    ALLOW_PIP=False — routing to code fix.")
        return {**state, "error_type": "code_error"}

    raw   = state["missing_modules"]
    names = [_pypi_name(n) for n in raw]

    try:
        import json as _json
        llm  = get_llm()
        resp = llm.invoke(
            f"These Python import names caused ModuleNotFoundError: {raw}\n"
            "Reply with ONLY a JSON list of correct PyPI package names.\n"
            "Example: [\"pandas\", \"scikit-learn\"]\nNo markdown."
        ).content.strip()
        match = re.search(r'\[.*?\]', resp, re.DOTALL)
        if match:
            names = _json.loads(match.group())
            log.info("    🤖 LLM confirmed names: %s", names)
    except Exception as e:
        log.warning("    LLM name lookup failed (%s), using: %s", e, names)

    already    = state.get("packages_installed", [])
    to_install = [p for p in names if p not in already]

    if not to_install:
        log.warning("    Already attempted all packages — routing to code fix.")
        return {**state, "error_type": "code_error"}

    ok, out = pip_install(to_install)
    log.info("    %s\n%s", "✅ pip OK" if ok else "⚠️  pip issues", out)

    return {
        **state,
        "packages_installed": already + to_install,
        "retry_count":        state["retry_count"] + 1,
        "error_type":         "post_install",
    }


# ─────────────────────────────────────────────────────────────────────────────
# NODE 3 — find_file
# ─────────────────────────────────────────────────────────────────────────────
def find_file_node(state: HealerState) -> HealerState:
    log.info("━" * 62)
    log.info("🗂️   NODE  find_file")

    filename  = state["missing_filename"]
    start_dir = str(Path(state["script_path"]).parent.resolve())
    found     = _search_for_file(filename, start_dir)

    if found:
        log.info("    ✅ Found at: %s", found)
    else:
        log.warning("    ❌ Not found within %d levels", FILE_SEARCH_DEPTH)

    return {
        **state,
        "found_file_path": found or "",
        "error_type":      "code_error",
    }


# ─────────────────────────────────────────────────────────────────────────────
# NODE 4 — diagnose  (now handles both crash errors AND logic issues)
# ─────────────────────────────────────────────────────────────────────────────
def diagnose_node(state: HealerState) -> HealerState:
    log.info("━" * 62)
    log.info("🔍  NODE  diagnose  (retry %d / %d)",
             state["retry_count"], state["max_retries"])

    script_dir = str(Path(state["script_path"]).parent.resolve())
    llm        = get_llm()

    is_logic = state["error_type"].startswith("logic_")

    # Build context depending on error type
    if is_logic:
        strategy_name = {
            "logic_assertion": "Assertion test failure",
            "logic_snapshot":  "Output snapshot mismatch",
            "logic_sanity":    "Sanity rule violation",
            "logic_llm":       "LLM output review",
        }.get(state["error_type"], "Logic check")

        problem_ctx = (
            f"⚠️  The script ran WITHOUT crashing, but has a LOGICAL BUG.\n"
            f"Detection method: {strategy_name}\n\n"
            f"Script output:\n{state['run_output']}\n\n"
            f"Logic issue found:\n{state['logic_issue']}\n"
        )
    else:
        problem_ctx = f"Runtime error:\n{state['error_output']}\n"

        if state.get("found_file_path"):
            problem_ctx += (
                f"\n⚠️  File '{state['missing_filename']}' found at: {state['found_file_path']}\n"
                "Fix: update the file path in the code to this absolute path.\n"
            )
        elif state.get("missing_filename"):
            problem_ctx += (
                f"\n⚠️  File '{state['missing_filename']}' not found on disk.\n"
            )

    prompt = (
        "You are a Python debugging expert.\n\n"
        f"Script location : {state['script_path']}\n"
        f"Script cwd      : {script_dir}\n\n"
        f"Script:\n```python\n{state['source_code']}\n```\n\n"
        f"{problem_ctx}\n"
        "Explain in 2-4 sentences:\n"
        "1. Exactly what is wrong (be specific)\n"
        "2. The precise fix needed in the code\n"
    )

    diagnosis = llm.invoke(prompt).content.strip()
    log.info("    🩺 Diagnosis:\n%s", diagnosis)
    return {**state, "diagnosis": diagnosis}


# ─────────────────────────────────────────────────────────────────────────────
# NODE 5 — fix_code  (now includes logic bug context)
# ─────────────────────────────────────────────────────────────────────────────
def fix_code_node(state: HealerState) -> HealerState:
    log.info("━" * 62)
    log.info("🔧  NODE  fix_code")

    script_dir = str(Path(state["script_path"]).parent.resolve())
    llm        = get_llm()
    is_logic   = state["error_type"].startswith("logic_")

    extra = ""

    if is_logic:
        extra += (
            "\n🔑 IMPORTANT: This is a LOGICAL BUG — the script runs without crashing "
            "but produces wrong output. Focus on fixing the logic, not syntax.\n"
            f"The problem: {state['logic_issue']}\n"
            f"The script's actual output was:\n{state['run_output']}\n"
        )

    if state.get("found_file_path"):
        extra += (
            f"\n🔑 File '{state['missing_filename']}' found at: {state['found_file_path']}\n"
            "Update the path in code to this exact location.\n"
        )
    elif state.get("missing_filename"):
        extra += (
            f"\n🔑 File '{state['missing_filename']}' does not exist. "
            "Generate sample data or add a clear error message.\n"
        )

    if state.get("packages_installed"):
        extra += (
            f"\nPackages already installed: {state['packages_installed']} — "
            "use correct imports, do not add install commands.\n"
        )

    prompt = (
        "You are a Python expert. Fix the broken script.\n\n"
        f"Script cwd: {script_dir}\n"
        f"{extra}\n"
        f"Script:\n```python\n{state['source_code']}\n```\n\n"
        f"Error/Issue:\n{state['error_output'] or state['logic_issue']}\n\n"
        f"Diagnosis:\n{state['diagnosis']}\n\n"
        "Rules:\n"
        "- Return ONLY the corrected raw Python code. No markdown, no explanation.\n"
        "- Keep ALL original logic intact except what needs fixing.\n"
        "- Add missing stdlib imports if needed.\n"
        "- Add os.makedirs(dir, exist_ok=True) if output directory may not exist.\n"
        "- Fix ALL visible issues in one pass.\n"
    )

    fixed = _strip_fences(llm.invoke(prompt).content)
    log.info("    Fixed code:\n%s", fixed)

    if CONFIRM_FIX:
        print("\n" + "─" * 62)
        print("PROPOSED FIX:\n" + fixed)
        print("─" * 62)
        if input("Apply? [y/n]: ").strip().lower() != "y":
            log.warning("    Rejected by user.")
            return {**state, "retry_count": state["retry_count"] + 1}

    write_source(state["script_path"], fixed)
    return {**state, "fixed_code": fixed, "source_code": fixed,
            "retry_count": state["retry_count"] + 1}


# ─────────────────────────────────────────────────────────────────────────────
# ROUTING
# ─────────────────────────────────────────────────────────────────────────────
def route_after_run(state: HealerState) -> str:
    if state["status"] == "success":
        log.info("━" * 62); log.info("🎉  ROUTE → END (success)"); return "success"
    if state["retry_count"] >= state["max_retries"]:
        log.error("━" * 62); log.error("💀  ROUTE → END (max retries)"); return "give_up"

    et = state["error_type"]
    if et == "missing_module":
        log.info("    ROUTE → install_packages"); return "install"
    if et == "missing_file":
        log.info("    ROUTE → find_file"); return "find_file"
    if et in ("missing_dir", "code_error") or et.startswith("logic_"):
        log.info("    ROUTE → diagnose  [%s]", et); return "diagnose"

    log.info("    ROUTE → diagnose (default)"); return "diagnose"


def route_after_install(state: HealerState) -> str:
    if state["retry_count"] >= state["max_retries"]:
        return "give_up"
    return "retry"


def route_after_find(state: HealerState) -> str:
    if state["retry_count"] >= state["max_retries"]:
        return "give_up"
    return "diagnose"


# ─────────────────────────────────────────────────────────────────────────────
# BUILD GRAPH
# ─────────────────────────────────────────────────────────────────────────────
def build_graph():
    g = StateGraph(HealerState)
    g.add_node("run_script",       run_script_node)
    g.add_node("install_packages", install_packages_node)
    g.add_node("find_file",        find_file_node)
    g.add_node("diagnose",         diagnose_node)
    g.add_node("fix_code",         fix_code_node)

    g.set_entry_point("run_script")
    g.add_conditional_edges("run_script", route_after_run, {
        "success":   END,
        "give_up":   END,
        "install":   "install_packages",
        "find_file": "find_file",
        "diagnose":  "diagnose",
    })
    g.add_conditional_edges("install_packages", route_after_install, {
        "retry": "run_script", "give_up": END,
    })
    g.add_conditional_edges("find_file", route_after_find, {
        "diagnose": "diagnose", "give_up": END,
    })
    g.add_edge("diagnose", "fix_code")
    g.add_edge("fix_code", "run_script")
    return g.compile()


# ─────────────────────────────────────────────────────────────────────────────
# SNAPSHOT SAVE  (python healer.py run myscript.py --snapshot)
# ─────────────────────────────────────────────────────────────────────────────
def save_snapshot(script_path: str):
    path = str(Path(script_path).resolve())
    log.info("📸  Saving output snapshot for: %s", path)
    ok, stdout, stderr = run_script(path)
    if not ok:
        log.error("Script crashed — cannot save snapshot:\n%s", stderr)
        return
    snap_file = _get_sidecar_path(path, ".expected_output")
    snap_file.write_text(stdout, encoding="utf-8")
    log.info("✅  Snapshot saved → %s", snap_file)
    log.info("    Output captured:\n%s", stdout)


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────
def heal(script_path: str):
    path = str(Path(script_path).resolve())
    if not os.path.exists(path):
        log.error("Script not found: %s", path); return

    app = build_graph()

    # Show which strategies are active
    active = []
    if STRATEGY_ASSERTIONS:   active.append("assertions")
    if STRATEGY_SNAPSHOT:     active.append("snapshot")
    if STRATEGY_SANITY_RULES: active.append("sanity-rules")
    if STRATEGY_LLM_REVIEW:   active.append("llm-review")

    log.info("=" * 62)
    log.info("🤖  Self-Healing Bot  v4  START")
    log.info("    Script          : %s", path)
    log.info("    Python          : %s", sys.executable)
    log.info("    Max Retries     : %d", MAX_RETRIES)
    log.info("    Logic strategies: %s", ", ".join(active) or "none")
    log.info("=" * 62)

    initial: HealerState = {
        "script_path": path, "source_code": "", "error_output": "",
        "run_output": "", "error_type": "", "logic_issue": "",
        "missing_modules": [], "missing_filename": "", "found_file_path": "",
        "packages_installed": [], "diagnosis": None, "fixed_code": None,
        "retry_count": 0, "max_retries": MAX_RETRIES,
        "status": "running",
    }

    final = app.invoke(initial)

    log.info("=" * 62)
    log.info("📊  FINAL STATUS  : %s", final["status"].upper())
    log.info("    Retries used  : %d / %d", final["retry_count"], final["max_retries"])
    if final.get("packages_installed"):
        log.info("    pip-installed : %s", final["packages_installed"])
    if final["run_output"]:
        log.info("    Output:\n%s", final["run_output"])
    log.info("=" * 62)
    log.info("📁  Logs → %s", LOG_FILE)
    return final


# ─────────────────────────────────────────────────────────────────────────────
# WATCH MODE
# ─────────────────────────────────────────────────────────────────────────────
def watch(directory: str):
    try:
        from watchdog.observers import Observer
        from watchdog.events import FileSystemEventHandler
    except ImportError:
        log.error("pip install watchdog"); sys.exit(1)

    log.info("👁️   Watch mode ON — %s", directory)

    class PyHandler(FileSystemEventHandler):
        def on_modified(self, event):
            if event.is_directory: return
            p = event.src_path
            if (p.endswith(".py") and not p.endswith(".bak")
                    and "healer.py" not in p
                    and not Path(p).stem.endswith("_assert")):
                log.info("📂  Changed: %s", p)
                time.sleep(0.3)
                heal(p)

    obs = Observer()
    obs.schedule(PyHandler(), path=directory, recursive=True)
    obs.start()
    try:
        while True: time.sleep(1)
    except KeyboardInterrupt:
        obs.stop(); log.info("👁️   Stopped.")
    obs.join()


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def cli():
    usage = (
        "\nUsage:\n"
        "  python healer.py run <script.py>            — run & auto-heal\n"
        "  python healer.py run <script.py> --snapshot — save current output as expected\n"
        "  python healer.py watch <directory>          — watch folder\n"
        "\nLogic detection sidecar files (optional, place next to your script):\n"
        "  <script>_assert.py      — Python assertions on output\n"
        "  <script>.expected_output — saved snapshot to compare against\n"
        "  <script>_sanity.json    — JSON rules (min/max/type checks)\n"
    )

    if len(sys.argv) < 3:
        print(usage); sys.exit(1)

    mode   = sys.argv[1].lower()
    target = sys.argv[2]
    flags  = sys.argv[3:]

    if mode == "run":
        if "--snapshot" in flags:
            save_snapshot(target)
        else:
            # Optionally disable LLM review via flag
            global STRATEGY_LLM_REVIEW
            if "--no-logic-review" in flags:
                STRATEGY_LLM_REVIEW = False
                log.info("LLM logic review disabled via flag")
            heal(target)
    elif mode == "watch":
        watch(target)
    else:
        print(usage); sys.exit(1)


if __name__ == "__main__":
    cli()
