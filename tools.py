"""
tools.py
--------
Tool functions exposed to AutoGen agents via FunctionTool.

Sections
--------
  1. Requirement & Formatting tools  (original)
  2. Knowledge Graph tools           (new – backed by knowledge_graph.py)
  3. Script Generation & Validation  (Java Selenium)
"""

import os
import re
import subprocess

from knowledge_graph import (
    load_jira_csv,
    map_requirement_to_graph,
    map_testcase_to_graph,
    query_concept_memory,
    get_graph_summary,
    export_graph_to_json,
)


# Section 1 – Original requirement & formatting tools


def requirement_parser(requirement: str) -> str:
    """
    Parses a raw requirement into a structured requirement analysis block.
    """
    print("[TOOL TRACE] Step 1: requirement_parser called")
    return f"""
Requirement Analysis:
- Functional Requirement: {requirement}
- Actor: User
- Action: Login
- Condition: Valid credentials
""".strip()


# def test_case_generator(parsed_requirement: str) -> str:
#     """
#     Generates multiple test cases using the parsed requirement.
#     """
#     print("[TOOL TRACE] Step 2: test_case_generator called")
#     return f"""
# Test Case ID: TC_LOGIN_001
# Title: Verify successful login with valid credentials

# Preconditions:
# - User account exists
# - User is on login page

# Steps:
# 1. Enter valid username
# 2. Enter valid password
# 3. Click Login button

# Expected Result:
# - User is redirected to dashboard
# - Login is successful

# ----------------------------------
# Test Case ID: TC_LOGIN_002
# Title: Verify login fails with invalid password

# Preconditions:
# - User account exists
# - User is on login page

# Steps:
# 1. Enter valid username
# 2. Enter invalid password
# 3. Click Login button

# Expected Result:
# - Login fails
# - Error message is displayed
# - User remains on login page

# ----------------------------------
# Test Case ID: TC_LOGIN_003
# Title: Verify login fails with invalid username

# Preconditions:
# - User is on login page

# Steps:
# 1. Enter invalid username
# 2. Enter valid password format
# 3. Click Login button

# Expected Result:
# - Login fails
# - Error message is displayed
# - User remains on login page

# ----------------------------------
# Test Case ID: TC_LOGIN_004
# Title: Verify validation for empty username

# Preconditions:
# - User is on login page

# Steps:
# 1. Leave username field empty
# 2. Enter any password
# 3. Click Login button

# Expected Result:
# - Inline validation message for username is displayed
# - Login request is not submitted

# ----------------------------------
# Test Case ID: TC_LOGIN_005
# Title: Verify validation for empty password

# Preconditions:
# - User is on login page

# Steps:
# 1. Enter valid username
# 2. Leave password field empty
# 3. Click Login button

# Expected Result:
# - Inline validation message for password is displayed
# - Login request is not submitted
# """.strip()


def formatter(parsed_requirement: str, test_case: str) -> str:
    """
    Formats parsed requirement and generated test case into final output.
    """
    print("[TOOL TRACE] Step 3: formatter called")
    return f"""
==================================
FINAL STRUCTURED TEST CASES
==================================

{parsed_requirement}

{test_case}
""".strip()



# Section 2 – Knowledge Graph tools  (in-memory, no Neo4j required)


def kg_load_jira_stories(csv_path: str = "jira_stories.csv") -> str:
    """
    Load Jira stories from a CSV file into the in-memory knowledge graph.
    Maps each story to its Epic and stores keywords in concept memory.
    Call this first, before any mapping operations.
    """
    print(f"[TOOL TRACE] kg_load_jira_stories called with '{csv_path}'")
    return load_jira_csv(csv_path)


def kg_map_requirement(requirement_text: str) -> str:
    """
    Add the parsed requirement as a node in the knowledge graph and
    automatically link it to the most relevant Jira stories by keyword
    overlap. Returns a mapping report with story details.
    """
    print("[TOOL TRACE] kg_map_requirement called")
    return map_requirement_to_graph(requirement_text)


def kg_map_testcases(test_case_block: str, req_id: str = "REQ-001") -> str:
    """
    Add the generated test case block as a node in the knowledge graph and
    link it to the given requirement node.
    """
    print(f"[TOOL TRACE] kg_map_testcases called for '{req_id}'")
    return map_testcase_to_graph(test_case_block, req_id)


def kg_query_memory(query: str) -> str:
    """
    Search the concept memory (in-memory knowledge store) for nodes whose
    keywords overlap with the query text. Returns the most relevant Jira
    stories, requirements, or test cases found in memory.
    """
    print(f"[TOOL TRACE] kg_query_memory called: '{query}'")
    return query_concept_memory(query)


def kg_graph_summary() -> str:
    """
    Return a human-readable summary of the current knowledge graph –
    node/edge counts by type, and the last few session log entries.
    """
    print("[TOOL TRACE] kg_graph_summary called")
    return get_graph_summary()


def kg_export_graph(output_path: str = "graph_snapshot.json") -> str:
    """
    Persist the in-memory knowledge graph and concept memory to JSON files
    for inspection or later use. Call this at the very end of a session.
    """
    print(f"[TOOL TRACE] kg_export_graph called -> '{output_path}'")
    return export_graph_to_json(output_path)


# ─────────────────────────────────────────────────────────────────
# Section 3 – Script Generation & Validation  (Java Selenium)
#
# One .java file per test case, with FIXED sequential names:
#   scripts/TC_001.java, TC_002.java, …
#
# The filename is determined by a run-scoped counter, NOT by the
# LLM-generated TC ID.  This guarantees the same files are
# overwritten on every re-run regardless of how the model names
# the test cases.
#
# reset_scripts_session() MUST be called once before the pipeline
# starts.  It deletes all existing TC_*.java files so a 5-TC run
# always produces exactly TC_001 … TC_005 – never more.
# ─────────────────────────────────────────────────────────────────

SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts")

# Run-scoped counter and id→filename mapping (reset each run)
_tc_counter: int = 0
_tc_file_map: dict[str, str] = {}   # e.g. {"TC01": "TC_001.java"}


def reset_scripts_session() -> None:
    """
    Call once at the very start of each run (before Phase 1).
    - Deletes ALL TC_*.java files left over from previous runs.
    - Resets the sequential counter and mapping to zero.
    So no matter how many times you run, the scripts/ folder will
    only ever contain exactly as many files as the current run produces.
    """
    global _tc_counter, _tc_file_map
    _tc_counter = 0
    _tc_file_map = {}
    os.makedirs(SCRIPTS_DIR, exist_ok=True)
    removed = 0
    for fname in os.listdir(SCRIPTS_DIR):
        if fname.endswith(".java"):
            try:
                os.remove(os.path.join(SCRIPTS_DIR, fname))
                removed += 1
            except OSError:
                pass
    print(f"[SCRIPTS] Session reset – removed {removed} old file(s). Counter reset to 0.")


def save_selenium_script(test_case_id: str, script_content: str) -> str:
    """
    Save a Java Selenium script to a fixed sequential filename in scripts/.

    The filename is TC_001.java, TC_002.java … driven by an internal
    counter so the same files are ALWAYS overwritten on re-runs,
    regardless of how the LLM names the test case IDs.

    Parameters
    ----------
    test_case_id   : LLM-assigned ID (e.g. "TC01", "TC_LOGIN_001")
    script_content : full Java source code as a string
    """
    global _tc_counter, _tc_file_map
    print(f"[TOOL TRACE] save_selenium_script called for '{test_case_id}'")
    os.makedirs(SCRIPTS_DIR, exist_ok=True)

    _tc_counter += 1
    fixed_name = f"TC_{_tc_counter:03d}.java"
    file_path = os.path.join(SCRIPTS_DIR, fixed_name)
    _tc_file_map[test_case_id.strip()] = fixed_name

    header = (
        f"// Test Case : {test_case_id}\n"
        f"// File      : {fixed_name}\n"
        f"// Generated : {__import__('datetime').datetime.now():%Y-%m-%d %H:%M:%S}\n\n"
    )

    with open(file_path, "w", encoding="utf-8") as fh:
        fh.write(header)
        fh.write(script_content.strip())
        fh.write("\n")

    return f"SAVED: {file_path}"


def _structural_validate(file_path: str, label: str) -> str:
    """Structural check when javac is not on the PATH."""
    with open(file_path, encoding="utf-8") as fh:
        content = fh.read()

    issues: list[str] = []
    if "import org.openqa.selenium" not in content:
        issues.append("Missing Selenium import  →  import org.openqa.selenium.*")
    if "WebDriver" not in content:
        issues.append("Missing WebDriver declaration")
    if "public class" not in content:
        issues.append("Missing public class declaration")
    if "@Test" not in content:
        issues.append("Missing @Test annotation")
    if "@Before" not in content and "setUp" not in content:
        issues.append("Missing @Before / setUp() method")
    if "@After" not in content and "tearDown" not in content:
        issues.append("Missing @After / tearDown() method")
    if content.count("{") != content.count("}"):
        issues.append("Unbalanced braces – likely malformed Java")

    if issues:
        return (
            f"STRUCTURAL_FAIL [{label}]:\n"
            + "\n".join(f"  - {i}" for i in issues)
        )
    return f"STRUCTURAL_OK: {label} passed structural validation (javac not available)."


def validate_selenium_script(test_case_id: str) -> str:
    """
    Validate the saved script for the given test case ID.

    Looks up the fixed filename from the run-scoped mapping, then
    attempts javac compilation; falls back to structural analysis
    when javac is not on the PATH.

    Parameters
    ----------
    test_case_id : LLM-assigned ID used when save_selenium_script was called
    """
    print(f"[TOOL TRACE] validate_selenium_script called for '{test_case_id}'")
    tc_id = test_case_id.strip()

    # Resolve filename: use mapping or scan files for a matching header
    fixed_name = _tc_file_map.get(tc_id)
    if not fixed_name:
        # Fallback: search saved files for one that mentions this TC ID
        for fname in sorted(os.listdir(SCRIPTS_DIR)):
            if not fname.endswith(".java"):
                continue
            fpath = os.path.join(SCRIPTS_DIR, fname)
            with open(fpath, encoding="utf-8") as fh:
                if tc_id in fh.read():
                    fixed_name = fname
                    break

    if not fixed_name:
        return f"ERROR: No saved script found for '{tc_id}' in {SCRIPTS_DIR}"

    file_path = os.path.join(SCRIPTS_DIR, fixed_name)
    if not os.path.exists(file_path):
        return f"ERROR: Script file not found → {file_path}"

    label = f"{tc_id} ({fixed_name})"

    # Attempt real compilation first
    try:
        result = subprocess.run(
            ["javac", file_path],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode == 0:
            return f"COMPILE_SUCCESS: {label} compiled without errors."
        return (
            f"COMPILE_FAIL [{label}]:\n"
            + (result.stderr or result.stdout).strip()
        )
    except FileNotFoundError:
        return _structural_validate(file_path, label)
    except subprocess.TimeoutExpired:
        return f"TIMEOUT: compilation of {label} exceeded 30 s."
