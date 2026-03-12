import asyncio
import os
from dotenv import load_dotenv
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.base import TaskResult
from autogen_agentchat.messages import (
    TextMessage,
    ToolCallExecutionEvent,
    ToolCallRequestEvent,
)
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import TextMentionTermination
from autogen_ext.models.openai import AzureOpenAIChatCompletionClient
from autogen_core.models import ModelInfo
from autogen_core.tools import FunctionTool
from tools import (
    requirement_parser,
    formatter,
    kg_load_jira_stories,
    kg_map_requirement,
    kg_map_testcases,
    kg_query_memory,
    kg_graph_summary,
    kg_export_graph,
    save_selenium_script,
    validate_selenium_script,
    reset_scripts_session,
)

# Load environment variables
load_dotenv()


def _required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value.strip()


azure_endpoint = _required_env("AZURE_OPENAI_ENDPOINT").rstrip("/") + "/"
api_version = _required_env("AZURE_OPENAI_API_VERSION")
deployment_name = _required_env("AZURE_OPENAI_DEPLOYMENT")
api_key = _required_env("AZURE_OPENAI_API_KEY")
model_name = os.getenv("AZURE_OPENAI_MODEL", deployment_name).strip()

print("ENDPOINT:", azure_endpoint)
print("DEPLOYMENT:", deployment_name)

model_client = AzureOpenAIChatCompletionClient(
    azure_endpoint=azure_endpoint,
    api_version=api_version,
    azure_deployment=deployment_name,
    api_key=api_key,
    model=model_name,
    model_info=ModelInfo(
        vision=False,
        function_calling=True,
        json_output=True,
        family="gpt-4o",
        structured_output=True,
    ),
)

# ─────────────────────────────────────────────────────────────────
# AGENT 1 – Knowledge Graph Agent
#   Responsibility:
#     • Load Jira stories from jira_stories.csv into the in-memory graph
#     • Query concept memory to find related Jira stories
#     • Map the incoming requirement to the graph
#     • Emit a rich context block so the next agent can use it
# ─────────────────────────────────────────────────────────────────
kg_agent = AssistantAgent(
    name="Knowledge_Graph_Agent",
    model_client=model_client,
    tools=[
        FunctionTool(
            kg_load_jira_stories,
            description="Load Jira stories from jira_stories.csv into the in-memory knowledge graph.",
        ),
        FunctionTool(
            kg_map_requirement,
            description="Add the requirement text as a node in the knowledge graph and link it to related Jira stories.",
        ),
        FunctionTool(
            kg_query_memory,
            description="Search concept memory for nodes (stories, requirements, test cases) related to a query string.",
        ),
        FunctionTool(
            kg_graph_summary,
            description="Return a summary of the current knowledge graph (node/edge counts and session log).",
        ),
    ],
    system_message="""
You are a Knowledge Graph Agent responsible for Jira story mapping and concept memory.

Follow these steps IN ORDER:
1. Call kg_load_jira_stories with csv_path="jira_stories.csv" to load all Jira stories.
2. Call kg_query_memory with the raw requirement text to find related stories already in memory.
3. Call kg_map_requirement with the raw requirement text to add it to the knowledge graph and discover linked Jira stories.
4. Call kg_graph_summary to get the current graph state.

After all tool calls, output a structured KNOWLEDGE GRAPH CONTEXT block like this:

=== KNOWLEDGE GRAPH CONTEXT ===
Requirement mapped as: <REQ-ID>
Related Jira Stories:
  - <STORY_ID>: <title> | Epic: <epic> | Priority: <priority> | Status: <status> | Sprint: <sprint>
  (repeat for each story)
Graph Summary:
  <paste the graph summary output here>
================================

End your response with exactly: KG_DONE
""",
)

# ─────────────────────────────────────────────────────────────────
# AGENT 2 – Requirement Analyst
#   Responsibility: parse the raw requirement using the tool and
#   pass the structured analysis (enriched with KG context) to
#   the next agent.
# ─────────────────────────────────────────────────────────────────
analyst_agent = AssistantAgent(
    name="Requirement_Analyst",
    model_client=model_client,
    tools=[
        FunctionTool(
            requirement_parser,
            description="Parses raw requirement text into a structured requirement analysis block.",
        )
    ],
    system_message="""
You are a Requirement Analyst.

The Knowledge_Graph_Agent has already provided a KNOWLEDGE GRAPH CONTEXT block in the conversation,
showing which Jira stories are related to this requirement and what graph mappings exist.

Steps:
1. Call the requirement_parser tool with the exact raw requirement text.
2. After the tool responds, output the full parsed result clearly.
3. Also mention which Jira stories from the KG context are most relevant to this requirement.

Do NOT generate test cases yourself.
End your response with exactly: ANALYST_DONE
""",
)

# ─────────────────────────────────────────────────────────────────
# AGENT 3 – Test Case Writer
#   Responsibility: read the parsed requirement from the chat
#   history and generate at least 5 meaningful test cases.
# ─────────────────────────────────────────────────────────────────
test_writer_agent = AssistantAgent(
    name="Test_Case_Writer",
    model_client=model_client,
    tools=[],
    system_message="""
You are a Test Case Writer.
Read the parsed requirement analysis provided by Requirement_Analyst earlier in the conversation.
Based on that, generate EXACTLY 3 to 5 detailed test cases covering:
  - Happy / positive path scenario
  - Negative scenarios (wrong or invalid inputs)
  - Boundary / validation scenario

Generate EXACTLY 3 to 5 test cases – no more, no less.

Format every test case strictly as:
  Test Case ID: <ID>
  Title: <short title>
  Preconditions: <what must be true before the test>
  Steps:
    1. <step>
    2. <step>
    ...
  Expected Result: <what should happen>

Output all test cases clearly and end your response with exactly: WRITER_DONE
""",
)

# ─────────────────────────────────────────────────────────────────
# AGENT 4 – Java Selenium Script Generator
#   Responsibility: for every test case produced by Test_Case_Writer,
#   write a complete Java Selenium (JUnit 4) script and persist it to
#   the scripts/ directory.  Files are overwritten on each run.
# ─────────────────────────────────────────────────────────────────
script_generator_agent = AssistantAgent(
    name="Script_Generator_Agent",
    model_client=model_client,
    tools=[
        FunctionTool(
            save_selenium_script,
            description=(
                "Save a Java Selenium script to scripts/TC_001.java, TC_002.java … "
                "(fixed sequential filename, overwritten on every re-run). "
                "Parameters: test_case_id (str), script_content (str)."
            ),
        )
    ],
    system_message="""
You are a Java Selenium Automation Engineer.

You will receive a set of 3-5 test cases.  For EACH test case you must:
  1. Write a complete, self-contained Java Selenium script using JUnit 4.
  2. Call save_selenium_script with:
       - test_case_id  : the Test Case ID (e.g. "TC_LOGIN_001")
       - script_content: the full Java source code as a plain string

Scaffold every script like this:
  - Package declaration  (optional)
  - Imports: org.openqa.selenium.*, org.openqa.selenium.chrome.ChromeDriver,
             org.openqa.selenium.By, org.junit.Test, org.junit.Before, org.junit.After,
             static org.junit.Assert.*
  - Public class named after the TC ID (e.g. TC_LOGIN_001Test)
  - @Before setUp()     → instantiate ChromeDriver, maximise window, navigate to app URL
  - @Test  testXxx()    → implement the steps and assertions from the test case
  - @After tearDown()   → driver.quit()

Replace placeholder URLs / selectors with meaningful but realistic values.
Do NOT wrap the Java code in markdown fences when passing it to save_selenium_script.

After saving ALL scripts end your response with exactly: SCRIPTS_GENERATED
""",
)

# ─────────────────────────────────────────────────────────────────
# AGENT 5 – Script Validator
#   Responsibility: validate every saved script.  If any fail,
#   feed back the errors to Script_Generator_Agent for a fix.
#   Only emits SCRIPTS_VALIDATED when every script passes.
# ─────────────────────────────────────────────────────────────────
script_validator_agent = AssistantAgent(
    name="Script_Validator_Agent",
    model_client=model_client,
    tools=[
        FunctionTool(
            validate_selenium_script,
            description=(
                "Validate a saved Java Selenium script by test_case_id. "
                "Returns COMPILE_SUCCESS / STRUCTURAL_OK on pass, or error details on fail."
            ),
        )
    ],
    system_message="""
You are a Script Validation Agent.

Your job:
  1. Identify all Test Case IDs that were processed by Script_Generator_Agent in this
     conversation (look for lines like "SAVED: ...<ID>.java").
  2. Call validate_selenium_script once for EACH test case ID.
  3. Collect results.

Decision:
  - If EVERY script returned COMPILE_SUCCESS or STRUCTURAL_OK:
      Print a brief summary table and end with exactly: SCRIPTS_VALIDATED

  - If ANY script has COMPILE_FAIL or STRUCTURAL_FAIL:
      DO NOT output SCRIPTS_VALIDATED.
      Instead output a clear error report in this format:

      VALIDATION_FAILED
      The following scripts need to be fixed:
      <TC_ID>: <error details>
      ...
      Please regenerate the failing scripts with the issues corrected.

      This will trigger Script_Generator_Agent to produce corrected scripts.
""",
)

# ─────────────────────────────────────────────────────────────────
# AGENT 6 – Formatter + Graph Finaliser
#   Responsibility: collect parsed requirement + test cases from
#   the chat history, call formatter tool, then persist everything
#   into the knowledge graph and export a snapshot.
# ─────────────────────────────────────────────────────────────────
formatter_agent = AssistantAgent(
    name="Formatter_Agent",
    model_client=model_client,
    tools=[
        FunctionTool(
            formatter,
            description="Combines parsed requirement and test cases into the final structured output.",
        ),
        FunctionTool(
            kg_map_testcases,
            description=(
                "Add the generated test case block to the knowledge graph and link it "
                "to the requirement node (e.g. 'REQ-001')."
            ),
        ),
        FunctionTool(
            kg_export_graph,
            description="Persist the knowledge graph and concept memory to JSON files.",
        ),
    ],
    system_message="""
You are a Formatter Agent and Knowledge Graph Finaliser.

Step 1 – Format output:
  Look back through the conversation and identify:
    - parsed_requirement : the full structured requirement analysis from Requirement_Analyst
    - test_case          : the full test case block from Test_Case_Writer
  Call the formatter tool with those two values.

Step 2 – Update the knowledge graph:
  Call kg_map_testcases with:
    - test_case_block = the full test case text from Test_Case_Writer
    - req_id          = "REQ-001"   (the requirement node ID assigned by Knowledge_Graph_Agent)

Step 3 – Export:
  Call kg_export_graph with output_path="graph_snapshot.json" to save the final graph.

Print the formatter result as your final response, followed by a brief line confirming
the graph was updated and exported.
End with exactly: TERMINATE
""",
)

# ─────────────────────────────────────────────────────────────────
# PHASE 1 TEAM  ─  Knowledge Graph + Analysis + Test Cases
#   KG_Agent → Analyst → Test_Case_Writer
#   Stops when Test_Case_Writer emits WRITER_DONE
# ─────────────────────────────────────────────────────────────────
phase1_team = RoundRobinGroupChat(
    participants=[kg_agent, analyst_agent, test_writer_agent],
    termination_condition=TextMentionTermination("WRITER_DONE"),
    max_turns=6,
)

# ─────────────────────────────────────────────────────────────────
# PHASE 2 TEAM  ─  Script Generation + Validation (with retry)
#   Script_Generator_Agent → Script_Validator_Agent
#   Stops when validator emits SCRIPTS_VALIDATED.
#   If validation fails, generator re-runs automatically (up to 4 retries).
# ─────────────────────────────────────────────────────────────────
script_team = RoundRobinGroupChat(
    participants=[script_generator_agent, script_validator_agent],
    termination_condition=TextMentionTermination("SCRIPTS_VALIDATED"),
    max_turns=10,  # 5 generator + 5 validator turns = up to 5 retry cycles
)

# ─────────────────────────────────────────────────────────────────
# PHASE 3 TEAM  ─  Formatter + Graph Export
#   Single-agent team; stops at TERMINATE
# ─────────────────────────────────────────────────────────────────
formatter_team = RoundRobinGroupChat(
    participants=[formatter_agent],
    termination_condition=TextMentionTermination("TERMINATE"),
    max_turns=2,
)


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

def _print_event(event) -> None:
    """Unified pretty-printer for all autogen-agentchat event types."""
    if isinstance(event, ToolCallRequestEvent):
        print(f"[TOOL REQUEST] {event.content}\n")
    elif isinstance(event, ToolCallExecutionEvent):
        print(f"[TOOL RESULT] {event.content}\n")
    elif isinstance(event, TextMessage):
        sep = "═" * 60
        print(f"\n{sep}")
        print(f"  AGENT: {event.source.upper()}")
        print(sep)
        print(event.content)


def _last_message_from(result: TaskResult, source_name: str) -> str:
    """Extract the last text message from the named agent in a TaskResult."""
    for msg in reversed(result.messages):
        if hasattr(msg, "source") and msg.source == source_name and hasattr(msg, "content"):
            return msg.content
    return ""



# Entry point


async def main():
    user_input = "User should be able to login with valid credentials."
    try:
        print("\n" + "=" * 65)
        print(" MULTI-AGENT PIPELINE")
        print(" Phase 1 : KG Agent → Analyst → Test Case Writer")
        print(" Phase 2 : Script Generator → Script Validator  (with retry)")
        print(" Phase 3 : Formatter + Graph Export")
        print("=" * 65)
        print(f"\n[USER INPUT] {user_input}\n")

        # Reset scripts session: removes old per-TC files, clears combined file
        reset_scripts_session()

        # ── PHASE 1 ──────────────────────────────────────────────
        print("\n" + "─" * 65)
        print(" PHASE 1  ▸  Knowledge Graph  +  Analysis  +  Test Cases")
        print("─" * 65)
        phase1_result: TaskResult | None = None
        async for event in phase1_team.run_stream(task=user_input):
            _print_event(event)
            if isinstance(event, TaskResult):
                phase1_result = event

        # Extract artefacts from phase 1
        parsed_req   = _last_message_from(phase1_result, "Requirement_Analyst")
        test_cases   = _last_message_from(phase1_result, "Test_Case_Writer")
        kg_context   = _last_message_from(phase1_result, "Knowledge_Graph_Agent")

        print("\n[PHASE 1 COMPLETE] Test cases extracted.")

        # ── PHASE 2 ──────────────────────────────────────────────
        print("\n" + "─" * 65)
        print(" PHASE 2  ▸  Script Generator  +  Script Validator")
        print("─" * 65)
        script_task = (
            "Generate and validate Java Selenium scripts for the following "
            "test cases.  Save each script using save_selenium_script before "
            "the validator runs.\n\n"
            f"{test_cases}"
        )
        phase2_result: TaskResult | None = None
        async for event in script_team.run_stream(task=script_task):
            _print_event(event)
            if isinstance(event, TaskResult):
                phase2_result = event

        print("\n[PHASE 2 COMPLETE] Scripts generated and validated.")
        print(f"  Script files: scripts/TC_001.java, TC_002.java … (overwritten each run)")

        # ── PHASE 3 ──────────────────────────────────────────────
        print("\n" + "─" * 65)
        print(" PHASE 3  ▸  Formatter  +  Knowledge Graph Export")
        print("─" * 65)
        formatter_task = (
            f"Requirement (raw): {user_input}\n\n"
            f"Parsed Requirement:\n{parsed_req}\n\n"
            f"Test Cases:\n{test_cases}\n\n"
            "Scripts have been generated and saved to the scripts/ directory.\n"
            "Please format the final output, update the knowledge graph, and export it."
        )
        async for event in formatter_team.run_stream(task=formatter_task):
            _print_event(event)
            if isinstance(event, TaskResult):
                print("\n\n" + "=" * 65)
                print(" FINAL OUTPUT")
                print("=" * 65)
                final = _last_message_from(event, "Formatter_Agent")
                if final:
                    print(final)

        # ── Final graph summary ───────────────────────────────────
        from knowledge_graph import get_graph_summary
        print("\n\n" + "=" * 65)
        print(" KNOWLEDGE GRAPH FINAL STATE")
        print("=" * 65)
        print(get_graph_summary())
        print("\nGraph snapshot  → graph_snapshot.json")
        print("Concept memory  → graph_snapshot.memory.json")
        print("Selenium scripts → scripts/TC_001.java, TC_002.java … (overwritten each run)")

    except Exception as error:
        message = str(error)
        if "404" in message or "Resource not found" in message:
            raise RuntimeError(
                "Azure returned 404 Resource not found. Verify AZURE_OPENAI_ENDPOINT, "
                "AZURE_OPENAI_DEPLOYMENT, and AZURE_OPENAI_API_VERSION match an existing "
                "chat model deployment in your Azure OpenAI resource."
            ) from error
        raise


if __name__ == "__main__":
    asyncio.run(main())
