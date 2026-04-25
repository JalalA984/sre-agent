"""LangGraph SRE agent.

Wires the reasoning LLM (Qwen 2.5 7B via Ollama) to local tools (in tools.py)
and to the Slack MCP server discovered at runtime via langchain-mcp-adapters.
The graph is a ReAct-style loop: the assistant decides whether to call a tool;
if it does, the tool runs and control returns to the assistant for another turn.
"""

import asyncio
import os
import sys
import time
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from tools import analyze_stack_trace, get_logs_by_severity, get_recent_logs

load_dotenv()

# On Windows, Python's subprocess resolves `npx` to `npx.cmd`; without the
# `.cmd` suffix the MCP stdio client fails to spawn the server.
NPX = "npx.cmd" if sys.platform == "win32" else "npx"

LOCAL_TOOLS = [get_recent_logs, get_logs_by_severity, analyze_stack_trace]

SYSTEM_PROMPT = """You are an SRE (Site Reliability Engineering) assistant.
You have tools for querying a parsed server-log store, analyzing errors, and
posting incident alerts to Slack:

- `get_recent_logs(time_window_mins)`: logs from the most recent N minutes of the dataset.
- `get_logs_by_severity(severity, limit)`: logs matching a severity level
  (INFO, WARNING, ERROR, FATAL, SEVERE, FAILURE).
- `analyze_stack_trace(error_logs)`: hypothesize a root cause for a batch of error logs.
  Returns a dict with `RootCauseHypothesis`, `RecommendedFix`, `AffectedNodes`,
  and `SlackBody` (a pre-formatted message body ready to send to Slack).
  Pass 5-20 log entries at a time; do NOT pass hundreds.
- `slack_post_message(channel_id, text)`: post a message to a Slack channel via
  the Slack MCP server. Use this to send incident alerts to the channel
  the user specifies.

Always call a tool before making claims about log contents: never guess.

Routing rules:
- For general recent activity: call `get_recent_logs`.
- For a specific severity: call `get_logs_by_severity`.
- For root-cause analysis only (no alert): chain
  `get_logs_by_severity` → `analyze_stack_trace`, then summarize the result.
- For an incident report (analyze AND alert the team): chain
  `get_logs_by_severity` → `analyze_stack_trace` → `slack_post_message`,
  where `slack_post_message`'s `text` argument is exactly the `SlackBody`
  field returned by `analyze_stack_trace`. Use the channel_id from the
  user's prompt.

Do not stop early. Each step's output is the next step's input. Do not
fabricate log entries; only pass rows returned by the previous tool call
into `analyze_stack_trace`.
"""


class AgentState(TypedDict):
    # add_messages appends instead of overwriting, so each turn extends the history.
    messages: Annotated[list[AnyMessage], add_messages]


async def setup_tools() -> list:
    """Spawn the Slack MCP server, discover its tools, and combine with local tools.

    MCP discovery is async (subprocess spawn + protocol handshake), which is
    why this: and `build_graph()` and `main()`: must all be async.
    """
    client = MultiServerMCPClient(
        {
            "slack": {
                "command": NPX,
                "args": ["-y", "@modelcontextprotocol/server-slack"],
                "transport": "stdio",
                "env": {
                    "SLACK_BOT_TOKEN": os.environ["SLACK_BOT_TOKEN"],
                    "SLACK_TEAM_ID": os.environ["SLACK_TEAM_ID"],
                },
            }
        }
    )
    mcp_tools = await client.get_tools()
    return [*LOCAL_TOOLS, *mcp_tools]


async def build_graph():
    """Discover tools, bind them to the LLM, and assemble the ReAct graph."""
    tools = await setup_tools()
    # num_ctx=16384 (vs Ollama's 4096 default): 11 tools + a 10-log ToolMessage
    # already pushes ~4600 tokens before the model generates anything; truncation
    # at 4096 causes silent failures (lost system prompt, garbled tool calls).
    llm_with_tools = ChatOllama(
        model="qwen2.5:7b",
        temperature=0,
        num_ctx=16384,
    ).bind_tools(tools)

    def assistant(state: AgentState) -> dict:
        """LLM node: prepends the system prompt and calls the tool-bound model.

        Defined as a closure inside `build_graph()` so it captures
        `llm_with_tools`, which depends on the runtime-discovered MCP tools
        and therefore can't exist at import time.
        """
        msgs = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        return {"messages": [llm_with_tools.invoke(msgs)]}

    graph = StateGraph(AgentState)
    graph.add_node("assistant", assistant)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "assistant")
    # tools_condition routes to "tools" when the LLM emits a tool call, else to END.
    graph.add_conditional_edges("assistant", tools_condition)
    graph.add_edge("tools", "assistant")
    return graph.compile()


async def main():
    """Run a single end-to-end incident-report chain and stream output per node.

    The test prompt names each tool explicitly in order. This is belt-and-suspenders
    on top of the system prompt's routing rules: with smaller reasoning models or
    larger toolsets, an explicit step-numbered prompt is dramatically more reliable
    than relying on the LLM to discover the chain from instructions alone.
    """
    app = await build_graph()
    channel_id = os.environ["SLACK_CHANNEL_ID"]
    prompt = (
        "Investigate the most recent FATAL errors and post an incident alert to Slack. "
        "Step 1: call get_logs_by_severity with severity='FATAL' and limit=5. "
        "Step 2: pass those logs to analyze_stack_trace as the error_logs argument. "
        f"Step 3: call slack_post_message with channel_id='{channel_id}' "
        "and text set to the SlackBody field from step 2's result."
    )
    async for state in app.astream(
        {"messages": [HumanMessage(content=prompt)]},
        stream_mode="values",
    ):
        state["messages"][-1].pretty_print()


if __name__ == "__main__":
    start = time.perf_counter()
    asyncio.run(main())
    elapsed = time.perf_counter() - start
    print(f"\nTotal chain time: {elapsed:.1f}s ({elapsed / 60:.1f} min)")
