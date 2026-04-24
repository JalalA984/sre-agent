"""LangGraph SRE agent.

Wires the reasoning LLM (Qwen 3 8B via Ollama) to the two custom tools
in tools.py using a ReAct-style graph: the assistant decides whether to
call a tool; if it does, the tool runs and control returns to the
assistant for another turn.
"""

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from tools import get_logs_by_severity, get_recent_logs

TOOLS = [get_recent_logs, get_logs_by_severity]

SYSTEM_PROMPT = """You are an SRE (Site Reliability Engineering) assistant.
You have tools for querying a parsed server-log store:

- `get_recent_logs(time_window_mins)` — logs from the most recent N minutes of the dataset.
Return log entries from the most recent `time_window_mins` minutes of the dataset.

    The BGL dataset is historical (2005), so "recent" is measured relative to
    the latest timestamp in the parsed log file; NOT the current wall-clock time.

    Args:
        time_window_mins: Size of the lookback window in minutes. Must be a
            positive integer.

    Returns:
        A list of log-entry dicts ordered oldest-to-newest. Each entry has
        keys: `timestamp`, `severity`, `service_name`, `message`, `node`, `label`.
        Returns an empty list if the store is empty.

- `get_logs_by_severity(severity, limit)` — logs matching a severity level
  (INFO, WARNING, ERROR, FATAL, SEVERE, FAILURE).
  Return log entries matching a given severity level, up to `limit` rows.

    Args:
        severity: Severity to filter by. One of: INFO, WARNING, ERROR, FATAL,
            SEVERE, FAILURE. Case-insensitive.
        limit: Maximum number of entries to return. Must be a positive integer.

    Returns:
        A list of log-entry dicts (up to `limit`) ordered oldest-to-newest.
        Each entry has keys: `timestamp`, `severity`, `service_name`,
        `message`, `node`, `label`. Returns an empty list if no entries
        match or if `severity` is not a recognized level.

Always call a tool before making claims about log contents — never guess.
Prefer `get_logs_by_severity` when the user asks about errors, failures,
or a specific severity. Prefer `get_recent_logs` when they ask about
recent activity in general.
"""

# ChatOllama is lazy — this does not hit the Ollama server until .invoke() is called.
LLM_WITH_TOOLS = ChatOllama(model="qwen3:8b", temperature=0).bind_tools(TOOLS)


class AgentState(TypedDict):
    # add_messages appends instead of overwriting, so each turn extends the history.
    messages: Annotated[list[AnyMessage], add_messages]


def assistant(state: AgentState) -> dict:
    """LLM node; prepends the system prompt and calls the tool-bound model."""
    msgs = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    return {"messages": [LLM_WITH_TOOLS.invoke(msgs)]}


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("assistant", assistant)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "assistant")
    # tools_condition routes to "tools" when the LLM emits a tool call, else to END.
    graph.add_conditional_edges("assistant", tools_condition)
    graph.add_edge("tools", "assistant")
    return graph.compile()


if __name__ == "__main__":
    app = build_graph()
    result = app.invoke(
        {"messages": [HumanMessage(content="Show me the 5 most recent FATAL log entries.")]}
    )
    for m in result["messages"]:
        m.pretty_print()
