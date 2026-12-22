"""Free-tier LangGraph agent with deterministic shipment weather lookups."""

import os
import sys
import time
import uuid
from collections import deque
from pathlib import Path
from threading import Lock
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from groq import RateLimitError
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
load_dotenv(project_root / ".env")

from src.agent_tools import query_telemetry_db, fetch_corridor_conditions, search_compliance_sop


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


MAX_OUTPUT_TOKENS = 384
OUTPUT_TOKENS_PER_MINUTE = 950

llm = ChatGroq(
    model=os.environ["GROQ_MODEL"],
    api_key=os.environ["GROQ_API_KEY"],
    temperature=0,
    max_tokens=MAX_OUTPUT_TOKENS,
    max_retries=0,
)

# Shipment weather is retrieved inside query_telemetry_db, not from
# LLM-generated coordinates. The standalone weather function remains
# available for manual use, but is not exposed to this shipment agent.
fde_tools = [query_telemetry_db, search_compliance_sop]
llm_with_tools = llm.bind_tools(fde_tools)

request_history = deque()
rate_lock = Lock()


def reserve_token_budget():
    """Conservatively reserve each request's maximum completion budget."""
    while True:
        with rate_lock:
            now = time.monotonic()
            while request_history and now - request_history[0][0] >= 60:
                request_history.popleft()
            used = sum(tokens for _, tokens in request_history)
            if used + MAX_OUTPUT_TOKENS <= OUTPUT_TOKENS_PER_MINUTE:
                request_history.append((now, MAX_OUTPUT_TOKENS))
                return
            wait = max(1, 60 - (now - request_history[0][0]))
        print(f"Free-tier token limit: waiting {wait:.1f} seconds...")
        time.sleep(wait)


def invoke_llm(messages):
    reserve_token_budget()
    try:
        return llm_with_tools.invoke(messages)
    except RateLimitError:
        print("Groq rate limit reached. Waiting 60 seconds...")
        time.sleep(60)
        reserve_token_budget()
        return llm_with_tools.invoke(messages)


prompt_path = project_root / "src" / "prompts" / "system_prompt.txt"
original_prompt = prompt_path.read_text(encoding="utf-8")
system_prompt = SystemMessage(content=original_prompt + """

MANDATORY RULES (override conflicting earlier formatting or instructions):
- Answer the latest user request. Return concise answers, ideally under
  120 words. Simple requests need no executive report or action plan.
- Use one complete PostgreSQL SELECT on fde_views.vw_active_fleet.
  Select only necessary columns; use LIMIT instead of TOP.
- Never invent data. Correct failed SQL instead of repeating it.
- The database records are historical telemetry. Do not call them live
  or active shipments. Present dates and temperatures as recorded.
- For shipment weather, call query_telemetry_db with include_weather=true
  and select latitude and longitude. Weather belongs to each individual
  returned record. Do not copy weather between records. Never invent GPS.
- For other shipment questions keep include_weather=false.
- Current weather cannot explain historical sensor readings. Do not infer
  equipment failures, spoilage, cargo type, or ETA from insufficient evidence.
- Fetch relevant SOP text before giving policy thresholds or citations.
  Cite only actual text and source filenames returned by search_compliance_sop.
- If cargo type is unknown, make fresh-perishable threshold comparisons
  conditional. An out-of-range temperature is not necessarily the same
  as the SOP's above-4-degree critical breach.
- If a tool reports missing data, state that limitation rather than guessing.
- Standalone weather-only lookup is not available in this shipment agent;
  do not fabricate standalone weather.
- Use short, complete tool calls to conserve the free-tier token budget.

Example for Los Angeles:
SELECT timestamp, latitude, longitude, current_temperature_c
FROM fde_views.vw_active_fleet
WHERE latitude BETWEEN 33.0 AND 34.5
AND longitude BETWEEN -119.0 AND -117.0
LIMIT 3;
""")


def reasoning_node(state: AgentState):
    messages = state["messages"]
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [system_prompt] + messages

    try:
        response = invoke_llm(messages)
    except RateLimitError:
        return {"messages": [AIMessage(content=(
            "Groq free-tier usage limit reached. Please try again later."
        ))]}

    previous_calls = []
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            break
        previous_calls.extend(getattr(msg, "tool_calls", []))

    for call in getattr(response, "tool_calls", []):
        if any(
            call["name"] == previous["name"] and call["args"] == previous["args"]
            for previous in previous_calls
        ):
            return {"messages": [AIMessage(content=(
                "I stopped because the same tool call was repeated. "
                "Please retry with a simpler question."
            ))]}

    return {"messages": [response]}


graph_builder = StateGraph(AgentState)
graph_builder.add_node("reasoner", reasoning_node)
graph_builder.add_node("tools", ToolNode(fde_tools))
graph_builder.add_edge(START, "reasoner")
graph_builder.add_conditional_edges("reasoner", tools_condition)
graph_builder.add_edge("tools", "reasoner")

fde_agent = graph_builder.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    print("FDE Cold Chain AI Agent is online!")
    print(f"Model: {os.environ['GROQ_MODEL']}")
    print("Mode: Free-tier optimized")
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 10}

    while True:
        question = input("\nDispatcher > ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue
        if question.lower() == "reset":
            config["configurable"]["thread_id"] = str(uuid.uuid4())
            print("Conversation reset.")
            continue

        try:
            for event in fde_agent.stream(
                {"messages": [HumanMessage(content=question)]},
                config=config,
                stream_mode="updates",
            ):
                for node_name, node_state in event.items():
                    for msg in node_state.get("messages", []):
                        if node_name == "tools":
                            print(f"\nTool: {msg.name}\n{msg.content}")
                        elif node_name == "reasoner":
                            if getattr(msg, "tool_calls", None):
                                for call in msg.tool_calls:
                                    print(f"\nCalling: {call['name']}\n{call['args']}")
                            elif msg.content:
                                print(f"\nAI Agent: {msg.content}")
        except Exception as error:
            print(f"Agent Error: {type(error).__name__}")
            print("Conversation reset after error. Please retry.")
            config["configurable"]["thread_id"] = str(uuid.uuid4())