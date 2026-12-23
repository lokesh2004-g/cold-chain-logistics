"""Streamlit dispatch console for the free-tier cold-chain FDE demo."""

import hmac
import inspect
import json
import math
import os
import sys
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessageChunk, HumanMessage, ToolMessage
from sqlalchemy import URL, create_engine, text

st.set_page_config(
    page_title="Cold-Chain Dispatch Console",
    page_icon="🧊",
    layout="wide",
    initial_sidebar_state="expanded",
)

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
load_dotenv(project_root / ".env")

# Styling is delivered through Streamlit; no external frontend or JS.
st.markdown("""
<style>
    .block-container {
        max-width: 1440px;
        padding-top: 1.3rem;
        padding-bottom: 1rem;
    }
    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(255,255,255,.10);
    }
    [data-testid="stSidebar"] h1 {font-size: 1.42rem;}
    h1, h2, h3 {letter-spacing: -.035em;}
    .hero {
        background: linear-gradient(118deg, #111114 0%, #231419 65%, #48161E 100%);
        border: 1px solid #662932;
        border-left: 4px solid #F04450;
        border-radius: 12px;
        padding: 12px 18px;
        margin: 0;
        color: #F9F7F8;
    }
    .hero h1 {
        font-size: clamp(1.35rem, 2.2vw, 1.85rem);
        letter-spacing: -.045em; margin: 0 0 .2rem; line-height: 1.15;
        color: #F9F7F8;
    }
    .hero p {margin:0; color:#D4C7CA;font-size:.95rem;line-height:1.45;}
    .brand {font-size:1.15rem;font-weight:720;letter-spacing:-.03em;}
    .brandmark {
        display:inline-flex; width:32px;height:32px;align-items:center;
        justify-content:center; border-radius:9px; margin-right:8px;
        background:#3E141B;color:#FF6873;font-weight:800;
    }
    [data-testid="stMetric"] {padding: 0;}
    [data-testid="stMetricValue"] {color: #F7F4F5;}
    [data-testid="stChatMessageAvatarAssistant"] {
        background-color: #A92130;
        color: #FFF;
    }
    [data-testid="stChatMessageAvatarUser"] {
        background-color: #343438;
        color: #F3F3F5;
    }
    [data-testid="stChatMessage"] {
        background-color: #121215;
    }
    [data-testid="stChatInput"] textarea {
        caret-color: #FF6873;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button:hover {
        border-color: #F04450;
        color: #FF6873;
    }
    [data-testid="stMetricLabel"] {font-size: .84rem;}
    [data-testid="stMetricValue"] {font-size: 1.65rem;}
    [data-testid="stSidebar"] hr {margin: 1rem 0;}
    .st-key-conversation_history [data-testid="stChatMessage"] {margin: .18rem 0;}
    .st-key-conversation_history [data-testid="stMarkdownContainer"] p {
        margin-bottom: .5rem;
    }
    .st-key-workspace_panels h3 {margin-top: 0; font-size: 1.15rem;}
    @media (max-width: 760px) {
        .block-container {padding-left: 1rem; padding-right: 1rem;}
    }
    [data-testid="stMetricValue"] {font-weight:650;letter-spacing:-.035em;}
    [data-testid="stChatMessage"] {
        border: 1px solid rgba(255,255,255,.09);
        border-radius: 14px;
        margin: .45rem 0;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 14px;
    }
    [data-testid="stButton"] button {
        border-radius: 9px;
        min-height: 2.55rem;
    }
    [data-testid="stTabs"] button {font-weight:600;}
</style>
""", unsafe_allow_html=True)

# Optional passcode for a shared free-tier deployment. Do not put database
# administrator credentials in a public Streamlit application's secrets.
app_password = os.getenv("APP_ACCESS_PASSWORD")
if app_password and not st.session_state.get("app_authenticated", False):
    st.title("Cold-Chain Dispatch Console")
    with st.form("demo_access"):
        supplied = st.text_input("Demo access code", type="password")
        submitted = st.form_submit_button("Open console")
    if submitted:
        if hmac.compare_digest(supplied, app_password):
            st.session_state.app_authenticated = True
            st.rerun()
        else:
            st.error("Incorrect access code.")
    st.stop()

from src.orchestrator import fde_agent

project_ref = os.environ["DB_USER"].split(".", 1)[1]


@st.cache_resource
def role_engine(role: str, password: str):
    """Connect using a restricted PostgreSQL role, never the admin role."""
    url = URL.create(
        "postgresql+psycopg2",
        username=f"{role}.{project_ref}",
        password=password,
        host=os.environ["DB_HOST"],
        port=int(os.environ["DB_PORT"]),
        database=os.environ["DB_NAME"],
        query={"sslmode": "require"},
    )
    return create_engine(url, pool_pre_ping=True, pool_size=1, max_overflow=1)


def write_audit_log(session_id, node, tool_name, content):
    """Restricted writer: report failures without exposing connection details."""
    try:
        engine = role_engine("usr_fde_audit", os.environ["AUDIT_DB_PASSWORD"])
        with engine.begin() as conn:
            conn.execute(
                text("""
                    INSERT INTO fde_views.agent_audit_log
                        (session_id, node_executed, tool_name, content)
                    VALUES (:session_id, :node, :tool_name, :content)
                """),
                {
                    "session_id": session_id,
                    "node": node,
                    "tool_name": tool_name,
                    "content": str(content),
                }
            )
        return True
    except Exception as exc:
        print(f"Audit insert failed: {type(exc).__name__}")
        return False


def reset_workspace():
    old_thread = st.session_state.get("thread_id")
    if old_thread:
        try:
            fde_agent.checkpointer.delete_thread(old_thread)
        except Exception:
            pass
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.ui_messages = []
    st.session_state.latest_records = []
    st.session_state.latest_sop = ""
    st.session_state.latest_sql = ""
    st.session_state.tool_count = 0
    st.session_state.audit_writes = 0
    st.session_state.audit_failures = 0
    st.session_state.pop("pending_prompt", None)


if "thread_id" not in st.session_state:
    reset_workspace()

# Initialize new presentation state even if an older app session is restored.
for key, default in {
    "latest_records": [],
    "latest_sop": "",
    "latest_sql": "",
    "tool_count": 0,
    "audit_writes": 0,
    "audit_failures": 0,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def log_event(thread_id, node, tool_name, content):
    ok = write_audit_log(thread_id, node, tool_name, content)
    key = "audit_writes" if ok else "audit_failures"
    st.session_state[key] += 1
    return ok


def collect_evidence(msg):
    """Only show evidence actually returned by tools in this session."""
    if msg.name == "query_telemetry_db":
        try:
            data = json.loads(msg.content)
            records = data.get("records")
            if isinstance(records, list):
                st.session_state.latest_records = [
                    row for row in records if isinstance(row, dict)
                ]
        except (json.JSONDecodeError, TypeError, AttributeError):
            # Do not replace valid prior evidence with an error string.
            pass
    elif msg.name == "search_compliance_sop":
        if str(msg.content).startswith("Source:"):
            st.session_state.latest_sop = str(msg.content)


def message_text(message):
    """Read answer text only, not structured reasoning or tool arguments."""
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block if isinstance(block, str) else block.get("text", "")
            for block in content
            if isinstance(block, str)
            or (isinstance(block, dict) and block.get("type") in ("text", "output_text")
                and isinstance(block.get("text"), str))
        )
    return ""


def visible_answer(text):
    """Exclude explicit thinking blocks, including incomplete streamed tags."""
    import re

    text = re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.S | re.I)
    # A start/end tag can be split across token chunks. Never render a prefix.
    lower = text.lower()
    for tag in ("<think>", "</think>"):
        for length in range(len(tag) - 1, 0, -1):
            if lower.endswith(tag[:length]):
                text = text[:-length]
                break
    return text


def queue_prompt(prompt):
    st.session_state.pending_prompt = prompt


def show_traces(traces):
    if traces:
        with st.expander("View execution details", expanded=False):
            for trace in traces:
                st.markdown(f"**{trace['label']}**")
                st.code(trace["content"], language="text")


def render_metrics():
    records = st.session_state.latest_records
    weather_count = sum(
        1 for record in records
        if isinstance(record.get("current_weather"), dict)
        and "temperature_c" in record["current_weather"]
    )
    metrics = st.columns(4)
    values = [
        ("Latest records", len(records)),
        ("Weather lookups", weather_count),
        ("Tool calls", st.session_state.tool_count),
        ("Audit entries saved", st.session_state.audit_writes),
    ]
    for column, (label, value) in zip(metrics, values):
        with column:
            st.metric(label, value, border=True)


def clean_number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (ValueError, TypeError):
        return None


EXAMPLE_QUERIES = [
    ("Temperature exceptions",
     "Find 5 historical shipment records with cargo temperatures above 4°C.",
     "Finds recorded temperatures beyond the example threshold using Supabase."),
    ("Investigate Los Angeles",
     "Find 3 historical shipment records near Los Angeles, check their current local weather and compare their recorded temperatures with the SOP for fresh perishables.",
     "Combines SQL records, exact-location weather and SOP retrieval."),
    ("High-risk shipments",
     "Find 5 historical shipment records classified as High Risk.",
     "Filters the database by recorded risk classification."),
    ("Compliance rules",
     "What are the temperature rules for fresh perishables and what should a dispatcher do for a critical breach?",
     "Retrieves relevant operating procedures from Pinecone."),
]


def render_examples():
    st.caption("Use an example directly or copy the question from its code block.")
    for i, (label, prompt, description) in enumerate(EXAMPLE_QUERIES):
        with st.expander(label, expanded=(i == 0)):
            st.caption(description)
            kwargs = {"wrap_lines": True} if "wrap_lines" in inspect.signature(st.code).parameters else {}
            st.code(prompt, language=None, **kwargs)
            st.button(
                f"Run {label.lower()}", key=f"example_run_{i}",
                on_click=queue_prompt, args=(prompt,),
                width="stretch",
            )


def render_evidence():
    records = st.session_state.latest_records
    examples_tab, map_tab, data_tab, sop_tab = st.tabs(["Examples", "Map", "Telemetry", "SOP"])

    with examples_tab:
        render_examples()

    with map_tab:
        coords = []
        for r in records:
            lat = clean_number(r.get("latitude"))
            lon = clean_number(r.get("longitude"))
            if lat is not None and lon is not None and -90 <= lat <= 90 and -180 <= lon <= 180:
                coords.append({"latitude": lat, "longitude": lon})
        if coords:
            st.map(pd.DataFrame(coords), latitude="latitude", longitude="longitude", color="#F04450", height=260)
            st.caption(f"{len(coords)} historical record locations • Not a live fleet tracker")
        else:
            st.info("Query shipment records to visualize their recorded locations.")

    with data_tab:
        if records:
            display_rows = []
            for i, r in enumerate(records, start=1):
                weather = r.get("current_weather")
                weather = weather if isinstance(weather, dict) else {}
                display_rows.append({
                    "Record": f"#{i}",
                    "Recorded at": r.get("timestamp"),
                    "Latitude": clean_number(r.get("latitude")),
                    "Longitude": clean_number(r.get("longitude")),
                    "Cargo °C": clean_number(r.get("current_temperature_c")),
                    "Weather °C (now)": clean_number(weather.get("temperature_c")),
                    "Wind km/h (now)": clean_number(weather.get("wind_speed_kmh")),
                    "Weather status": (
                        weather.get("error")
                        or ("Retrieved" if weather else "Not requested")
                    ),
                })
            frame = pd.DataFrame(display_rows)
            chart_data = frame[["Record", "Cargo °C"]].dropna()
            if not chart_data.empty:
                st.markdown("**Recorded cargo temperature (°C)**")
                st.bar_chart(chart_data, x="Record", y="Cargo °C", color="#F04450", height=180)
            st.dataframe(
                frame,
                height=220,
                hide_index=True,
                width="stretch",
                column_config={
                    "Latitude": st.column_config.NumberColumn(format="%.4f"),
                    "Longitude": st.column_config.NumberColumn(format="%.4f"),
                    "Cargo °C": st.column_config.NumberColumn(format="%.2f"),
                    "Weather °C (now)": st.column_config.NumberColumn(format="%.1f"),
                    "Wind km/h (now)": st.column_config.NumberColumn(format="%.1f"),
                },
            )
            st.caption("Current weather cannot explain historical sensor readings.")
        else:
            st.info("No shipment records have been retrieved yet.")

        if st.session_state.latest_sql:
            with st.expander("Last SQL query submitted"):
                st.code(st.session_state.latest_sql, language="sql")

    with sop_tab:
        if st.session_state.latest_sop:
            st.markdown(st.session_state.latest_sop)
        else:
            st.info("Ask a policy question to retrieve the relevant SOP clauses.")


with st.sidebar:
    st.markdown('<div class="brand"><span class="brandmark">❄</span>Cold Chain</div>', unsafe_allow_html=True)
    st.caption("Logistics intelligence")
    st.divider()
    mode = st.radio(
        "Workspace",
        ["Dispatch console", "Security & audit logs"],
        label_visibility="collapsed",
    )
    st.divider()
    if st.button("New conversation", width="stretch"):
        reset_workspace()
        st.rerun()
    if app_password and st.button("Lock console", width="stretch"):
        reset_workspace()
        st.session_state.pop("app_authenticated", None)
        st.session_state.pop("audit_authenticated", None)
        st.rerun()

if mode == "Dispatch console":
    st.markdown("""
        <div class="hero">
          <h1>Cold-chain operations</h1>
          <p>Historical shipment data · Current weather · SOP compliance</p>
        </div>
    """, unsafe_allow_html=True)
    render_metrics()

    # Fixed-height panels: only their contents scroll. The native root-level
    # chat input is created after the panels and remains pinned to the bottom.
    with st.container(key="workspace_panels"):
        chat_col, evidence_col = st.columns([1.55, 1], gap="medium")
        with chat_col:
            st.subheader("Dispatch assistant")
            chat_options = {}
            if "autoscroll" in inspect.signature(st.container).parameters:
                chat_options["autoscroll"] = True
            history = st.container(
                height=440, border=True, key="conversation_history",
                **chat_options,
            )
            with history:
                if not st.session_state.ui_messages:
                    st.markdown("### How can I help with your shipments?")
                    st.write(
                        "Use the Examples panel to run a ready-made investigation, "
                        "or type a question below."
                    )
                    st.caption(
                        "Records are historical. Current weather cannot establish "
                        "the cause of past sensor readings."
                    )

                for entry in st.session_state.ui_messages:
                    with st.chat_message(entry["role"]):
                        st.markdown(entry["content"])
                        show_traces(entry.get("traces", []))
                        if entry.get("audit_warning"):
                            st.warning("Some audit entries could not be saved.")

        with evidence_col:
            st.subheader("Investigation & evidence")
            with st.container(height=440, border=True, key="evidence_panel"):
                render_evidence()

    # Important: never nest this widget in columns, tabs, status or history.
    # Streamlit pins a main-body chat_input to the viewport natively.
    typed_question = st.chat_input(
        "Ask about shipments, local weather or SOP guidelines…",
        key="dispatcher_question",
    )
    question = st.session_state.pop("pending_prompt", None) or typed_question

    # Append new messages to the same fixed-height container, not after the
    # composer; the rerun refreshes the evidence and metrics together.
    with history:
        if question:
            st.session_state.ui_messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            traces = []
            final_response = ""
            audit_ok = True
            thread_id = st.session_state.thread_id
            config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 10}

            with st.chat_message("assistant"):
                status = st.status("Investigating…", expanded=False)
                response_slot = st.empty()
                streamed_text = ""
                tool_turn = False
                with status:
                    try:
                        for event_type, event in fde_agent.stream(
                            {"messages": [HumanMessage(content=question)]},
                            config=config,
                            stream_mode=["messages", "updates"],
                        ):
                            if event_type == "messages":
                                chunk, metadata = event
                                if (
                                    metadata.get("langgraph_node") != "reasoner"
                                    or not isinstance(chunk, AIMessageChunk)
                                ):
                                    continue
                                if chunk.tool_call_chunks or chunk.tool_calls:
                                    # Tools may follow preliminary prose. Discard
                                    # that draft rather than saving it as an answer.
                                    tool_turn = True
                                    streamed_text = ""
                                    response_slot.empty()
                                    continue
                                if not tool_turn:
                                    delta = message_text(chunk)
                                    if delta:
                                        streamed_text += delta
                                        visible = visible_answer(streamed_text)
                                        if visible.strip():
                                            status.update(label="Preparing response…", expanded=False)
                                            response_slot.markdown(visible + " ▍")
                                continue
                            if event_type != "updates":
                                continue
                            for node_name, node_state in event.items():
                                if not isinstance(node_state, dict):
                                    continue
                                for msg in node_state.get("messages", []):
                                    if node_name == "reasoner":
                                        calls = getattr(msg, "tool_calls", [])
                                        if calls:
                                            streamed_text = ""
                                            tool_turn = False
                                            response_slot.empty()
                                            status.update(label="Retrieving evidence…", expanded=False)
                                            for call in calls:
                                                st.session_state.tool_count += 1
                                                if call["name"] == "query_telemetry_db":
                                                    st.session_state.latest_sql = call["args"].get("sql_query", "")
                                                content = json.dumps(
                                                    call["args"], indent=2, default=str
                                                )
                                                label = f"Input · {call['name']}"
                                                traces.append({"label": label, "content": content})
                                                st.write(f"Running {call['name']}…")
                                                ok = log_event(thread_id, node_name, call["name"], content)
                                                audit_ok = audit_ok and ok
                                        else:
                                            # The completed graph message is canonical:
                                            # reconcile streamed text and log only once.
                                            final_response = visible_answer(message_text(msg)).strip()
                                            streamed_text = ""
                                            tool_turn = False
                                            if final_response:
                                                response_slot.markdown(final_response)
                                                ok = log_event(thread_id, "reasoner_final", "LLM synthesis", final_response)
                                                audit_ok = audit_ok and ok
                                    elif node_name == "tools" and isinstance(msg, ToolMessage):
                                        collect_evidence(msg)
                                        content = str(msg.content)
                                        traces.append({"label": f"Output · {msg.name}", "content": content})
                                        st.write(f"Received {msg.name} result.")
                                        ok = log_event(thread_id, node_name, msg.name, content)
                                        audit_ok = audit_ok and ok
                        status.update(label="Investigation completed", state="complete", expanded=False)
                    except Exception as exc:
                        print(f"Agent request failed: {type(exc).__name__}")
                        final_response = (
                            "The request could not be completed. Try a simpler question "
                            "or try again in a moment."
                        )
                        st.session_state.thread_id = str(uuid.uuid4())
                        status.update(label="Investigation interrupted", state="error")
                if not final_response:
                    final_response = "No final response was generated. Please try again."
                response_slot.markdown(final_response)
                show_traces(traces)
                if not audit_ok:
                    st.warning("Some audit entries could not be saved.")
            st.session_state.ui_messages.append({
                "role": "assistant", "content": final_response, "traces": traces,
                "audit_warning": not audit_ok,
            })
            st.rerun()


else:
    st.markdown("""
        <div class="hero">
          <h1>Security &amp; audit</h1>
          <p>Inspect the agent's recorded tool activity and responses.</p>
        </div>
    """, unsafe_allow_html=True)
    viewer_password = os.getenv("AUDIT_VIEWER_DB_PASSWORD")
    gate_password = os.getenv("AUDIT_UI_PASSWORD")
    if not viewer_password or not gate_password:
        st.info("Audit log viewing is disabled until the separate reader role and access code are configured.")
        st.stop()

    if not st.session_state.get("audit_authenticated", False):
        with st.container(border=True):
            with st.form("audit_auth"):
                supplied = st.text_input("Audit access code", type="password")
                submitted = st.form_submit_button("Unlock audit logs")
            if submitted:
                if hmac.compare_digest(supplied, gate_password):
                    st.session_state.audit_authenticated = True
                    st.rerun()
                else:
                    st.error("Incorrect audit access code.")
        st.stop()

    if st.button("Lock audit logs"):
        st.session_state.pop("audit_authenticated", None)
        st.rerun()

    try:
        engine = role_engine("usr_fde_audit_viewer", viewer_password)
        with engine.begin() as conn:
            conn.execute(text("SET TRANSACTION READ ONLY"))
            conn.execute(text("SET LOCAL statement_timeout = '5s'"))
            df = pd.read_sql(text("""
                SELECT log_id, timestamp, session_id, node_executed, tool_name, content
                FROM fde_views.agent_audit_log
                ORDER BY timestamp DESC, log_id DESC
                LIMIT 200
            """), conn)

        metrics = st.columns(3)
        for col, label, value in zip(
            metrics,
            ["Recent entries", "Distinct sessions", "Distinct tools"],
            [len(df), df["session_id"].nunique(), df["tool_name"].nunique()],
        ):
            with col:
                with st.container(border=True):
                    st.metric(label, value)

        filter_col, search_col = st.columns([1, 2])
        with filter_col:
            tools = sorted(df["tool_name"].dropna().unique().tolist())
            selected = st.selectbox("Tool", ["All tools"] + tools)
        with search_col:
            keyword = st.text_input("Search log content", placeholder="Query, source or response…")
        filtered = df
        if selected != "All tools":
            filtered = filtered[filtered["tool_name"] == selected]
        if keyword:
            filtered = filtered[
                filtered["content"].fillna("").str.contains(keyword, case=False, regex=False)
            ]
        st.caption(f"{len(filtered)} of {len(df)} recent audit entries (latest 200 maximum)")
        st.dataframe(filtered, hide_index=True, width="stretch")
    except Exception as exc:
        print(f"Audit view failed: {type(exc).__name__}")
        st.error("Audit logs could not be retrieved. Check the reader role configuration.")