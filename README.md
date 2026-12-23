# Cold Chain Logistics Intelligence

An AI-powered cold-chain dispatch assistant that lets users investigate historical shipment telemetry, check current weather at recorded locations, and retrieve cold-chain compliance guidelines through natural-language conversations.

**LangGraph · Groq · Supabase · Pinecone RAG · Open-Meteo · Streamlit**

![Cold-chain dispatch console](docs/images/dispatch-console.webp)

## Key Features

- **AI Dispatch Assistant:** Ask questions about temperature exceptions, shipment risks and logistics operations in natural language.
- **Text-to-SQL:** Query historical telemetry from Supabase using validated, read-only PostgreSQL queries.
- **Weather Enrichment:** Fetch current weather from Open-Meteo using exact GPS coordinates returned by the database.
- **SOP Retrieval (RAG):** Retrieve relevant operating procedures from Pinecone and include source filenames in compliance guidance.
- **Interactive Evidence:** Visualize recorded shipment locations, cargo temperatures, data tables and retrieved SOP passages.
- **Stateful Orchestration:** LangGraph manages tool selection, iterative reasoning and conversation memory.
- **Security & Audit:** Inspect tool inputs, outputs and model responses through a separately protected audit workspace.

## Investigation & Evidence

| Map | Telemetry | SOP Compliance |
| :---: | :---: | :---: |
| <img src="docs/images/map.webp" width="250" alt="Historical shipment locations"> | <img src="docs/images/telemetry.webp" width="250" alt="Recorded cargo temperatures"> | <img src="docs/images/sop.webp" width="250" alt="Retrieved cold-chain compliance rules"> |

## System Architecture

![LangGraph agent architecture](docs/images/architecture.png)

### How LangGraph Works

1. The **reasoner** sends the conversation state and system instructions to the Groq LLM.
2. **Conditional routing** checks if the model requested any tools. If not, the graph returns the final answer.
3. The **ToolNode** executes the selected tools, including telemetry lookup or SOP retrieval.
4. Tool results return to the reasoner, which can request additional evidence or synthesize a response.
5. **MemorySaver** maintains thread-specific conversation context. The UI displays results and logs execution events.

The telemetry tool also handles optional current-weather enrichment directly, avoiding model-generated coordinates. Duplicate tool-call detection, recursion limits and rate-limit handling constrain execution.

## Technology Stack

| Component | Technology |
| --- | --- |
| Agent orchestration & LLM | LangGraph, LangChain, Groq |
| Structured telemetry & audit | Supabase PostgreSQL, SQLAlchemy, SQLGlot |
| SOP retrieval | Pinecone |
| Weather data | Open-Meteo |
| Dashboard | Streamlit, Pandas |

## Example Queries

- Find 5 historical shipment records with cargo temperatures above 4°C.
- Investigate records near Los Angeles, check current local weather and compare recorded temperatures with the fresh-perishables SOP.
- What should a dispatcher do during a critical temperature breach?

## Getting Started

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run src/ui.py
```

Configure the application's environment variables before running:

- **Groq:** `GROQ_API_KEY`, `GROQ_MODEL`
- **Supabase:** `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `AGENT_DB_PASSWORD`
- **Pinecone:** `PINECONE_API_KEY`, `PINECONE_HOST`
- **Audit:** `AUDIT_DB_PASSWORD`, optional `AUDIT_VIEWER_DB_PASSWORD`, `AUDIT_UI_PASSWORD`
- **Optional app access:** `APP_ACCESS_PASSWORD`

A configured Supabase telemetry view and audit table, restricted database roles and a populated Pinecone SOP index are required. Never commit secrets. If using the original uploaded snapshot, regenerate its invalid requirements file from your working Python environment before installing or deploying.

## Security & Scope

The agent uses restricted database roles, SQL validation, read-only telemetry transactions, bounded queries and audit logging. Historical records are **not live shipment locations**, and current weather cannot establish the cause of historical cargo temperatures. SOP comparisons require the relevant cargo type and human review.
