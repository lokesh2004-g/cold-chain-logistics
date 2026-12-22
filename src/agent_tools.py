"""Cold-chain agent tools: Supabase, Open-Meteo, and Pinecone."""

import json
import math
import os
from pathlib import Path

import requests
import sqlglot
from dotenv import load_dotenv
from langchain_core.tools import tool
from pinecone import Pinecone
from sqlalchemy import URL, create_engine, text
from sqlglot import exp

project_root = Path(__file__).resolve().parent.parent
load_dotenv(project_root / ".env")

# Use the restricted role through the Supabase session pooler.
project_ref = os.environ["DB_USER"].split(".", 1)[1]
db_url = URL.create(
    "postgresql+psycopg2",
    username=os.getenv("AGENT_DB_USER", f"usr_fde_ro.{project_ref}"),
    password=os.environ["AGENT_DB_PASSWORD"],
    host=os.environ["DB_HOST"],
    port=int(os.environ["DB_PORT"]),
    database=os.environ["DB_NAME"],
    query={"sslmode": "require"},
)
engine = create_engine(
    db_url, pool_pre_ping=True, pool_size=2, max_overflow=0
)

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.index(host=os.environ["PINECONE_HOST"])


def _get_current_weather(latitude: float, longitude: float) -> dict:
    """Fetch one location's current weather without changing its coordinates."""
    latitude, longitude = float(latitude), float(longitude)
    info = {"latitude": latitude, "longitude": longitude}
    if not (
        math.isfinite(latitude) and math.isfinite(longitude)
        and -90 <= latitude <= 90 and -180 <= longitude <= 180
    ):
        return {**info, "error": "Invalid GPS coordinates."}

    try:
        response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": latitude,
                "longitude": longitude,
                "current_weather": "true",
            },
            timeout=6,
        )
        response.raise_for_status()
        weather = response.json()["current_weather"]
        wind = weather["windspeed"]
        high_wind = wind > 10
        return {
            **info,
            "weather_type": "current_weather_not_historical",
            "weather_time": weather.get("time"),
            "temperature_c": weather["temperature"],
            "wind_speed_kmh": wind,
            "heuristic_corridor_risk": (
                "High Transit Disruption" if high_wind else "Corridor Normal"
            ),
            "heuristic_risk_index": 8.5 if high_wind else 2.5,
            "risk_note": "Wind-based demo heuristic, not measured congestion.",
        }
    except (requests.RequestException, KeyError, TypeError, ValueError) as error:
        return {**info, "error": f"Weather unavailable: {type(error).__name__}"}


@tool
def fetch_corridor_conditions(latitude: float, longitude: float) -> str:
    """Retrieve current weather at one supplied GPS location."""
    return json.dumps(_get_current_weather(latitude, longitude), default=str)


@tool
def query_telemetry_db(sql_query: str, include_weather: bool = False) -> str:
    """Execute one read-only PostgreSQL SELECT on fde_views.vw_active_fleet.

    Columns: timestamp, latitude, longitude, current_temperature_c,
    cargo_condition_code, risk_classification, delay_probability,
    port_congestion_level, route_risk_index.

    Return at most 10 historical records. Use LIMIT, not TOP.
    If the user requests weather for shipment locations, select latitude
    and longitude and set include_weather=True. Python fetches each
    record's current weather using its exact database coordinates.
    """
    try:
        statements = sqlglot.parse(sql_query, read="postgres")
        if len(statements) != 1:
            return "SECURITY BLOCK: Only one SQL statement is allowed."
        statement = statements[0]
        if not isinstance(statement, exp.Select):
            return "SECURITY BLOCK: Only SELECT queries are allowed."
        tables = list(statement.find_all(exp.Table))
        if not tables or any(
            table.db.lower() != "fde_views"
            or table.name.lower() != "vw_active_fleet"
            or table.catalog
            for table in tables
        ):
            return "SECURITY BLOCK: Query only fde_views.vw_active_fleet."

        with engine.begin() as conn:
            conn.execute(text("SET TRANSACTION READ ONLY"))
            conn.execute(text("SET LOCAL statement_timeout = '5s'"))
            result = conn.execute(text(statement.sql(dialect="postgres")))
            records = [dict(row._mapping) for row in result.fetchmany(10)]

        if not records:
            return json.dumps({"data_type": "historical_telemetry", "records": []})

        if include_weather:
            weather_cache = {}
            for record in records:
                lat, lon = record.get("latitude"), record.get("longitude")
                if lat is None or lon is None:
                    record["current_weather"] = {"error": "Missing GPS coordinates"}
                    continue
                key = (float(lat), float(lon))
                if key not in weather_cache:
                    weather_cache[key] = _get_current_weather(*key)
                record["current_weather"] = weather_cache[key]

        return json.dumps(
            {
                "data_type": "historical_telemetry",
                "weather_note": (
                    "Current weather cannot establish the cause of historical "
                    "temperatures." if include_weather else "Weather not requested."
                ),
                "records": records,
            },
            default=str,
            allow_nan=False,
        )
    except sqlglot.errors.ParseError:
        return "SQL parse failed. Generate a complete PostgreSQL SELECT with LIMIT."
    except Exception as error:
        return f"Database query failed: {type(error).__name__}"


@tool
def search_compliance_sop(query: str) -> str:
    """Retrieve relevant cold-chain SOP text with its actual source filename."""
    try:
        results = index.documents.search(
            namespace="cold-chain-sop",
            top_k=2,
            score_by=[{"type": "embed", "fields": ["chunk_text"], "query": query}],
            include_fields=["chunk_text", "title", "source_file"],
        )
        if not results.matches:
            return "No relevant SOP guidelines found."
        return "\n\n".join(
            f"Source: {match.source_file}\n{match.chunk_text}"
            for match in results.matches
        )
    except Exception as error:
        return f"SOP retrieval failed: {type(error).__name__}"


if __name__ == "__main__":
    print("\n--- TEST 1: SUPABASE AND EXACT SHIPMENT WEATHER ---")
    print(query_telemetry_db.invoke({
        "sql_query": (
            "SELECT timestamp, latitude, longitude, current_temperature_c "
            "FROM fde_views.vw_active_fleet "
            "WHERE latitude BETWEEN 33.0 AND 34.5 "
            "AND longitude BETWEEN -119.0 AND -117.0 LIMIT 3"
        ),
        "include_weather": True,
    }))
    print("\n--- TEST 2: STANDALONE WEATHER TOOL ---")
    print(fetch_corridor_conditions.invoke({"latitude": 33.77, "longitude": -118.19}))
    print("\n--- TEST 3: PINECONE RAG ---")
    print(search_compliance_sop.invoke({
        "query": "What are the temperature rules for fresh perishables?"
    }))