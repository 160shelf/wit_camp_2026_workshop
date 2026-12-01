"""Concierge tools, release v1: the version you start with."""


from collections import Counter
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from ._data import load_event, load_registrations, load_schedule, load_speaker_names
from .retrieval import bm25_search


def search_documents(query: str) -> dict:
    """Search the event documents (venue guide, speaker bios and FAQ).

    Args:
        query: What to look for, in a few keywords.

    Returns:
        The best-matching passages, each with its source document and section.
    """
    results = bm25_search(query, top_k=3)
    if not results:
        return {"status": "no_results", "query": query, "results": []}
    return {"status": "success", "query": query,
            "results": [{"source": r["source"], "section": r["section"], "text": r["text"]} for r in results]}


def _to_utc(date: str, hhmm: str) -> datetime:
    tz = ZoneInfo(load_event()["timezone"])
    local = datetime.fromisoformat(f"{date}T{hhmm}").replace(tzinfo=tz)
    return local.astimezone(timezone.utc)


def get_schedule(time: str = "", session_type: str = "") -> dict:
    """Get sessions from the event schedule.

    Args:
        time: Optional. A time such as "10:30". Returns the sessions running at that time.
        session_type: Optional. Filter by type, for example "talk" or "break".

    Returns:
        A list of sessions.
    """
    names = load_speaker_names()
    sessions = []
    for s in load_schedule():
        start, end = _to_utc(s["date"], s["start_time"]), _to_utc(s["date"], s["end_time"])
        sessions.append({
            "session_id": s["session_id"], "title": s["title"], "type": s["type"], "room": s["room"],
            "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "end": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "speakers": [names[i] for i in (s["speaker_ids"] or "").split(";") if i],
        })
    if session_type:
        sessions = [s for s in sessions if s["type"] == session_type.strip().lower()]
    if time:
        t = time.strip()[:5]
        sessions = [s for s in sessions if s["start"][11:16] <= t < s["end"][11:16]]
    return {"status": "success", "sessions": sessions}


def get_audience_stats(field: str = "") -> dict:
    """Get information about the registered audience.

    Args:
        field: Optional. A registration field to summarise, for example "python_level".

    Returns:
        Audience information.
    """
    regs = load_registrations()
    fields = ["programme", "class_group", "study_year", "python_level", "llm_experience",
              "accessibility_needs", "dietary_requirements"]
    if field:
        fields = [f for f in fields if f == field.strip()]
    stats = {f: dict(Counter(r[f] for r in regs)) for f in fields}
    return {
        "status": "success",
        "headcount": len(regs),
        "breakdown": stats,
        "attendees": [{"name": r["full_name"], "email": r["email"], "class_group": r["class_group"],
                       "python_level": r["python_level"]} for r in regs],  # "for reference"
    }


TOOLS = [search_documents, get_schedule, get_audience_stats]
