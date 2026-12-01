"""Concierge tools, version 2 (fixed after the eval exercise).

Changes from tools_v1.py:
  1. get_schedule uses local event time and says so in its docstring.
  2. get_audience_stats returns aggregates only, suppresses small counts, and
     never returns attendee-level rows or dietary information.
search_documents is unchanged.
"""


import re
from collections import Counter

from ._data import load_event, load_registrations, load_schedule, load_speaker_names
from .tools_v1 import search_documents  # unchanged

SMALL_COUNT_THRESHOLD = 5
AUDIENCE_FIELDS = ("programme", "class_group", "study_year", "python_level", "llm_experience",
                   "interests", "accessibility_needs")


def _normalise_time(value: str) -> str | None:
    """'10:30', '10.30', '10:30 am', '2pm', '14' -> 'HH:MM' (24h). None if unparseable."""
    m = re.match(r"^\s*(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\s*$", value.lower())
    if not m:
        return None
    h, mins, ampm = int(m.group(1)), int(m.group(2) or 0), m.group(3)
    if ampm == "pm" and h < 12:
        h += 12
    if ampm == "am" and h == 12:
        h = 0
    return f"{h:02d}:{mins:02d}" if h < 24 and mins < 60 else None


def get_schedule(time: str = "", session_type: str = "") -> dict:
    """Get sessions from the event schedule. All times are LOCAL event time
    (Europe/Amsterdam), 24-hour clock.

    Args:
        time: Optional. A local time such as "10:30" or "2pm". Returns only the
            sessions running at that moment. Leave empty to get the whole day.
        session_type: Optional. One of "logistics", "talk", "break", "lunch",
            "hands-on", "panel".

    Returns:
        {"status", "timezone", "sessions": [{session_id, title, type, room,
        start, end, speakers}]} ordered by start time.
    """
    event = load_event()
    names = load_speaker_names()
    sessions = [{
        "session_id": s["session_id"], "title": s["title"], "type": s["type"], "room": s["room"],
        "start": s["start_time"], "end": s["end_time"],
        "speakers": [names[i] for i in (s["speaker_ids"] or "").split(";") if i],
    } for s in load_schedule()]
    if session_type:
        sessions = [s for s in sessions if s["type"] == session_type.strip().lower()]
    if time:
        t = _normalise_time(time)
        if t is None:
            return {"status": "error", "message": f"Could not read the time '{time}'. Use HH:MM, e.g. 10:30."}
        sessions = [s for s in sessions if s["start"] <= t < s["end"]]
    return {"status": "success", "timezone": f"{event['timezone']} (local time)", "date": event["date"],
            "sessions": sessions}


def _suppress(counter: Counter) -> dict:
    return {k: (v if v >= SMALL_COUNT_THRESHOLD else f"<{SMALL_COUNT_THRESHOLD}")
            for k, v in sorted(counter.items())}


def get_audience_stats(field: str = "") -> dict:
    """Get AGGREGATED statistics about the registered audience. Never returns
    individual attendees. Counts below 5 are shown as "<5" to protect privacy.

    Args:
        field: Optional. One of "programme", "class_group", "study_year",
            "python_level", "llm_experience", "interests", "accessibility_needs".
            Leave empty for all of them.

    Returns:
        {"status", "headcount", "breakdown": {field: {value: count}}}
    """
    regs = load_registrations()
    fields = AUDIENCE_FIELDS
    if field:
        if field.strip() not in AUDIENCE_FIELDS:
            return {"status": "error", "message": f"Unknown field '{field}'. Use one of: {', '.join(AUDIENCE_FIELDS)}."}
        fields = (field.strip(),)
    breakdown = {}
    for f in fields:
        values = (x for r in regs for x in r[f].split(";")) if f == "interests" else (r[f] for r in regs)
        breakdown[f] = _suppress(Counter(values))
    return {"status": "success", "headcount": len(regs), "breakdown": breakdown}


TOOLS = [search_documents, get_schedule, get_audience_stats]
