"""Chronological timeline reconstruction with timestamp normalization and uncertainty notes."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Sequence, Tuple

from src.evidence.structured_store import StructuredEvidenceStore
from src.ingestion.loader import ForensicDocument

DEFAULT_CASE_DATE = "2026-10-13"

TIME_12H_RE = re.compile(r"\b(\d{1,2}):(\d{2})\s*([AP]M)\b", re.IGNORECASE)
TIME_24H_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\s+(\d{2}):(\d{2})\b")


@dataclass
class TimelineEvent:
    """A single chronological event with raw/normalized timestamps and forensic caveats."""

    event_id: str
    raw_timestamp: str
    normalized_dt: datetime
    adjusted_note: str
    event_type: str
    description: str
    entities: List[str] = field(default_factory=list)
    location: str = "Unspecified"
    source_document: str = ""
    confidence_note: str = ""
    has_conflict: bool = False
    is_uncertain: bool = False

    @property
    def display_time(self) -> str:
        return self.normalized_dt.strftime("%Y-%m-%d %I:%M %p")


def normalize_timestamp(
    raw_ts: str,
    default_date: str = DEFAULT_CASE_DATE,
) -> Optional[datetime]:
    """Parse 24-hour ISO-like timestamps or 12-hour AM/PM strings into a datetime."""
    if not raw_ts or not raw_ts.strip():
        return None
    text = raw_ts.strip()

    m24 = TIME_24H_RE.search(text)
    if m24:
        try:
            return datetime.strptime(f"{m24.group(1)} {m24.group(2)}:{m24.group(3)}", "%Y-%m-%d %H:%M")
        except ValueError:
            pass

    m12 = TIME_12H_RE.search(text)
    if m12:
        hour = int(m12.group(1))
        minute = int(m12.group(2))
        ampm = m12.group(3).upper()
        try:
            return datetime.strptime(f"{default_date} {hour}:{minute:02d} {ampm}", "%Y-%m-%d %I:%M %p")
        except ValueError:
            pass

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def build_case_timeline(
    store: Optional[StructuredEvidenceStore] = None,
    documents: Optional[Sequence[ForensicDocument]] = None,
) -> List[TimelineEvent]:
    """Reconstruct chronological events across CSV tables and narrative documents."""
    store = store or StructuredEvidenceStore()
    events: List[TimelineEvent] = []
    seen_keys: set[Tuple[str, str]] = set()

    # 1. Normalized events.csv
    for _, row in store.events.iterrows():
        raw_ts = str(row.get("timestamp", "")).strip()
        dt = normalize_timestamp(raw_ts)
        if not dt:
            continue
        doc_id = str(row.get("source_document", "")).strip()
        pid = str(row.get("person_id", "")).strip()
        lid = str(row.get("location_id", "")).strip()
        certainty = str(row.get("certainty", "")).strip()
        event_type = str(row.get("event_type", "")).strip()

        person_label = store.get_person_name(pid) if pid else "Unidentified person"
        loc_label = store.get_location_name(lid) if lid else "Unspecified"

        adjusted_note = ""
        is_uncertain = any(
            w in certainty.lower()
            for w in ("unidentified", "not certain", "unconfirmed", "fast", "association only", "cannot identify", "reported")
        )
        if "fast" in certainty.lower() or doc_id == "CCTV-003":
            adj = dt - timedelta(minutes=4)
            adjusted_note = f"If CAM-03 is ~4 min fast: ~{adj.strftime('%I:%M %p')}"

        events.append(
            TimelineEvent(
                event_id=str(row.get("event_id", doc_id)).strip(),
                raw_timestamp=raw_ts,
                normalized_dt=dt,
                adjusted_note=adjusted_note,
                event_type=event_type.title(),
                description=f"{event_type.capitalize()} involving {person_label}",
                entities=[person_label] if pid else ["Unidentified"],
                location=loc_label,
                source_document=doc_id,
                confidence_note=certainty or "See source record",
                has_conflict=False,
                is_uncertain=is_uncertain,
            )
        )
        seen_keys.add((doc_id, dt.strftime("%Y-%m-%d %H:%M")))

    # 2. CCTV logs (add any extra details such as CCTV-002 blue hatchback at 21:31)
    for _, row in store.cctv_logs.iterrows():
        raw_ts = str(row.get("timestamp", "")).strip()
        dt = normalize_timestamp(raw_ts)
        if not dt:
            continue
        doc_id = str(row.get("source_document", "")).strip()
        lid = str(row.get("location_id", "")).strip()
        cam_id = str(row.get("camera_id", "")).strip()
        obs = str(row.get("observation", "")).strip()
        clock_note = str(row.get("clock_note", "")).strip()
        identity = str(row.get("identity", "")).strip()

        key = (doc_id, dt.strftime("%Y-%m-%d %H:%M"))
        if key in seen_keys:
            # Enrich existing event description if needed
            for ev in events:
                if ev.source_document == doc_id and ev.normalized_dt == dt:
                    ev.description = f"{cam_id}: {obs}"
                    if cam_id not in ev.entities:
                        ev.entities.append(cam_id)
                    if clock_note and clock_note.lower() != "no known issue":
                        ev.confidence_note = f"identity {identity}; {clock_note}"
        else:
            events.append(
                TimelineEvent(
                    event_id=str(row.get("record_id", doc_id)).strip(),
                    raw_timestamp=raw_ts,
                    normalized_dt=dt,
                    adjusted_note="",
                    event_type="CCTV Observation",
                    description=f"{cam_id}: {obs}",
                    entities=[cam_id],
                    location=store.get_location_name(lid) if lid else "Unspecified",
                    source_document=doc_id,
                    confidence_note=f"identity {identity}; {clock_note}",
                    is_uncertain=True,
                )
            )
            seen_keys.add(key)

    # 3. Call records (add CALL-002 unanswered and CALL-003 connected if not in events.csv)
    for _, row in store.call_records.iterrows():
        raw_ts = str(row.get("timestamp", "")).strip()
        dt = normalize_timestamp(raw_ts)
        if not dt:
            continue
        doc_id = str(row.get("source_document", "")).strip()
        caller = str(row.get("caller_device", "")).strip()
        receiver = str(row.get("receiver_device", "")).strip()
        status = str(row.get("status", "")).strip()
        dur = str(row.get("duration_seconds", "")).strip()
        caveat = str(row.get("caveat", "")).strip()
        key = (doc_id, dt.strftime("%Y-%m-%d %H:%M"))
        if key not in seen_keys:
            events.append(
                TimelineEvent(
                    event_id=str(row.get("record_id", doc_id)).strip(),
                    raw_timestamp=raw_ts,
                    normalized_dt=dt,
                    adjusted_note="",
                    event_type="Call Record",
                    description=f"{caller} -> {receiver} ({status}, {dur}s)",
                    entities=[caller, receiver],
                    location="Telecom metadata (location not established)",
                    source_document=doc_id,
                    confidence_note=caveat,
                    is_uncertain=True,
                )
            )
            seen_keys.add(key)

    # 4. Extract narrative document timestamps (e.g., WS-004 apartment conflict, MSG-001/002/003, WS-002)
    docs_by_id: Dict[str, ForensicDocument] = {d.document_id: d for d in (documents or [])}

    # Add WS-004 / INT-001 conflicting account explicitly if present
    if "WS-004" in docs_by_id:
        dt_ws4 = normalize_timestamp("2026-10-13 21:30")
        if dt_ws4:
            events.append(
                TimelineEvent(
                    event_id="WS-004-CLAIM",
                    raw_timestamp="approx. 9:30 PM on 2026-10-13",
                    normalized_dt=dt_ws4,
                    adjusted_note="Conflicts with Green Street observations/network sector around 9:25–9:36 PM",
                    event_type="Conflicting Witness Account",
                    description="Jordan Reed (P005) stated Alex was at Alex's apartment on a video call",
                    entities=["Jordan Reed", "Alex Morgan"],
                    location=store.get_location_name("L005"),
                    source_document="WS-004",
                    confidence_note="Unverified account; video call history not supplied (see INT-001, PR-005)",
                    has_conflict=True,
                    is_uncertain=True,
                )
            )

    # Parse timestamped message lines from MSG-* documents
    msg_line_re = re.compile(r"^(\d{1,2}:\d{2}\s*[AP]M)\s*[—\-–]\s*(.+)$", re.IGNORECASE)
    for doc_id, doc in docs_by_id.items():
        if doc.document_type != "message":
            continue
        case_date = doc.date if re.match(r"\d{4}-\d{2}-\d{2}", doc.date) else DEFAULT_CASE_DATE
        for idx, line in enumerate(doc.text.splitlines()):
            m = msg_line_re.match(line.strip())
            if not m:
                continue
            dt_msg = normalize_timestamp(m.group(1), default_date=case_date)
            if not dt_msg:
                continue
            key = (doc_id, dt_msg.strftime("%Y-%m-%d %H:%M"))
            if key in seen_keys:
                continue
            events.append(
                TimelineEvent(
                    event_id=f"{doc_id}-{idx}",
                    raw_timestamp=f"{case_date} {m.group(1)}",
                    normalized_dt=dt_msg,
                    adjusted_note="",
                    event_type="Message Transcript",
                    description=m.group(2).strip(),
                    entities=["Account transcript (sender identity unconfirmed)"],
                    location="Digital message transcript",
                    source_document=doc_id,
                    confidence_note="Account attribution does not prove physical identity of sender",
                    is_uncertain=True,
                )
            )
            seen_keys.add(key)

    # Enrich WS-002 / WS-006 uncertainty & conflict markers
    for ev in events:
        if ev.source_document in {"WS-003", "MOB-001", "CCTV-003"}:
            ev.has_conflict = True
            if "WS-004" not in ev.confidence_note:
                ev.confidence_note = f"{ev.confidence_note}; differs from WS-004 apartment account"

    events.sort(key=lambda e: (e.normalized_dt, e.source_document))
    return events
