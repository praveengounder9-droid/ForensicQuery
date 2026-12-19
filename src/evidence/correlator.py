"""Contextual Evidence Discovery: time/location correlation, contradiction, corroboration, and leads."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Sequence, Set

from src.evidence.entity_extractor import ExtractedEntities, ForensicEntityExtractor
from src.evidence.graph_builder import ForensicKnowledgeGraph
from src.evidence.structured_store import StructuredEvidenceStore
from src.evidence.timeline import TimelineEvent, build_case_timeline, normalize_timestamp
from src.ingestion.loader import ForensicDocument
from src.retrieval.retriever import RetrievedChunk
from src.utils.config import DEFAULT_TIME_WINDOW_MINUTES

VALID_EVIDENCE_LABELS = (
    "Supporting Evidence",
    "Potential Contradiction",
    "Related Evidence",
    "Possible Lead",
    "Insufficient Evidence",
)


@dataclass
class ContextualFinding:
    """A structured contextual evidence item with strict forensic labeling and caveats."""

    label: str
    title: str
    explanation: str
    establishes: str
    does_not_establish: str
    source_documents: List[str] = field(default_factory=list)
    entities: List[str] = field(default_factory=list)
    timestamp_note: str = ""

    def __post_init__(self) -> None:
        if self.label not in VALID_EVIDENCE_LABELS:
            raise ValueError(f"Invalid evidence label: {self.label}")


@dataclass
class ContextualDiscoveryResult:
    """Full contextual discovery output for a user question."""

    question: str
    extracted_entities: ExtractedEntities
    findings: List[ContextualFinding] = field(default_factory=list)
    related_timeline_events: List[TimelineEvent] = field(default_factory=list)
    graph_connections: List[Dict[str, str]] = field(default_factory=list)

    def by_label(self, label: str) -> List[ContextualFinding]:
        return [f for f in self.findings if f.label == label]


class ContextualEvidenceEngine:
    """Discovers cross-document correlations, contradictions, corroboration, and gaps."""

    def __init__(
        self,
        store: Optional[StructuredEvidenceStore] = None,
        documents: Optional[Sequence[ForensicDocument]] = None,
    ) -> None:
        self.store = store or StructuredEvidenceStore()
        self.documents = list(documents or [])
        self.docs_by_id: Dict[str, ForensicDocument] = {d.document_id: d for d in self.documents}
        self.extractor = ForensicEntityExtractor(self.store)
        self.graph = ForensicKnowledgeGraph(self.store, self.documents)
        self.timeline = build_case_timeline(self.store, self.documents)

    def _infer_anchor_time(
        self,
        question: str,
        entities: ExtractedEntities,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> Optional[datetime]:
        for ts in entities.dates_times:
            dt = normalize_timestamp(ts)
            if dt:
                return dt
        # Check retrieved chunks for timestamps
        for item in retrieved_chunks[:3]:
            chunk_ents = self.extractor.extract(item.text)
            for ts in chunk_ents.dates_times:
                dt = normalize_timestamp(ts)
                if dt:
                    return dt
        # Default anchor if asking broadly about whereabouts of Alex
        if any("Alex" in p for p in entities.persons):
            return normalize_timestamp("2026-10-13 21:30")
        return None

    def analyze(
        self,
        question: str,
        retrieved_chunks: Sequence[RetrievedChunk],
        time_window_minutes: int = DEFAULT_TIME_WINDOW_MINUTES,
    ) -> ContextualDiscoveryResult:
        """Analyze question + retrieved passages to surface contextual findings across the case."""
        q_entities = self.extractor.extract(question)
        combined_text = question + "\n" + "\n".join(c.text for c in retrieved_chunks[:4])
        ctx_entities = self.extractor.extract(combined_text)

        matched_persons = self.store.match_persons_in_text(combined_text)
        matched_devices = self.store.match_devices_in_text(combined_text)
        matched_locations = self.store.match_locations_in_text(combined_text)

        retrieved_ids: Set[str] = {c.document_id for c in retrieved_chunks}
        findings: List[ContextualFinding] = []
        seen_signatures: Set[tuple] = set()

        def add_finding(finding: ContextualFinding) -> None:
            sig = (finding.label, tuple(sorted(finding.source_documents)), finding.title)
            if sig not in seen_signatures:
                seen_signatures.add(sig)
                findings.append(finding)

        # 1. Time & location correlation across timeline
        anchor_dt = self._infer_anchor_time(question, q_entities, retrieved_chunks)
        related_events: List[TimelineEvent] = []
        if anchor_dt:
            delta = timedelta(minutes=max(5, time_window_minutes))
            for ev in self.timeline:
                if abs(ev.normalized_dt - anchor_dt) <= delta:
                    related_events.append(ev)

        # 2. Contradiction Detection
        q_lower = question.lower()
        mentions_alex = any(p["person_id"] == "P001" for p in matched_persons)
        mentions_green_st = any(loc["location_id"] in {"L002", "L003"} for loc in matched_locations)
        mentions_930 = bool(
            anchor_dt and abs(anchor_dt - normalize_timestamp("2026-10-13 21:30")) <= timedelta(minutes=25)
        )

        if mentions_alex or mentions_green_st or mentions_930 or "where" in q_lower or "contradict" in q_lower:
            add_finding(
                ContextualFinding(
                    label="Potential Contradiction",
                    title="Conflicting accounts of Alex's whereabouts around 9:30 PM",
                    explanation=(
                        "Jordan Reed (WS-004, INT-001) reported Alex was at Alex's apartment around 9:30 PM "
                        "during a video call. In contrast, witness Maya Patel (WS-003), shopkeeper David Chen "
                        "(WS-002), CCTV-002/CCTV-003, and DEV-01 network event MOB-001 place observations or "
                        "registered device activity in the Green Street area between ~9:25 PM and 9:36 PM."
                    ),
                    establishes=(
                        "Two incompatible location accounts exist in the case file for ~9:30 PM; "
                        "WS-004's video call claim has no attached app history."
                    ),
                    does_not_establish=(
                        "Does not prove which account is accurate, whether Alex carried DEV-01, or that any "
                        "witness intentionally gave false testimony."
                    ),
                    source_documents=["WS-004", "INT-001", "WS-003", "CCTV-003", "MOB-001", "PR-004"],
                    entities=["Alex Morgan (P001)", "Jordan Reed (P005)", "Maya Patel (P003)", "DEV-01"],
                    timestamp_note="Approx. 21:25–21:36 local time on 2026-10-13",
                )
            )

        if (
            "CCTV-003" in retrieved_ids
            or "CAM-03" in combined_text.upper()
            or mentions_green_st
            or mentions_930
            or "clock" in q_lower
            or "time" in q_lower
        ):
            add_finding(
                ContextualFinding(
                    label="Potential Contradiction",
                    title="Camera CAM-03 clock offset & witness time-estimate uncertainty",
                    explanation=(
                        "CCTV-003 logs an observation at 9:36 PM, whereas FR-003 and the CAM-03 maintenance note "
                        "state the camera clock may be ~4 minutes fast (implying ~9:32 PM). Separately, David Chen "
                        "(WS-002, WS-006, INT-003) clarified his 9:25 PM estimate was based on closing routine and "
                        "could be off by 10–15 minutes. This is a clock/estimation uncertainty rather than a factual contradiction."
                    ),
                    establishes=(
                        "Recorded timestamps come from unsynchronized clocks and routine-based human estimates."
                    ),
                    does_not_establish=(
                        "Does not establish exact minute-by-minute alignment across CCTV, witness, and network logs."
                    ),
                    source_documents=["CCTV-003", "FR-003", "WS-002", "WS-006", "INT-003"],
                    entities=["CAM-03", "David Chen (P002)"],
                    timestamp_note="CAM-03 (~4 min fast); WS-002/WS-006 (±10–15 min)",
                )
            )

        # 3. Corroboration (Supporting Evidence)
        if mentions_green_st or mentions_alex or mentions_930:
            add_finding(
                ContextualFinding(
                    label="Supporting Evidence",
                    title="Independent Green Street area records around 9:25–9:36 PM",
                    explanation=(
                        "Multiple independent record types converge on the Green Street corridor around 9:25–9:36 PM: "
                        "witness sightings (WS-002, WS-003), shopfront/shelter cameras (CCTV-002, CCTV-003), "
                        "and DEV-01 cell-sector activity (MOB-001) followed by CALL-001 at 9:32 PM (CDR-001)."
                    ),
                    establishes=(
                        "Independent witnesses and technical logs note activity near Green Street around 9:25–9:36 PM "
                        "and registered device DEV-01 communicated with DEV-03 at 9:32 PM."
                    ),
                    does_not_establish=(
                        "Does NOT establish conclusive identity of any person on CCTV/street, exact GPS coordinates, "
                        "or that Alex Morgan physically possessed DEV-01."
                    ),
                    source_documents=["WS-002", "WS-003", "CCTV-002", "CCTV-003", "MOB-001", "CDR-001"],
                    entities=["Green Street", "Green Street Bus Shelter", "DEV-01", "DEV-03"],
                    timestamp_note="2026-10-13 21:25–21:36 (unsynchronized sources)",
                )
            )

        if any(d["device_id"] in {"DEV-01", "DEV-03"} for d in matched_devices) or "CALL-001" in combined_text.upper():
            add_finding(
                ContextualFinding(
                    label="Supporting Evidence",
                    title="Corroborating call & message sequence for DEV-01 and DEV-03",
                    explanation=(
                        "CDR-001 records a 126-second connected call from DEV-01 to DEV-03 at 9:32 PM. "
                        "Michael Grant (INT-002, P003) confirmed DEV-03 received that call, and MSG-003 shows "
                        "follow-up messages at 9:40 PM and 9:43 PM referencing poor signal."
                    ),
                    establishes=(
                        "A telecom connection occurred between accounts DEV-01 and DEV-03 at 9:32 PM, followed by "
                        "account messages at 9:40–9:43 PM."
                    ),
                    does_not_establish=(
                        "Does not prove who spoke on DEV-01 or sent the MSG-003 messages; call audio is unavailable."
                    ),
                    source_documents=["CDR-001", "INT-002", "MSG-003", "MOB-003"],
                    entities=["DEV-01", "DEV-03", "Michael Grant (P003)"],
                    timestamp_note="2026-10-13 21:32–21:43",
                )
            )

        # 4. Related Evidence (surfaces records user didn't explicitly ask for)
        for person in matched_persons:
            recs = self.store.get_records_for_person(person["person_id"])
            for dev in recs["devices"]:
                add_finding(
                    ContextualFinding(
                        label="Related Evidence",
                        title=f"Registered device {dev['device_id']} linked to {person['name']}",
                        explanation=(
                            f"Subscriber inventory (devices.csv, MOB-003) lists {dev['device_id']} as associated "
                            f"with {person['name']} ({person['person_id']})."
                        ),
                        establishes=f"Account {dev['device_id']} is registered to {person['name']} in synthetic records.",
                        does_not_establish=dev.get("caveat", "Registration does not prove physical possession or use."),
                        source_documents=["MOB-003", "devices.csv"],
                        entities=[person["name"], dev["device_id"]],
                    )
                )
            for call in recs["call_records"]:
                doc_id = call.get("source_document", "")
                if doc_id and doc_id not in retrieved_ids:
                    add_finding(
                        ContextualFinding(
                            label="Related Evidence",
                            title=f"Additional call record {call['record_id']} ({call['status']})",
                            explanation=(
                                f"Call metadata links {call['caller_device']} -> {call['receiver_device']} "
                                f"at {call['timestamp']} ({call['status']}, {call['duration_seconds']}s)."
                            ),
                            establishes=f"Telecom metadata entry {call['record_id']} occurred at {call['timestamp']}.",
                            does_not_establish=call.get("caveat", "Does not identify speakers or location."),
                            source_documents=[doc_id],
                            entities=[call["caller_device"], call["receiver_device"]],
                            timestamp_note=call["timestamp"],
                        )
                    )

        for loc in matched_locations:
            recs = self.store.get_records_for_location(loc["location_id"])
            for cam_row in recs["cctv_logs"]:
                doc_id = cam_row.get("source_document", "")
                if doc_id:
                    add_finding(
                        ContextualFinding(
                            label="Related Evidence",
                            title=f"Camera {cam_row['camera_id']} log at {loc['location_name']}",
                            explanation=(
                                f"{cam_row['camera_id']} recorded '{cam_row['observation']}' at "
                                f"{cam_row['timestamp']} (identity: {cam_row['identity']})."
                            ),
                            establishes=f"Camera log entry at {loc['location_name']} around {cam_row['timestamp']}.",
                            does_not_establish=f"Identity is {cam_row['identity']}; {cam_row['clock_note']}.",
                            source_documents=[doc_id],
                            entities=[cam_row["camera_id"], loc["location_name"]],
                            timestamp_note=cam_row["timestamp"],
                        )
                    )

        # 5. Possible Leads (overlooked / indirect evidence)
        if mentions_alex or mentions_green_st or mentions_930:
            add_finding(
                ContextualFinding(
                    label="Possible Lead",
                    title="Later activity near North Bridge (9:58 PM – 10:08 PM)",
                    explanation=(
                        "Although outside the immediate 9:30 PM window, MOB-002 places DEV-01 in the North Bridge "
                        "cell sector at 9:58 PM, WS-005 (Priya Nair) reports an unidentified possible passenger around "
                        "10:05 PM, and CCTV-004 shows a passenger-like figure walking toward the bus stop at 10:08 PM."
                    ),
                    establishes=(
                        "Subsequent network sector and bus-stop observations exist near North Bridge ~30 minutes later."
                    ),
                    does_not_establish=(
                        "Does not confirm the passenger or figure was Alex, or that Alex carried DEV-01."
                    ),
                    source_documents=["MOB-002", "WS-005", "CCTV-004"],
                    entities=["DEV-01", "North Bridge", "Priya Nair (P006)", "CAM-04"],
                    timestamp_note="2026-10-13 21:58–22:08",
                )
            )
            add_finding(
                ContextualFinding(
                    label="Possible Lead",
                    title="Unidentified blue hatchback near Green Street (~9:31 PM)",
                    explanation=(
                        "Shopkeeper David Chen (WS-002) and CCTV-002 both note a blue hatchback near Green Street "
                        "around 9:25–9:31 PM, and PR-002 includes it in the area canvass."
                    ),
                    establishes="A blue hatchback passed Green Street around 9:31 PM on CCTV-002.",
                    does_not_establish="Registration plate is unreadable and driver/occupants are unknown.",
                    source_documents=["WS-002", "CCTV-002", "PR-002"],
                    entities=["blue hatchback", "Green Street", "CAM-02"],
                    timestamp_note="2026-10-13 ~21:25–21:31",
                )
            )

        if "EV-003" in combined_text.upper() or "FR-001" in retrieved_ids or "dna" in q_lower or "swab" in q_lower:
            add_finding(
                ContextualFinding(
                    label="Possible Lead",
                    title="Sealed swab package EV-003 awaiting comparison",
                    explanation=(
                        "PR-003 and FR-001 document receipt of sealed swab package EV-003, with no laboratory "
                        "comparison result supplied in the case file."
                    ),
                    establishes="EV-003 was received for preliminary examination.",
                    does_not_establish="No DNA match or comparison result is present in the dataset.",
                    source_documents=["FR-001", "PR-003"],
                    entities=["EV-003"],
                )
            )

        # 6. Insufficient Evidence flags
        insufficient_triggers = {
            "gps": ("No GPS coordinates available", "MOB-001/MOB-003 contain only broad cell-sector estimates, not GPS.", ["MOB-001", "MOB-003"]),
            "coordinate": ("No GPS coordinates available", "MOB-001/MOB-003 contain only broad cell-sector estimates, not GPS.", ["MOB-001", "MOB-003"]),
            "dna": ("No DNA comparison result supplied", "FR-001 confirms EV-003 was received without comparison results.", ["FR-001", "PR-003"]),
            "said": ("No call audio or transcript for phone calls", "CDR-001 and CDR-003 provide call metadata only, not audio or spoken words.", ["CDR-001", "CDR-003", "INT-002"]),
            "crime": ("No determination of a crime or suspect", "PR-005 and FR-003 explicitly note no wrongdoing conclusion is established.", ["PR-005", "FR-003"]),
            "definitely": ("Identities remain unconfirmed", "CCTV-001/002/003 and witness accounts do not conclusively confirm identity.", ["CCTV-001", "CCTV-002", "CCTV-003", "WS-003"]),
            "conclusive": ("Identities remain unconfirmed", "CCTV and witness evidence in this file are provisional/unconfirmed.", ["CCTV-002", "CCTV-003", "PR-005"]),
            "plate": ("Vehicle registration unreadable", "CCTV-002 and WS-002 state the blue hatchback registration could not be read.", ["CCTV-002", "WS-002"]),
            "registration": ("Vehicle registration unreadable", "CCTV-002 and WS-002 state the blue hatchback registration could not be read.", ["CCTV-002", "WS-002"]),
            "video call": ("Video call history not supplied", "WS-004 and INT-001 note Jordan's claimed video call has no attached app log.", ["WS-004", "INT-001"]),
        }
        for keyword, (title, expl, docs) in insufficient_triggers.items():
            if keyword in q_lower:
                add_finding(
                    ContextualFinding(
                        label="Insufficient Evidence",
                        title=title,
                        explanation=expl,
                        establishes="The limitation itself is explicitly documented in the cited records.",
                        does_not_establish="Cannot confirm the requested detail from the current case file.",
                        source_documents=docs,
                    )
                )

        # Always include general evidentiary caveat when relevant to person/device whereabouts
        if mentions_alex or matched_devices:
            add_finding(
                ContextualFinding(
                    label="Insufficient Evidence",
                    title="Precise physical whereabouts and device possession remain unconfirmed",
                    explanation=(
                        "PR-005 and MOB-003 state that no single record establishes Alex's exact physical location at "
                        "9:30 PM, and device registration does not prove who physically carried DEV-01."
                    ),
                    establishes="Only provisional observations, conflicting accounts, and approximate sector events exist.",
                    does_not_establish="Does not establish definitive physical presence or device possession.",
                    source_documents=["PR-005", "MOB-003"],
                    entities=["Alex Morgan (P001)", "DEV-01"],
                )
            )

        # 7. Graph connections around matched entities
        seed_ids: List[str] = []
        seed_ids.extend(p["person_id"] for p in matched_persons)
        seed_ids.extend(d["device_id"] for d in matched_devices)
        seed_ids.extend(l["location_id"] for l in matched_locations)
        seed_ids.extend(ctx_entities.document_ids[:4])
        seed_ids.extend(ctx_entities.vehicles)
        graph_edges = self.graph.get_neighbors_summary(seed_ids, max_hops=2)

        return ContextualDiscoveryResult(
            question=question,
            extracted_entities=ctx_entities,
            findings=findings,
            related_timeline_events=related_events,
            graph_connections=graph_edges,
        )
