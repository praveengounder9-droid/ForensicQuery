"""spaCy-powered entity extraction enriched with structured forensic rules and regex patterns."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import spacy
from spacy.language import Language

from src.evidence.structured_store import StructuredEvidenceStore

PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b")
DOC_ID_RE = re.compile(r"\b(?:PR|WS|CCTV|MOB|CDR|INT|MSG|FR|ADD)-\d{3}\b", re.IGNORECASE)
DEVICE_ID_RE = re.compile(r"\b(?:DEV|CAM)-\d{2,3}\b", re.IGNORECASE)
EVIDENCE_ID_RE = re.compile(r"\bEV-\d{3}\b", re.IGNORECASE)
TIME_RE = re.compile(
    r"\b(?:[01]?\d|2[0-3]):[0-5]\d(?:\s?[AP]M)?\b|\b\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2})?\b",
    re.IGNORECASE,
)
VEHICLE_RE = re.compile(
    r"\b(?:blue|red|black|white|silver|grey|gray|green|dark)\s+"
    r"(?:hatchback|sedan|suv|car|van|truck|vehicle|coupe)\b",
    re.IGNORECASE,
)


@dataclass
class ExtractedEntities:
    """Normalized entity mentions extracted from a question or document."""

    persons: List[str] = field(default_factory=list)
    locations: List[str] = field(default_factory=list)
    devices: List[str] = field(default_factory=list)
    vehicles: List[str] = field(default_factory=list)
    phone_numbers: List[str] = field(default_factory=list)
    dates_times: List[str] = field(default_factory=list)
    document_ids: List[str] = field(default_factory=list)
    evidence_ids: List[str] = field(default_factory=list)
    spacy_entities: List[Tuple[str, str]] = field(default_factory=list)


def _build_spacy_pipeline(store: StructuredEvidenceStore) -> Language:
    """Build a lightweight spaCy pipeline with a domain-seeded EntityRuler."""
    try:
        nlp = spacy.load("en_core_web_sm")
    except Exception:
        nlp = spacy.blank("en")

    if "entity_ruler" in nlp.pipe_names:
        ruler = nlp.get_pipe("entity_ruler")
    else:
        before_pipe = "ner" if "ner" in nlp.pipe_names else None
        ruler = nlp.add_pipe("entity_ruler", before=before_pipe)

    patterns: List[Dict[str, object]] = []
    for _, row in store.persons.iterrows():
        name = str(row.get("name", "")).strip()
        pid = str(row.get("person_id", "")).strip()
        if name:
            patterns.append({"label": "PERSON", "pattern": name})
            first = name.split()[0]
            if len(first) >= 3:
                patterns.append({"label": "PERSON", "pattern": first})
        if pid:
            patterns.append({"label": "PERSON_ID", "pattern": pid})

    for _, row in store.locations.iterrows():
        loc = str(row.get("location_name", "")).strip()
        lid = str(row.get("location_id", "")).strip()
        if loc:
            patterns.append({"label": "LOC", "pattern": loc})
        if lid:
            patterns.append({"label": "LOCATION_ID", "pattern": lid})

    for _, row in store.devices.iterrows():
        dev = str(row.get("device_id", "")).strip()
        if dev:
            patterns.append({"label": "DEVICE", "pattern": dev})

    for _, row in store.cctv_logs.iterrows():
        cam = str(row.get("camera_id", "")).strip()
        if cam:
            patterns.append({"label": "DEVICE", "pattern": cam})

    if patterns:
        ruler.add_patterns(patterns)
    return nlp


class ForensicEntityExtractor:
    """Extracts forensic entities using spaCy EntityRuler + NER + deterministic regexes."""

    def __init__(self, store: Optional[StructuredEvidenceStore] = None) -> None:
        self.store = store or StructuredEvidenceStore()
        self.nlp = _build_spacy_pipeline(self.store)

    def extract(self, text: str) -> ExtractedEntities:
        if not text or not text.strip():
            return ExtractedEntities()

        doc = self.nlp(text)
        spacy_ents: List[Tuple[str, str]] = [(ent.text.strip(), ent.label_) for ent in doc.ents]

        persons: List[str] = []
        for p in self.store.match_persons_in_text(text):
            if p["name"] not in persons:
                persons.append(p["name"])
        for ent_text, label in spacy_ents:
            if label == "PERSON" and ent_text not in persons:
                # Canonicalize first-name match if possible
                matched = self.store.match_persons_in_text(ent_text)
                if matched:
                    for m in matched:
                        if m["name"] not in persons:
                            persons.append(m["name"])
                else:
                    persons.append(ent_text)

        locations: List[str] = []
        for loc in self.store.match_locations_in_text(text):
            if loc["location_name"] not in locations:
                locations.append(loc["location_name"])
        for ent_text, label in spacy_ents:
            if label in {"LOC", "GPE", "FAC"} and ent_text not in locations:
                locations.append(ent_text)

        devices = sorted({m.upper() for m in DEVICE_ID_RE.findall(text)})
        vehicles = sorted({m.lower() for m in VEHICLE_RE.findall(text)})
        phones = sorted({m.strip() for m in PHONE_RE.findall(text)})
        dates_times = []
        for m in TIME_RE.findall(text):
            val = m.strip()
            if val not in dates_times:
                dates_times.append(val)
        doc_ids = sorted({m.upper() for m in DOC_ID_RE.findall(text)})
        ev_ids = sorted({m.upper() for m in EVIDENCE_ID_RE.findall(text)})

        return ExtractedEntities(
            persons=persons,
            locations=locations,
            devices=devices,
            vehicles=vehicles,
            phone_numbers=phones,
            dates_times=dates_times,
            document_ids=doc_ids,
            evidence_ids=ev_ids,
            spacy_entities=spacy_ents,
        )
