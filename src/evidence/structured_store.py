"""Structured CSV and relationship loader for exact forensic entity and timeline matching."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.utils.config import EVALUATION_DIR, STRUCTURED_DATA_DIR


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path).fillna("")


class StructuredEvidenceStore:
    """Loads structured forensic tables and resolves persons, devices, locations, and records."""

    def __init__(
        self,
        structured_dir: Path = STRUCTURED_DATA_DIR,
        evaluation_dir: Path = EVALUATION_DIR,
    ) -> None:
        self.structured_dir = Path(structured_dir)
        self.evaluation_dir = Path(evaluation_dir)

        self.persons = _safe_read_csv(self.structured_dir / "persons.csv")
        self.locations = _safe_read_csv(self.structured_dir / "locations.csv")
        self.devices = _safe_read_csv(self.structured_dir / "devices.csv")
        self.cctv_logs = _safe_read_csv(self.structured_dir / "cctv_logs.csv")
        self.call_records = _safe_read_csv(self.structured_dir / "call_records.csv")
        self.mobile_locations = _safe_read_csv(self.structured_dir / "mobile_locations.csv")
        self.events = _safe_read_csv(self.structured_dir / "events.csv")
        self.evidence_index = _safe_read_csv(self.structured_dir / "evidence_index.csv")
        self.document_index = _safe_read_csv(self.structured_dir / "document_index.csv")

        rel_path = self.evaluation_dir / "evidence_relationships.json"
        if rel_path.is_file():
            self.relationships: List[Dict[str, Any]] = json.loads(rel_path.read_text(encoding="utf-8"))
        else:
            self.relationships = []

        self.person_by_id: Dict[str, Dict[str, str]] = {
            str(r["person_id"]).strip(): {k: str(v).strip() for k, v in r.items()}
            for _, r in self.persons.iterrows()
        }
        self.location_by_id: Dict[str, Dict[str, str]] = {
            str(r["location_id"]).strip(): {k: str(v).strip() for k, v in r.items()}
            for _, r in self.locations.iterrows()
        }
        self.device_by_id: Dict[str, Dict[str, str]] = {
            str(r["device_id"]).strip(): {k: str(v).strip() for k, v in r.items()}
            for _, r in self.devices.iterrows()
        }

    def match_persons_in_text(self, text: str) -> List[Dict[str, str]]:
        """Find structured persons referenced by full name, first name, or person_id."""
        lower = text.lower()
        upper = text.upper()
        matched: List[Dict[str, str]] = []
        for pid, info in self.person_by_id.items():
            name = info.get("name", "")
            first_name = name.split()[0].lower() if name else ""
            if (
                pid.upper() in upper
                or (name and name.lower() in lower)
                or (first_name and len(first_name) >= 3 and first_name in lower)
            ):
                matched.append(info)
        return matched

    def match_devices_in_text(self, text: str) -> List[Dict[str, str]]:
        """Find structured devices referenced directly or via associated person."""
        upper = text.upper()
        matched: Dict[str, Dict[str, str]] = {}
        for dev_id, info in self.device_by_id.items():
            if dev_id.upper() in upper:
                matched[dev_id] = info
        for person in self.match_persons_in_text(text):
            pid = person["person_id"]
            for dev_id, info in self.device_by_id.items():
                if info.get("associated_person_id") == pid:
                    matched[dev_id] = info
        return list(matched.values())

    def match_locations_in_text(self, text: str) -> List[Dict[str, str]]:
        """Find structured locations referenced by name, partial landmark, or location_id."""
        lower = text.lower()
        upper = text.upper()
        matched: List[Dict[str, str]] = []
        for loc_id, info in self.location_by_id.items():
            name = info.get("location_name", "").lower()
            aliases = [name]
            if "apartment" in name:
                aliases.append("apartment")
            if "bus shelter" in name:
                aliases.append("bus shelter")
            if loc_id.upper() in upper or any(a and a in lower for a in aliases):
                matched.append(info)
        return matched

    def get_person_name(self, person_id: str) -> str:
        info = self.person_by_id.get(person_id.strip())
        return info["name"] if info else person_id

    def get_location_name(self, location_id: str) -> str:
        info = self.location_by_id.get(location_id.strip())
        return info["location_name"] if info else location_id

    def get_records_for_person(self, person_id: str) -> Dict[str, List[Dict[str, str]]]:
        """Collect all structured events, devices, calls, and mobile sector events tied to person_id."""
        pid = person_id.strip()
        devs = [d for d in self.device_by_id.values() if d.get("associated_person_id") == pid]
        dev_ids = {d["device_id"] for d in devs}

        events = [
            {k: str(v).strip() for k, v in r.items()}
            for _, r in self.events.iterrows()
            if str(r.get("person_id", "")).strip() == pid
        ]
        mobile = [
            {k: str(v).strip() for k, v in r.items()}
            for _, r in self.mobile_locations.iterrows()
            if str(r.get("device_id", "")).strip() in dev_ids
        ]
        calls = [
            {k: str(v).strip() for k, v in r.items()}
            for _, r in self.call_records.iterrows()
            if str(r.get("caller_device", "")).strip() in dev_ids
            or str(r.get("receiver_device", "")).strip() in dev_ids
        ]
        return {
            "devices": devs,
            "events": events,
            "mobile_locations": mobile,
            "call_records": calls,
        }

    def get_records_for_location(self, location_id: str) -> Dict[str, List[Dict[str, str]]]:
        """Collect CCTV, events, and mobile sector records associated with location_id."""
        lid = location_id.strip()
        loc_name = self.get_location_name(lid).lower()

        cctv = [
            {k: str(v).strip() for k, v in r.items()}
            for _, r in self.cctv_logs.iterrows()
            if str(r.get("location_id", "")).strip() == lid
        ]
        events = [
            {k: str(v).strip() for k, v in r.items()}
            for _, r in self.events.iterrows()
            if str(r.get("location_id", "")).strip() == lid
        ]
        mobile = [
            {k: str(v).strip() for k, v in r.items()}
            for _, r in self.mobile_locations.iterrows()
            if loc_name and loc_name.split()[0] in str(r.get("approximate_area", "")).lower()
        ]
        return {
            "cctv_logs": cctv,
            "events": events,
            "mobile_locations": mobile,
        }

    def get_document_metadata(self, document_id: str) -> Optional[Dict[str, str]]:
        if self.document_index.empty:
            return None
        matches = self.document_index[self.document_index["document_id"] == document_id]
        if matches.empty:
            return None
        row = matches.iloc[0]
        return {k: str(v).strip() for k, v in row.items()}
