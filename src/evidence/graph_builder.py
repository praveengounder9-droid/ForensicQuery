"""NetworkX relationship graph across persons, devices, locations, vehicles, and documents."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx

from src.evidence.structured_store import StructuredEvidenceStore
from src.ingestion.loader import ForensicDocument


class ForensicKnowledgeGraph:
    """Builds and queries a MultiDiGraph of case entities and evidence provenance."""

    def __init__(
        self,
        store: Optional[StructuredEvidenceStore] = None,
        documents: Optional[Sequence[ForensicDocument]] = None,
    ) -> None:
        self.store = store or StructuredEvidenceStore()
        self.graph = nx.MultiDiGraph()
        self._build_graph(documents or [])

    def _add_node(self, node_id: str, node_type: str, label: str, **attrs: str) -> None:
        if not node_id:
            return
        if node_id not in self.graph:
            self.graph.add_node(node_id, node_type=node_type, label=label, **attrs)

    def _build_graph(self, documents: Sequence[ForensicDocument]) -> None:
        # Persons
        for pid, p in self.store.person_by_id.items():
            self._add_node(pid, "person", f"{p['name']} ({pid})", role=p.get("role", ""))

        # Locations
        for lid, loc in self.store.location_by_id.items():
            self._add_node(lid, "location", f"{loc['location_name']} ({lid})")

        # Devices
        for did, dev in self.store.device_by_id.items():
            self._add_node(did, "device", did, caveat=dev.get("caveat", ""))
            pid = dev.get("associated_person_id", "")
            if pid:
                self.graph.add_edge(
                    pid,
                    did,
                    relation="registered_to_account",
                    source_document="devices.csv",
                    confidence=dev.get("caveat", "Registration does not prove possession."),
                )

        # Call records
        for _, row in self.store.call_records.iterrows():
            caller = str(row.get("caller_device", "")).strip()
            receiver = str(row.get("receiver_device", "")).strip()
            doc_id = str(row.get("source_document", "")).strip()
            if caller and receiver:
                self.graph.add_edge(
                    caller,
                    receiver,
                    relation=f"call_{row.get('status', 'event')}",
                    source_document=doc_id,
                    confidence=str(row.get("caveat", "Call metadata only.")),
                    timestamp=str(row.get("timestamp", "")),
                )

        # Mobile network sector events
        for _, row in self.store.mobile_locations.iterrows():
            dev_id = str(row.get("device_id", "")).strip()
            area = str(row.get("approximate_area", "")).strip()
            doc_id = str(row.get("source_document", "")).strip()
            if dev_id and area:
                self._add_node(area, "network_sector", area)
                self.graph.add_edge(
                    dev_id,
                    area,
                    relation="network_sector_event",
                    source_document=doc_id,
                    confidence=str(row.get("caveat", "Broad cell-sector; not GPS.")),
                    timestamp=str(row.get("timestamp", "")),
                )

        # CCTV camera observations
        for _, row in self.store.cctv_logs.iterrows():
            cam_id = str(row.get("camera_id", "")).strip()
            lid = str(row.get("location_id", "")).strip()
            doc_id = str(row.get("source_document", "")).strip()
            if cam_id and lid:
                self._add_node(cam_id, "camera", cam_id)
                self.graph.add_edge(
                    cam_id,
                    lid,
                    relation="monitors_location",
                    source_document=doc_id,
                    confidence=str(row.get("clock_note", "")),
                    timestamp=str(row.get("timestamp", "")),
                )

        # Evidence relationships JSON
        for rel in self.store.relationships:
            src = str(rel.get("source", "")).strip()
            tgt = str(rel.get("target", "")).strip()
            relation = str(rel.get("relation", "related_to")).strip()
            doc_id = str(rel.get("source_document", "")).strip()
            conf = str(rel.get("confidence", "")).strip()
            if src and tgt:
                self._add_node(src, "entity", src)
                self._add_node(tgt, "entity", tgt)
                self.graph.add_edge(
                    src,
                    tgt,
                    relation=relation,
                    source_document=doc_id,
                    confidence=conf,
                )

        # Document cross-references
        for doc in documents:
            self._add_node(doc.document_id, "document", f"{doc.document_id}: {doc.title}")
            for rel_id in doc.related_records:
                self._add_node(rel_id, "document", rel_id)
                self.graph.add_edge(
                    doc.document_id,
                    rel_id,
                    relation="cross_references",
                    source_document=doc.document_id,
                    confidence="Explicitly listed in Related records",
                )

    def get_neighbors_summary(
        self,
        seed_nodes: Sequence[str],
        max_hops: int = 2,
    ) -> List[Dict[str, str]]:
        """Traverse undirected ego-graph around seed_nodes and return edge summaries."""
        undirected = self.graph.to_undirected()
        valid_seeds = [s for s in seed_nodes if s in undirected]
        if not valid_seeds:
            return []

        visited: Set[str] = set(valid_seeds)
        frontier: Set[str] = set(valid_seeds)
        for _ in range(max_hops):
            next_frontier: Set[str] = set()
            for node in frontier:
                next_frontier.update(undirected.neighbors(node))
            next_frontier -= visited
            visited |= next_frontier
            frontier = next_frontier

        edges_out: List[Dict[str, str]] = []
        seen_keys: Set[Tuple[str, str, str, str]] = set()
        for u, v, data in self.graph.edges(data=True):
            if u in visited and v in visited:
                rel = str(data.get("relation", "related_to"))
                src_doc = str(data.get("source_document", ""))
                conf = str(data.get("confidence", ""))
                key = (u, v, rel, src_doc)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                edges_out.append(
                    {
                        "source": self.graph.nodes[u].get("label", u),
                        "source_id": u,
                        "relation": rel,
                        "target": self.graph.nodes[v].get("label", v),
                        "target_id": v,
                        "source_document": src_doc,
                        "confidence": conf,
                    }
                )
        return edges_out
