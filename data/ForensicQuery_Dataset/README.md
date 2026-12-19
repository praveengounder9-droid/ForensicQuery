# ForensicQuery Synthetic Dataset — FQ-2026-001

## Purpose
A fictional, interconnected forensic case corpus for prototyping and evaluating:
- RAG document retrieval
- Cross-document question answering
- Citation and excerpt generation
- Contextual evidence discovery
- Timeline construction
- Contradiction detection
- Abstention when evidence is insufficient

## Important
Every person, event, record, device, location and document in this package is fictional and synthetically authored. It is not a real police case and must not be used as real investigative evidence. The dataset is intentionally ambiguous. Do not infer guilt or treat approximate network-sector data as GPS or proof of a person's presence.

## Contents
- `documents/`: 30 human-readable TXT documents and matching PDFs.
- `structured_data/`: CSV tables for people, locations, devices, CCTV, calls, mobile events, event timeline, evidence and document index.
- `evaluation/questions.json`: 40 evaluation questions with expected answers, supporting document IDs and abstention labels.
- `evaluation/evidence_relationships.json`: starter relationships for graph/correlation features.

## Suggested ingestion
1. Read all TXT files (or PDFs) and preserve `Document ID`, case ID and relative file path as metadata.
2. Split text into chunks (e.g. 400–700 tokens with 50–100 token overlap).
3. Store metadata with each chunk: `case_id`, `document_id`, `document_type`, `date`, `page` if available.
4. Embed chunks and index them in FAISS or Chroma.
5. At query time, retrieve passages, then run structured matching over CSV records and relationship data.
6. Return direct answer, related findings, uncertainty/contradictions and citations to source documents.
7. Abstain when the evidence is missing or does not support a conclusion.

## Evaluation
Use `questions.json` as a starter gold set. For each answer, check:
- answer correctness
- whether all required supporting document IDs were retrieved
- citation correctness
- whether abstention was triggered for unanswerable questions
- whether uncertainty language was preserved

## Data dictionary (selected)
- `persons.csv`: synthetic people and roles.
- `locations.csv`: fictional locations.
- `devices.csv`: device/account associations with caveats.
- `cctv_logs.csv`: timestamped observations and identity confidence.
- `call_records.csv`: call metadata; no call content.
- `mobile_locations.csv`: broad approximate network-area events, not GPS.
- `events.csv`: normalized event timeline.
- `evidence_index.csv`: evidence item register.
- `document_index.csv`: document metadata and file paths.

## Note on timestamps
All timestamps are local fictional times on 2026-10-13 unless stated otherwise. Camera CAM-03 may be approximately four minutes fast. Some witness times are estimates. Preserve these limitations in any timeline.
