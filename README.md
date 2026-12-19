# ForensicQuery – Ask Questions Across Evidence (FOR06)

An AI-powered forensic evidence retrieval, cross-document correlation, contradiction detection, and timeline reconstruction prototype built with **Streamlit**, **Sentence Transformers (`all-MiniLM-L6-v2`)**, **FAISS**, **spaCy**, **NetworkX**, **pandas**, and the **Google Gen AI SDK (Gemini)**.

> **Disclaimer:** All records in Case `FQ-2026-001` are fictional and synthetically authored for prototyping and evaluation. ForensicQuery never infers guilt, never establishes physical identity from unconfirmed CCTV or approximate cell-sector data, and abstains when evidence is insufficient.

---

## 1. Problem Statement

Investigative case files span heterogeneous, fragmented sources: police reports, witness statements, CCTV logs, mobile cell-sector extracts, call detail records, interviews, message transcripts, and forensic notes. Traditional keyword search misses cross-document links, timestamp discrepancies, and conflicting testimonies, while unconstrained LLMs risk hallucinating facts or overstating certainty.

**ForensicQuery** solves this by combining **evidence-grounded Retrieval-Augmented Generation (RAG)** with **Contextual Evidence Discovery**—automatically surfacing supporting records, potential contradictions, related entities, overlooked leads, and evidentiary gaps alongside every query.

---

## 2. Main Features

- **Evidence-Grounded RAG Q&A (`Ask ForensicQuery`)**: Hybrid semantic (`all-MiniLM-L6-v2` + FAISS) and forensic identifier retrieval paired with Gemini (`google-genai`), verified inline `[DOC-ID]` citations, expandable source excerpts, and strict abstention when evidence is missing.
- **Contextual Evidence Discovery**: Automatically surfaces cross-case findings beyond what the user explicitly asked for, labeled strictly as:
  - `Supporting Evidence`
  - `Potential Contradiction`
  - `Related Evidence`
  - `Possible Lead`
  - `Insufficient Evidence`
- **Entity & Relationship Graph**: `spaCy` + structured CSV matching (`persons.csv`, `devices.csv`, `locations.csv`, `call_records.csv`, `cctv_logs.csv`, `mobile_locations.csv`) visualized via `NetworkX` + `Plotly`.
- **Chronological Timeline Reconstruction**: Normalizes mixed 12-hour/24-hour timestamps, flags camera clock drift (e.g., `CAM-03` ~4 min fast), witness estimation uncertainty (±10–15 min), and conflicting whereabouts accounts.
- **Document Management & Incremental Indexing**: Browse documents by category, upload validated `.pdf`, `.txt`, and `.docx` files, deduplicate content, and incrementally update or rebuild the FAISS index.
- **Quantitative Evaluation**: Evaluates retrieval recall, MRR, contradiction detection, citation precision, answer alignment, and abstention F1 over `train`, `validation`, and held-out `test` splits.

---

## 3. Architecture & Model Approach

ForensicQuery **uses pretrained models and Retrieval-Augmented Generation (RAG)** rather than training or fine-tuning an LLM from scratch:

1. **Ingestion (`src/ingestion/`)**: Reads authoritative `.txt` case files (avoiding duplicate indexing of matching `.pdf` copies) and user-uploaded `.pdf`/`.txt`/`.docx` files via `PyMuPDF` and `python-docx`, preserving `document_id`, `case_id`, `document_type`, `date`, and `related_records`.
2. **Embeddings & Vector Store (`src/retrieval/`)**: Encodes overlapping chunks using pretrained `sentence-transformers/all-MiniLM-L6-v2` and stores L2-normalized vectors in a persistent `FAISS IndexFlatIP` index (`vector_store/`).
3. **Contextual Correlation (`src/evidence/`)**: Combines `spaCy` entity extraction, structured CSV lookup, `NetworkX` multi-hop graph traversal, and timestamp correlation.
4. **Grounded Generation (`src/rag/`)**: Sends only top retrieved passages + structured caveats to the configurable Gemini model via the official `google-genai` SDK (`gemini-3.5-flash-lite` by default), verifies every cited `[DOC-ID]`, and enforces abstention when proof is absent.

---

## 4. Technology Stack

- **Frontend**: Streamlit + Plotly
- **Language**: Python 3.11+
- **Document Processing**: PyMuPDF (`pymupdf`), `python-docx`, `pandas`
- **RAG & Vector Search**: `sentence-transformers` (`all-MiniLM-L6-v2`), `faiss-cpu`
- **LLM**: Google Gemini API via official `google-genai` SDK (configurable model)
- **NLP & Graph Intelligence**: `spaCy`, `NetworkX`, Python `datetime`
- **Testing**: `pytest`

---

## 5. Project Folder Structure

```text
HackDay_2.O/
├── app.py                          # Main Streamlit entry point
├── requirements.txt                # Python dependencies
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml                 # Dark forensic UI theme & Streamlit settings
├── src/
│   ├── ingestion/                  # Document loaders, validation, deduplication, chunker
│   ├── retrieval/                  # all-MiniLM-L6-v2 embedder, FAISS store, hybrid retriever
│   ├── rag/                        # google-genai client & grounded RAG answer generator
│   ├── evidence/                   # Structured CSV store, spaCy extractor, NetworkX graph, timeline, correlator
│   ├── evaluation/                 # Train/Val/Test benchmark evaluator
│   ├── ui/                         # Styles, cached session state, and 6 Streamlit page views
│   └── utils/                      # Config paths & secure GEMINI_API_KEY resolution
├── assets/                         # Static UI/documentation assets
├── data/
│   ├── ForensicQuery_Dataset/      # Extracted synthetic case FQ-2026-001 (documents, CSVs, splits)
│   └── uploads/                    # Uploaded evidence documents
├── vector_store/                   # Persisted FAISS index and chunk metadata (auto-built if absent)
└── tests/                          # pytest unit & integration tests
```

---

## 6. Installation & Local Execution

1. **Clone the repository and create a virtual environment**:
   ```bash
   git clone <your-github-repo-url>
   cd HackDay_2.O
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   # source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Dataset Setup**:
   The extracted synthetic dataset is located in `data/ForensicQuery_Dataset/` (from `ForensicQuery_Train_Validation_Test.zip`). On first launch, `app.py` automatically loads the 30 `.txt` documents and builds the FAISS index in `vector_store/` if not already cached.

---

## 7. API Key Configuration (Secure)

ForensicQuery reads `GEMINI_API_KEY` from Streamlit Secrets (`st.secrets["GEMINI_API_KEY"]`) and **never** stores, logs, or commits keys to source control.

### Local Development (Windows)
Create your global Streamlit secrets file outside the repository at:
`%USERPROFILE%\.streamlit\secrets.toml` (for example, `C:\Users\<username>\.streamlit\secrets.toml`)

```toml
GEMINI_API_KEY = "your-actual-gemini-api-key"
```

*(Note: ForensicQuery also checks `<workspace>\.streamlit\secrets.toml` and `<workspace_parent>\.streamlit\secrets.toml` as local fallbacks; `.streamlit/secrets.toml` is excluded by `.gitignore`.)*

### Launching Locally
```bash
streamlit run app.py
```

---

## 8. Running Tests & Evaluation

Run the automated `pytest` suite:
```bash
pytest -v
```

Inside the app, open **Page 6: Evaluation**:
- Tune retrieval/prompt parameters using `train` (27 questions) and `validation` (8 questions) only.
- Run the held-out `test` split (5 questions) once after freezing parameters.

---

## 9. GitHub & Streamlit Community Cloud Deployment

1. **Verify secrets are excluded**:
   ```bash
   git status
   ```
   Confirm no `secrets.toml` or `.env` files are staged.
2. **Push to GitHub**:
   ```bash
   git init
   git add .
   git commit -m "Initial ForensicQuery prototype"
   git branch -M main
   git remote add origin <your-github-repo-url>
   git push -u origin main
   ```
3. **Deploy on Streamlit Community Cloud**:
   - Connect your GitHub repository and select `app.py` as the main file path.
   - In **App Settings → Secrets**, add:
     ```toml
     GEMINI_API_KEY = "your-actual-gemini-api-key"
     ```
   - Deploy. The demonstration case (`FQ-2026-001`) preloads automatically on startup.

---

## 10. Known Limitations

- **Synthetic Small Corpus**: Case `FQ-2026-001` contains 30 documents and 40 total evaluation questions; metrics validate prototype behaviour rather than real-world generalization.
- **No Fine-Tuning**: Relies on pretrained `all-MiniLM-L6-v2` embeddings and Gemini zero-shot grounded prompting.
- **Approximate Telemetry & Unsynchronized Clocks**: Cell-sector records (`MOB-001`, `MOB-002`) are broad coverage areas rather than GPS, registration does not prove physical possession, and camera `CAM-03` may run ~4 minutes fast.
- **Public Demo Quota Guard**: A configurable session LLM call cap (default 30 calls/session) protects API quota when hosted publicly.
