# Campus Smart Service Assistant

Campus Smart Service Assistant through Optimized RAG and Knowledge Graph Integration is a UKM Final Year Project. This repository contains the D5 local development prototype for Configuration A (dense retrieval).

The student interface accepts English or Bahasa Melayu questions about undergraduate academic information. The backend retrieves approved UKM PDF passages using BGE-M3 and ChromaDB, sends the eligible passages to DeepSeek Flash, and returns the answer with source citations.

## 1. Project structure

```text
campus-assistant/
├── app/
│   ├── main.py                 # FastAPI application and POST /ask
│   ├── schemas.py              # D4 request, response and PDF manifest models
│   ├── config.py               # Local settings and baseline parameters
│   ├── ingest.py               # Offline PDF validation, extraction and indexing
│   ├── embeddings.py           # BGE-M3 dense vector generation
│   ├── storage.py              # ChromaDB and SQLite snapshot metadata/audit
│   ├── retrieval.py            # Configuration A cosine retrieval
│   ├── generation.py           # Rights check, prompts and DeepSeek client
│   ├── templates/index.html    # Jinja2 student interface
│   └── static/                 # CSS and JavaScript
├── data/
│   ├── README.md
│   └── sources.example.json    # Empty manifest template
├── tests/test_baseline.py       # Tests using isolated synthetic fixtures
├── requirements.txt            # Runtime dependencies
├── requirements-dev.txt        # Test dependencies
├── .env.example
├── .gitignore
└── AGENTS.md
```

Local files such as `data/raw/`, `data/sources.json`, `data/runtime/`, `.venv/`, `.cache/`, `.tools/` and `.env` are ignored by Git. SQLite stores the active corpus index pointer, source manifest metadata and request audit rows. ChromaDB stores passage text, provenance and embeddings.

The current SQLite operations use Python's standard `sqlite3` module for the limited D5 snapshot and audit tables. The proposed SQLAlchemy/PostgreSQL expansion in D4 is deferred until the broader metadata and administration modules are developed.

## 2. Environment and local startup

The original local implementation was installed with Python **3.12.16** on Windows. The dependency versions are the versions actually installed and exercised in that environment. Python 3.12 is recommended for reproducing this setup.

Open PowerShell in the repository. If the local `.venv` already exists, continue to the API key configuration and startup commands.

For a fresh environment with Python 3.12 installed:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

Alternatively use uv with Python 3.12:

```powershell
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements-dev.txt
```

The initial implementation uses CPU inference by default. The first BGE-M3 model load downloads the checkpoint into `.cache/huggingface`; the 1024-dimensional model is large, so allow sufficient disk space and network time. If CUDA-compatible PyTorch and the laptop GPU are later verified together, `EMBEDDING_DEVICE=cuda` can be configured. CPU and GPU performance have not been benchmarked here.

### Configure DeepSeek

If `.env` does not exist:

```powershell
Copy-Item .env.example .env
```

Open `.env` locally and fill the `DEEPSEEK_API_KEY` value with your own DeepSeek API key. Keep the key in the local environment. The OpenAI-compatible Python SDK is used solely to call `https://api.deepseek.com` with `model=deepseek-flash`.

### Start the application

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000> for the student chat and <http://127.0.0.1:8000/docs> for the FastAPI interface documentation. Without an active corpus index, `/ask` returns a no-evidence message and an empty source list without making an LLM request. Once there is eligible evidence, an absent API key or unavailable provider produces HTTP 503.

## 3. Approved campus PDF ingestion

Before indexing, the student developer must verify official origin, academic version, research/local-storage rights and whether relevant excerpts can be sent to DeepSeek. The manifest records the operator's checks. A public URL alone does not establish permission. Documents with `rights_verified=false` are rejected, and documents with `llm_allowed=false` are excluded from student answer context. Private, personal and interview material must not be placed in the UKM corpus.

### Files required from the D4 corpus registry

No approved UKM PDFs were provided with the implementation task. Start with these academic sources after confirming their rights and versions:

| D4 ID | Candidate official material |
|---|---|
| C01 | [FTSM Undergraduate Guidebook 2025/2026](https://ftsm.ukm.my/v6/public/assets/file/prasiswazah/buku-panduan-prasiswazah-2025-2026.pdf) (English/Malay PDF) |
| C02 | [FTSM APEL.C course proformas](https://www.ukm.my/apel/en/course-list-faculty-of-information-science-and-technology/) (linked PDFs from official directory) |
| C03 | [UKM Undergraduate Studies Regulations 2024, English PDF](https://www.ukm.my/akademik/wp-content/uploads/2025/07/REGULATIONS-UNIVERSITI-KEBANGSAAN-MALAYSIA-UNDERGRATE-STUDIES-2024-02072025.pdf) |
| C04 | [UKM Undergraduate Studies Regulations 2024, Malay PDF](https://www.ukm.my/akademik/wp-content/uploads/2025/06/PERATURAN-PERATURAN-UNIVERSITI-KEBANGSAAN-MALAYSIA-PENGAJIAN-SARJANA-MUDA-2024-06062025.pdf) |
| C05 | [Undergraduate Student Policy / Credit Transfer Collection](https://www.ukm.my/akademik/pelajar-prasiswazah/) |
| C06 | [Academic Circulars 2026](https://www.ukm.my/akademik/pekeliling-akademik-tahun-2026-academic-circular-2026/) |
| C07 | [Academic Circulars 2025](https://www.ukm.my/akademik/pekeliling-akademik-tahun-2025-academic-circular-2025/) where still applicable |
| C08 | [Citra Education Course Structure 2025/2026](https://www.ukm.my/citra/eng/structure-of-citra-education-courses/) |
| C09 | [Registration and Examination Unit](https://www.ukm.my/akademik/registration-and-examination-unit/) |

These URLs are the candidate locations recorded in D3 Appendix A and carried into D4. Their availability, currency and permissions need to be checked before importing. Capture source-derived PDFs where appropriate and preserve original URLs and dates.

The academic XLSX records and Sun's licensed interview JSON form separate later ingestion tasks. Sun's data belongs only to `software_engineering_interview` and is outside `/ask`.

### Prepare the local manifest

1. Create `data/raw/` and place only the approved text-extractable PDFs inside it.
2. Copy `data/sources.example.json` to `data/sources.json` and populate its `sources` array for the complete corpus snapshot.
3. Record source metadata for every document. The following is an illustrative **unapproved placeholder**, intentionally rejected until actual field values and rights decisions are entered.

```json
{
  "corpus_id": "ukm_public",
  "sources": [
    {
      "source_id": "C01",
      "file": "raw/replace-with-approved-file.pdf",
      "title": "Replace with actual official document title",
      "source_url": "https://example.invalid/replace-with-official-url",
      "publisher": "Replace with official publisher",
      "language": "mixed",
      "version": "Replace with verified version",
      "academic_session": null,
      "licence": "Record verified rights or permission terms",
      "rights_verified": false,
      "llm_allowed": false,
      "rights_reviewed_on": "2026-12-23",
      "collected_at": "2026-12-23",
      "converted_from_html": false,
      "printed_pages": {}
    }
  ]
}
```

Use the actual rights review and collection dates. `file` is relative to the manifest directory. The PDF limit is 25 MB per file. Encrypted and image-only PDFs are rejected. Physical page numbers start at 1. Use `printed_pages` for independently checked PDF-to-printed page mappings, e.g. `{"6": "1"}`. When no printed label is available, the response uses `null`.

After the source review, run the offline importer:

```powershell
.\.venv\Scripts\python.exe -m app.ingest --manifest data/sources.json
```

The command creates an independent ChromaDB collection and validates the chunk count before publishing a new active index version in SQLite. Each run rebuilds a full corpus from the manifest, rather than incrementally appending to the previous snapshot. Former versions remain locally available for future controlled evaluation/recovery. A failed extraction or index build leaves the previous published version active. Run imports as a controlled local operation, one at a time.

## 4. Configuration A algorithm

1. Offline extraction uses PyMuPDF and PyMuPDF4LLM Markdown output. It removes repeated page-margin lines where detectable and retains heading paths, table text, page numbers and source metadata.
2. The BGE-M3 tokenizer provides actual token offsets. Sections split at headings; long sections prefer newline boundaries in the D4 400–512 token range, with 64-token overlap. Short or final passages can be smaller. The current parameters are initial settings for later pilot assessment.
3. BGE-M3 (`BAAI/bge-m3`, revision `5617a9f61b028005a4858fdac845db406aefb181`) generates normalized dense 1024-dimensional vectors. ChromaDB stores them in an isolated, versioned `ukm_public` cosine collection.
4. The `/ask` request is validated, then the query receives a BGE-M3 dense embedding. The retriever obtains up to five nearest eligible UKM passages. The `dense_cosine` score is `1 - cosine_distance`.
5. The generation module rechecks corpus identity and both permissions, assembles only retrieved passages with numbered source identifiers, and calls DeepSeek Flash. It prompts the model to abstain if evidence is insufficient and validates that returned source references refer to the selected passages. Citation-number validation does not establish factual correctness; human checking remains part of the later evaluation.
6. The response includes `answer`, `sources`, `configuration`, and a UUID `request_id`. Audit rows capture the request ID, corpus, configuration, latency, cited-source count and HTTP status without raw prompts or credentials.

The baseline uses top-five dense retrieval as a starting point. No experimental similarity threshold, hybrid ranks, re-ranking or KG enrichment has been selected yet. Retrieval and answer-level effectiveness are still to be measured on the frozen gold dataset.

## 5. API contract

`POST /ask` accepts JSON as specified by D4 Table 5.3. It always searches the server-controlled `ukm_public` corpus.

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask `
  -ContentType 'application/json' `
  -Body '{"query":"What are the undergraduate graduation requirements?","language":"en","configuration":"A"}'
```

| Field | Current contract |
|---|---|
| `query` | Required string, 1–500 characters after trimming whitespace |
| `language` | Optional `auto` (default), `en`, `ms` |
| `configuration` | Optional `A` (default) for D5. Future B–D overrides are rejected with 422 until implemented. |
| `answer` | Grounded answer or no-evidence message |
| `sources` | Array of `{id, title, url, pdf_page, printed_page, location, academic_session}` |
| `configuration`, `request_id` | Executed configuration and unique UUID |

HTTP 200 covers a successful answer or insufficient evidence, 400 malformed JSON, 422 invalid fields, and 503 an unavailable retrieval/generation dependency. `sources` is empty when evidence is insufficient. `POST /retrieve`, token authentication and the interview corpus are reserved for their later implementation under D4 Table 5.4.

## 6. Development status against D4

| Requirement | D5 state |
|---|---|
| FR-01, FR-03 / D4 5.2 | Student UI, input validation, language selector, answer/source rendering, status and request ID implemented. |
| FR-02 / D4 5.4.1 | `/ask` and the DeepSeek generation client implemented. A live end-to-end API call succeeded using an isolated synthetic PDF; approved UKM questions still require corpus verification. |
| FR-06, FR-07 / D4 2.3, 4.1 | Controlled offline PDF validation, Markdown extraction, chunking, checksums, rights metadata and page provenance implemented for this phase. Official corpus and complex-table pilots remain pending. |
| FR-09, FR-11 / D4 4.1 | BGE-M3 + ChromaDB dense Configuration A implemented and tested with synthetic fixtures. |
| FR-18 / D4 5.4.3 | No-evidence, validation and dependency error states implemented. |
| NFR-05, NFR-07, NFR-08 / D4 2.4, 3.4 | Source provenance, corpus and rights gating, staged publication and validation tested in the D5 PDF path. Broader security and ingestion testing remain to be performed later. |

Later work includes XLSX ingestion, Configuration B (BM25 and RRF), C (cross-encoder), D (verified Neo4j graph), authenticated `/retrieve`, Sun's JSON import, administrator upload/authentication and document management, user feedback, Redis, gold questions and the complete evaluation, Docker and cloud deployment. The current architecture separates ingestion, retrieval, generation, storage and web interfaces so those features can build on the same baseline.

This is a reasonable approximately 15–20% implementation milestone based on the D4 development phases, rather than an experimentally measured completion fraction. A live demonstration with approved UKM PDF data and the actual DeepSeek service is still needed to substantiate the D5 end-to-end baseline.

## 7. Tests and manual verification

Run the tests from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The integration tests generate temporary documents explicitly marked `TEST ONLY` about a fictional institution. They exercise the actual PDF parser, BGE-M3 and ChromaDB. DeepSeek responses are controlled by test doubles or a mock HTTP transport; the tests never call the live paid endpoint. No test documents are added to the student index. The real campus corpus and evaluation dataset remain uncollected.

### Observed development checks

| Check | Actual result |
|---|---|
| Python package compatibility | `uv pip check` checked 116 installed packages, all compatible. |
| BGE-M3 warm-up | Real model successfully encoded a test sentence into 1024 dimensions. |
| Baseline pytest suite | **16 passed in 26.15 seconds** on the local Python 3.12.16 environment (Hugging Face offline cache). |
| PDF/ChromaDB integration | Real extraction, dense indexing and similarity ranking across synthetic PDF passages, page provenance, Markdown table retention, and preservation of the published snapshot after a simulated stage failure. |
| DeepSeek SDK | Mock HTTP transport verified the DeepSeek endpoint, Flash model identifier, authentication header and request serialization. |
| Live integrated smoke test | A separate isolated synthetic PDF was extracted, embedded and indexed with real BGE-M3/ChromaDB. `POST /ask` then invoked `deepseek-flash` using the configured API key and returned HTTP 200 with the expected test-only prerequisite assertion, a valid `[Source 1]` reference, PDF page 1 and Configuration A. Request ID: `388d8b57-3fa8-4760-bee3-6ff8df3adf76`. The synthetic corpus remains outside the normal student index. |
| Web/API | Real Uvicorn HTTP service and Chrome verified the desktop page, JavaScript question submission, empty-evidence response, 422 invalid request, synthetic source card rendering and mobile viewport width. |
| Version control | The existing GitHub repository was cloned empty. The source tree was checked before its initial commit; the ignore rules exclude credentials, datasets, the model cache, the local virtual environment and screenshots. |

Two authentic local browser screenshots are saved in the ignored `screenshots/` directory: the initial student page and the no-evidence response. Both depict the real running application with an empty index. A grounded UKM answer screenshot requires importing approved UKM documents. The configured DeepSeek key has passed the live synthetic smoke test.

For the live D5 demonstration:

1. Verify and import at least one text-extractable official PDF, and check the CLI's published chunk count. Record the source version and page used for verification.
2. Configure the real DeepSeek key locally and launch Uvicorn. Visit the student chat.
3. Submit a specific English question whose answer is present on a known PDF page. Verify each response claim and citation against that original page and open the official source link.
4. Repeat with a Malay question and set the language selector to Bahasa Melayu. Check the answer language and evidence.
5. Test a question without sufficient evidence, e.g. an out-of-scope library question. Confirm the UI returns the no-evidence notice and empty sources. Test blank/oversize inputs through the API and check HTTP 422.
6. Temporarily remove the API key from the running environment and restart to test HTTP 503 with an answerable query. Restore the key locally and restart.

### Suggested authentic D5 screenshots

- Uvicorn startup in PowerShell and the initial student chat page with the language selector and Configuration A.
- Offline import command and its actual published chunk count, using approved official documents.
- One actual grounded English `/ask` answer with its source citations, page and request ID shown in the browser.
- A Malay query or a no-evidence/validation case showing the prototype's handling of missing evidence.
- FastAPI Swagger UI showing `/ask` and an actual successful or validation response; do not expose the API key.
- Actual pytest terminal result, with test-only data and mock-provider scope identified in the caption.

## 8. Implementation references

- [BAAI/bge-m3 model card](https://huggingface.co/BAAI/bge-m3)
- [DeepSeek Chat Completions API](https://api-docs.deepseek.com/api/create-chat-completion/)
- [ChromaDB documentation](https://docs.trychroma.com/)
- D3 Requirements Analysis and Specification and D4 Design Specification supplied by the student, especially D4 Tables 1.1, 2.1, 4.1 and 5.3.
