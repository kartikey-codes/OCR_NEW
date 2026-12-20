# OCR_NEW

FastAPI service that extracts patient information from hospital discharge
PDFs using OCR (PaddleOCR) and a question-answering model
(`deepset/roberta-base-squad2`), guided by per-hospital keyword/attribute
lookups stored in `Keywords.xlsx` and `Attributes.xlsx`.

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the service

```bash
python app.py
```

The API listens on `http://127.0.0.1:8000`.

## Endpoints

- `GET /` — basic health check.
- `GET /health` — health check used for monitoring/smoke tests, returns
  `{"status": "ok"}`.
- `POST /extract-patient-info/` — extract requested attributes from an
  uploaded PDF (hospital code taken from the filename).
- `POST /extract-patient-info-optimized/` — same as above, but the requested
  attributes are looked up automatically from `Attributes.xlsx`.

## Tests

Run the test suite with:

```bash
pytest
```

The smoke test in `tests/test_health.py` imports the FastAPI `app` and calls
`GET /health`, so it requires the full set of dependencies in
`requirements.txt` to be installed (including PaddleOCR and the
transformers QA model, which are loaded at import time).
