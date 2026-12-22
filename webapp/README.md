# CochleAR Live Clinical QA Web App (`G3` / `G2b`)

Local offline FastAPI app serving live `G3` Gaussian Process (`0.6241 Gy`) and `G2b` Normalized Elastic Net (`0.6263 Gy`) inference with normalized conformal 80% upper bounds and DICOM ZIP extraction (`scripts/audit_geometry_dose_validation.py`).

## Run locally

```bash
PY=/home/jordinia/miniconda3/envs/aiim/bin/python
"$PY" webapp/build_artifacts.py
"$PY" -m uvicorn webapp.app:app --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765/`.

## Verify

```bash
/home/jordinia/miniconda3/envs/aiim/bin/python webapp/test_webapp.py
```

## Endpoints

- `GET /api/health`
- `GET /api/cohort`
- `POST /api/predict-case`
- `POST /api/predict-dicom`
- `GET /` (offline static UI)

`webapp/artifacts/` and `webapp/sample_uploads/` are gitignored.
