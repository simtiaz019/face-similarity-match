# Face Match API (Python)

Compare a base image against a testing image via cloud and local models. Includes OpenAI + Luxand, plus on-device matchers (face_recognition, DeepFace, InsightFace) when installed.

## Setup

```bash
# create & activate venv
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# install deps
pip install -r requirement.txt

# run
python server.py
# open http://localhost:3000
```

## Configure API keys

Set in `config.json` (preferred) or env vars:
- `openai_api_key` / `OPENAI_API_KEY` (optional `openai_model`, default `gpt-4o-mini`)
- `luxand_api_token` / `LUXAND_API_TOKEN`

Missing keys fall back to deterministic mock scores.

## Use the app

1) Base Image column: paste base64 (data URL or raw) or upload a file. Preview appears below.  
2) Testing Image column: paste base64 or upload a file. Preview aligns with the base.  
3) Click **Start matching**. The page scrolls to the results.  
4) View per-provider scores (and notes such as gender when available). `source` shows `live` or `mock`.

## How it works

- Frontend posts both images (base64 data URLs) to `/api/match`.
- Backend validates and calls:
  - OpenAI chat with images, age/grooming-aware prompt, returns similarity and rationale.
  - Luxand photo similarity.
  - Local matchers (`face_recognition`, `DeepFace`, `InsightFace`) if their dependencies are present.
- Results are returned as percentages; mock scores are used when keys/deps are missing.

## Notes

- Keep images under 5MB.
- Local matchers require their native dependencies (see `requirement.txt`); if unavailable, they return an error instead of a score.
