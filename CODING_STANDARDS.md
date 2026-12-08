# DiveSign Coding Standards

## General Rules

1. Keep all repository documentation, code comments, docstrings, and commit messages in formal technical English without decorative icons or emojis.
2. Separate concerns strictly across `ml/` (data, preprocessing, model training/evaluation), `backend/` (API, orchestration, monitoring rules, persistence), and `frontend/` (UI rendering and state).
3. Never commit datasets, model weights, local databases, or secrets (`.env`) to Git.

## Python (`ml/` and `backend/`)

- Target Python 3.11+ with explicit type annotations on public functions and Pydantic models.
- Format and lint with Ruff (`ruff check .` and `ruff format .`).
- Validate new or changed logic with `pytest`.
- Use `pathlib.Path` for filesystem paths to keep Windows and Linux compatibility.
- Handle missing video streams, missing hand detections, and low-confidence predictions as explicit states rather than silent failures or forced labels.

## Frontend (`frontend/`)

- Keep components modular (video player/overlay, alert banner, preprocessing comparison, history table).
- Separate API/WebSocket client logic from presentation components.
- Lint with ESLint before merging changes.
