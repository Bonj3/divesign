# Frontend (`frontend/`)

React 19 + TypeScript + Vite web dashboard for underwater diver hand-gesture monitoring, bounding-box and confidence overlays, side-by-side Gray-World/CLAHE luminance histogram comparison, priority alert banners, and detection history filtering/CSV export.

## Local Development

```bash
cd frontend
npm install
npm run dev
```

By default the dashboard connects to `http://127.0.0.1:8000` (override via `VITE_API_BASE_URL`).

## Quality Checks

```bash
cd frontend
npm test -- --run
npm run lint
npm run build
```
