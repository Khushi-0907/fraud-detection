# Fraud check: React frontend

React + TypeScript + Vite + Tailwind. It talks to the FastAPI service in the parent folder.

## Run locally

Needs Node.js 20 or newer (`node --version`).

```bash
# terminal 1, project root: start the API
python -m uvicorn api.main:app --reload

# terminal 2, this folder: start the frontend
npm install
npm run dev          # opens http://localhost:5173
```

If the API is somewhere else, copy `.env.example` to `.env` and change `VITE_API_URL`.

## Test and build

```bash
npm test             # 4 UI tests with a mocked API
npm run build        # type-checks, then writes dist/
```

## Deploy (free)

1. API: deploy the parent folder's `Dockerfile` (for example on Render). Set the environment variable
   `CORS_ORIGINS` to your frontend address, e.g. `https://fraud-check.vercel.app`.
2. Frontend: import the repo on Vercel or Netlify, set the root directory to `frontend`, and set
   `VITE_API_URL` to the API address. Build command `npm run build`, output folder `dist`.

Free API plans sleep when idle, so the first request can take a while. The UI shows a retry link and a clear error.
