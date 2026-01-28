# Face Recognition Attendance System

Python stack with FastAPI backend + Streamlit frontend for face-based attendance, admin management, and CSV export.

## Features
- User enrollment with multiple face embeddings (store embeddings only).
- Face detection/recognition via `face-recognition` (dlib) + OpenCV.
- Auth: JWT bearer login + admin-only user management.
- Attendance: check-in/out with same-day duplicate guard, CSV export.
- Streamlit dashboard with live camera recognition, user CRUD, enrollment, attendance view/export.

## Quickstart
1. Create/activate a Python 3.10+ venv.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the API (from repo root):
   ```bash
   uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
   ```
4. Bootstrap first admin (once):
   ```bash
   curl -X POST "http://localhost:8000/api/auth/bootstrap" \
     -H "Content-Type: application/json" \
     -d '{"name":"Admin","username":"admin","password":"changeme"}'
   ```
5. Start Streamlit UI:
   ```bash
   streamlit run frontend/app.py
   ```
   The UI talks to the API at `API_URL` (env var, default `http://localhost:8000/api`).

## Notes
- Face recognition uses `face-recognition`/`dlib`; on Windows install the required build tools or use a prebuilt wheel.
- CORS allows localhost ports 8000/8501 by default; adjust in `backend/app/config.py`.
- Attendance CSV export is under `/api/attendance/export` (admin only).
- Store only embeddings, not raw images; keep `.env` for secrets/keys.
