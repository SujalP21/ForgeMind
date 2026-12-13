# ForgeMind

An autonomous, multi-agent engineering platform designed to handle the entire software development lifecycle from requirements gathering to production deployment.

## Architecture Overview

The platform uses a swarm of specialized AI agents coordinated by LangGraph. It is split into two primary layers:

1. **Backend (FastAPI & LangGraph)**
   - Manages the orchestration graph, API endpoints, WebSocket streams, and persistent database state.
   - **Agent Swarm:** Specialized agents include Spec, Architect, Frontend, Backend, Reviewer, QA, Security, DevOps, Docs, Debug, and Deploy.
   - **Review Council:** A unique multi-agent consensus system where Reviewer, QA, Security, and DevOps agents vote on code quality before proceeding.
   - **Memory System:** Three-tier memory (working, project, long-term) using `pgvector` for semantic search.
   - **LLM Gateway:** Unified facade across Gemini, Anthropic, and OpenAI with built-in cost tracking.
   - **Sandboxing:** Isolated Docker execution environments for safe code testing.

2. **Frontend (Next.js)**
   - Register or sign in, submit a project, follow its status, approve a model or deployment, and open the verified local preview.

## Setup & Local Development

### Prerequisites
- Docker & Docker Compose
- Python 3.12+ (if running the backend directly)
- Node.js 22 (for the frontend)

### Quick Start (Docker)

1. Clone the repository and configure your environment variables:
   ```bash
   cp .env.example .env
   # Edit .env and add your LLM API keys (e.g. GOOGLE_API_KEY)
   ```

2. Build the sandbox and browser images, then start the platform. The project workspace uses Docker volume subpaths, so the backend requires a Docker daemon with volume subpath support.

   ```bash
   docker compose --profile tools build sandbox browser
   docker compose up --build
   ```

3. Open the dashboard at `http://localhost:3000` and the API reference at `http://localhost:8000/docs`. The preview URL opens on the Docker host. Add administrator user UUIDs to the `ADMIN_USER_IDS` JSON array to allow edits to shared agent settings.

Project submission and its workflow command commit in one PostgreSQL transaction. Each API process starts a worker that claims a single command at a time. A restarted worker resumes outstanding work from LangGraph checkpoints. Project owners can save GitHub and Vercel tokens through the authenticated token endpoint.

### Running Locally (Without Docker)

1. Start just the dependencies (PostgreSQL and Redis):
   ```bash
   docker-compose up db redis -d
   ```

2. Set up the Python virtual environment:
   ```bash
   cd backend
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Run Alembic migrations to initialize the database schema:
   ```bash
   alembic upgrade head
   ```

4. Start the FastAPI application:
   ```bash
   uvicorn app.main:app --reload
   ```

## Workflow

1. **Planning:** User submits a prompt. The Spec Agent clarifies requirements. The Architect Agent designs the system and file tree.
2. **Code Gen:** Frontend and Backend agents work in parallel based on the architecture.
3. **Review:** The Review Council checks the code for bugs, security issues, and architectural compliance. Rejected code loops back for fixes.
4. **Testing:** Code is executed in an isolated Docker sandbox. Failures trigger the Debug Agent.
5. **Deployment:** Docs are generated, code is committed to GitHub, and optionally deployed to Vercel (pending human approval).

## Verification

The `Verify ForgeMind` GitHub Actions workflow builds the sandbox and browser images, migrates a dedicated pgvector database, runs the backend tests, builds the dashboard, and runs Playwright. Its model fixture supplies deterministic application files. PostgreSQL, Docker execution, browser verification and authentication run normally. The restart scenario restarts only the verification API.

To repeat locally, build the sandbox and browser images as above. With ports 8000 and 3100 available, run:

```bash
docker compose -f backend/tests/e2e/compose.yml up --build --wait -d
docker compose -f backend/tests/e2e/compose.yml exec -T api python -m pytest -q
cd frontend
npm ci
npm run build
npx playwright install chromium
npx playwright test
```
