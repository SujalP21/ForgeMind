# ForgeMind

An autonomous, multi-agent engineering platform designed to handle the entire software development lifecycle from requirements gathering to production deployment.

## Architecture Overview

The platform uses a swarm of specialized AI agents coordinated by LangGraph. It is split into two primary layers:

1. **Backend (FastAPI & LangGraph)**
   - Manages the orchestration graph, API endpoints, WebSocket streams, and persistent database state.
   - **Agent Swarm:** 13 specialized agents including Spec, Architect, Frontend, Backend, Reviewer, QA, Security, DevOps, Docs, Debug, and Deploy.
   - **Review Council:** A unique multi-agent consensus system where Reviewer, QA, Security, and DevOps agents vote on code quality before proceeding.
   - **Memory System:** Three-tier memory (working, project, long-term) using `pgvector` for semantic search.
   - **LLM Gateway:** Unified facade across Gemini, Anthropic, and OpenAI with built-in cost tracking.
   - **Sandboxing:** Isolated Docker execution environments for safe code testing.

2. **Frontend (Next.js)** *(Coming Soon)*
   - Provides a rich, dynamic dashboard for users to submit prompts, monitor agent progress in real-time, review code diffs, and approve deployments.

## Setup & Local Development

### Prerequisites
- Docker & Docker Compose
- Python 3.12+ (if running the backend directly)
- Node.js 20+ (for the frontend)

### Quick Start (Docker)

1. Clone the repository and configure your environment variables:
   ```bash
   cp .env.example .env
   # Edit .env and add your LLM API keys (e.g. GOOGLE_API_KEY)
   ```

2. Start the backend, database, and Redis via Docker Compose:
   ```bash
   docker-compose up --build
   ```
Linux:

export DOCKER_GID=$(stat -c '%g' /var/run/docker.sock)

docker compose up --build

Docker Desktop (Windows/macOS):

No configuration required.

3. The API will be available at `http://localhost:8000/docs`.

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
