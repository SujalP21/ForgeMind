# System Architecture: Autonomous Multi-Agent Software Engineering Platform

> **Version:** 2.0 — Production-Grade Architecture  
> **Last Updated:** 2026-06-05  
> **Status:** Draft — Pending Review  
> **Scope:** Simple web applications (HTML/CSS/JS + Node.js) → scalable to complex multi-stack projects  
> **Previous:** [v1.0 MVP Architecture](./architecture-v1.md)

---

## Changelog from v1.0

| Area | v1.0 (MVP) | v2.0 (Production-Grade) | Rationale |
|---|---|---|---|
| Backend | Express.js (Node.js) | **FastAPI (Python)** | Native async, Pydantic validation, Python ML/AI ecosystem alignment |
| Database | MongoDB | **PostgreSQL + pgvector** | ACID transactions, relational integrity, vector search built-in |
| Orchestration | Custom BullMQ DAG | **LangGraph** state machine + Celery workers | Graph-based agent orchestration with checkpointing, human-in-the-loop |
| Agent architecture | 5 flat pipeline agents | **13 specialized agents** with Review Council + Consensus Engine | Domain-specific agents, multi-perspective review, post-deploy monitoring |
| Services | Monolithic modules | **6 dedicated microservices** | Independent scaling, fault isolation, clear ownership |
| LLM | OpenAI + Anthropic SDK | **Multi-provider gateway** (Gemini, Claude, OpenAI-compatible) | Cost optimization, redundancy, model specialization |
| Memory | File-system only | **pgvector semantic memory** + file-system coordination | Cross-project learning, pattern retrieval |
| Scale target | 3–5 concurrent projects | **10+ agents, 100+ tasks/project, persistent memory** | Production readiness |

---

## Table of Contents

1. [High-Level System Architecture](#1-high-level-system-architecture)
2. [Core Services](#2-core-services)
3. [Agent Roles and the Review Council](#3-agent-roles-and-the-review-council)
4. [Task Orchestration with LangGraph](#4-task-orchestration-with-langgraph)
5. [Dependency Management](#5-dependency-management)
6. [Parallel Execution Strategy](#6-parallel-execution-strategy)
7. [Failure Recovery Strategy](#7-failure-recovery-strategy)
8. [Sandbox Execution Design](#8-sandbox-execution-design)
9. [Memory System Design](#9-memory-system-design)
10. [GitHub Integration Design](#10-github-integration-design)
11. [Deployment Flow](#11-deployment-flow)
12. [Observability Design](#12-observability-design)
13. [Recommended Tech Stack](#13-recommended-tech-stack)
14. [Architecture Tradeoffs](#14-architecture-tradeoffs)
15. [MVP vs Future Version](#15-mvp-vs-future-version)
16. [Assumptions from the PRD](#16-assumptions-from-the-prd)

---

## 1. High-Level System Architecture

The platform follows a **Hierarchical Supervisor** pattern implemented with **LangGraph**. A central Orchestrator graph decomposes user requests into a DAG of tasks, delegates to specialized agents, and routes code through an **Agent Review Council** for multi-perspective quality assurance before deployment.

### Why Hierarchical Supervisor + LangGraph

| Criterion | v1.0 (Custom DAG) | v2.0 (LangGraph) |
|---|---|---|
| State persistence | Manual Redis/Mongo checkpointing | Built-in graph state checkpointing |
| Human-in-the-loop | Custom WebSocket polling | Native `interrupt_before` / `interrupt_after` |
| Conditional branching | Custom if/else in dispatcher | Declarative conditional edges |
| Parallel fan-out | Manual BullMQ coordination | Native `Send()` API for parallel branches |
| Debugging | Log-based | LangGraph Studio visual debugger |
| Scalability to 10+ agents | Increasing custom wiring complexity | Add nodes to the graph; routing scales naturally |

```
┌──────────────────────────────────────────────────────────────────────────┐
│                            CLIENT LAYER                                  │
│  ┌────────────────┐   ┌──────────────────┐   ┌────────────────────┐     │
│  │  Web Dashboard  │   │  WebSocket Feed   │   │  REST API          │     │
│  │  (Next.js 16)   │◄─►│  (Real-time logs) │   │  (FastAPI Gateway) │     │
│  └────────┬───────┘   └────────┬─────────┘   └────────┬───────────┘     │
│           └────────────┬───────┘─────────────────────┘                   │
└────────────────────────┼─────────────────────────────────────────────────┘
                         │  HTTPS / WSS
┌────────────────────────┼─────────────────────────────────────────────────┐
│                   API GATEWAY (FastAPI)                                   │
│  ┌──────────┐ ┌──────────┐ ┌──────────────┐ ┌──────────┐ ┌──────────┐  │
│  │ Auth     │ │ Rate     │ │ Pydantic     │ │ WebSocket│ │ CORS     │  │
│  │ (JWT)    │ │ Limiter  │ │ Validation   │ │ Manager  │ │ Middleware│  │
│  └──────────┘ └──────────┘ └──────────────┘ └──────────┘ └──────────┘  │
└────────────────────────┼─────────────────────────────────────────────────┘
                         │
┌────────────────────────┼─────────────────────────────────────────────────┐
│               ORCHESTRATION LAYER (LangGraph)                            │
│                                                                          │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │                    ORCHESTRATOR GRAPH                               │  │
│  │  ┌────────────┐  ┌──────────────┐  ┌──────────┐  ┌────────────┐  │  │
│  │  │ Task       │  │ State        │  │ Graph    │  │ Checkpoint │  │  │
│  │  │ Planner    │  │ Machine      │  │ Router   │  │ Store (PG) │  │  │
│  │  └────────────┘  └──────────────┘  └──────────┘  └────────────┘  │  │
│  └────────────────────────┬───────────────────────────────────────────┘  │
│                           │  Delegates to Subgraphs                      │
│  ┌────────────────────────┼──────────────────────────────────────────┐   │
│  │         AGENT REVIEW COUNCIL (Subgraph)                           │   │
│  │  ┌──────────┐ ┌──────────┐ ┌────────┐ ┌──────────┐ ┌──────────┐ │   │
│  │  │Reviewer  │ │QA        │ │Security│ │DevOps    │ │Consensus │ │   │
│  │  │ Agent    │ │ Agent    │ │ Agent  │ │ Agent    │ │ Engine   │ │   │
│  │  └──────────┘ └──────────┘ └────────┘ └──────────┘ └──────────┘ │   │
│  └───────────────────────────────────────────────────────────────────┘   │
│                                                                          │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  │
│  │ Spec     │  │Architect │  │ Frontend │  │ Backend  │  │ Debug    │  │
│  │ Agent    │  │ Agent    │  │ Agent    │  │ Agent    │  │ Agent    │  │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘  └──────────┘  │
│                                                                          │
│  ┌──────────┐  ┌──────────┐  ┌────────────────┐                         │
│  │ Docs     │  │ Deploy   │  │ Post-Deploy    │                         │
│  │ Agent    │  │ Agent    │  │ Monitor Agent  │                         │
│  └──────────┘  └──────────┘  └────────────────┘                         │
└────────────────────────┼─────────────────────────────────────────────────┘
                         │
┌────────────────────────┼─────────────────────────────────────────────────┐
│                    SERVICE LAYER (Dedicated Microservices)                │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐                   │
│  │ Agent        │  │ Memory       │  │ Sandbox      │                   │
│  │ Registry     │  │ Service      │  │ Service      │                   │
│  │ Service      │  │ (pgvector)   │  │ (Docker)     │                   │
│  └──────────────┘  └──────────────┘  └──────────────┘                   │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐                   │
│  │ GitHub       │  │ Deployment   │  │ Observability│                   │
│  │ Service      │  │ Service      │  │ Service      │                   │
│  └──────────────┘  └──────────────┘  └──────────────┘                   │
└────────────────────────┼─────────────────────────────────────────────────┘
                         │
┌────────────────────────┼─────────────────────────────────────────────────┐
│                    INFRASTRUCTURE LAYER                                   │
│  ┌───────────────┐  ┌──────────────┐  ┌──────────────┐  ┌────────────┐  │
│  │ PostgreSQL    │  │ Redis        │  │ Celery       │  │ Docker     │  │
│  │ + pgvector    │  │ (Cache/      │  │ (Task Queue) │  │ Engine     │  │
│  │               │  │  Broker)     │  │              │  │            │  │
│  └───────────────┘  └──────────────┘  └──────────────┘  └────────────┘  │
│  ┌───────────────┐  ┌──────────────┐  ┌──────────────┐                   │
│  │ LLM Gateway   │  │ MinIO / S3   │  │ Prometheus   │                   │
│  │ (Multi-       │  │ (Artifact    │  │ + Grafana    │                   │
│  │  Provider)    │  │  Storage)    │  │              │                   │
│  └───────────────┘  └──────────────┘  └──────────────┘                   │
└──────────────────────────────────────────────────────────────────────────┘
```

### Data Flow Summary

```
User Prompt
    │
    ▼
FastAPI Gateway ──► Orchestrator Graph (LangGraph)
                         │
                    ┌────▼────┐
                    │  PLAN   │ ◄── Spec Agent (NL → structured spec)
                    └────┬────┘
                         │
                    ┌────▼────┐
                    │ARCHITECT│ ◄── Architect Agent (spec → architecture)
                    └────┬────┘
                         │
               ┌─────────┼─────────┐
               ▼                   ▼
        ┌──────────┐         ┌──────────┐
        │ FRONTEND │         │ BACKEND  │   (parallel code generation)
        │  Agent   │         │  Agent   │
        └────┬─────┘         └────┬─────┘
             └────────┬───────────┘
                      ▼
               ┌──────────┐
               │  REVIEW  │ ◄── Reviewer + QA + Security + DevOps
               │ COUNCIL  │
               └────┬─────┘
                    │
           ┌────────┼────────┐
           │   Consensus?    │
           │                 │
         APPROVE          REJECT ──► Frontend/Backend Agent (apply fixes)
           │                              │
           │                    ┌─────────┘
           │                    ▼
           │              REVIEW COUNCIL (re-review, max 3 cycles)
           │
      ┌────┼─────────┐
      ▼              ▼
┌──────────┐   ┌──────────┐
│  TEST    │   │   DOCS   │   (parallel)
│  RUN     │   │  Agent   │
└────┬─────┘   └──────────┘
     │
  Pass? Fail?
     │    └──► DEBUG Agent ──► TEST RUN  (autonomous loop, max 5x)
     ▼
┌────────┐     ┌────────┐     ┌──────────────┐
│  GIT   │────►│ DEPLOY │────►│ POST-DEPLOY  │────► Live URL
│ COMMIT │     │ Agent  │     │ MONITOR      │
└────────┘     └────────┘     └──────────────┘
```

### Agent Interaction Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                      COMPLETE AGENT INTERACTION MAP                         │
│                                                                             │
│  ┌──────────┐    reads prompt    ┌──────────┐   produces     ┌──────────┐  │
│  │   USER   │ ─────────────────► │   SPEC   │ ─────────────► │ARCHITECT │  │
│  │  PROMPT  │                    │  AGENT   │  requirements  │  AGENT   │  │
│  └──────────┘                    └──────────┘                └────┬─────┘  │
│                                                                  │         │
│                                              produces architecture│         │
│                                              + file tree + API map│         │
│                                                                  │         │
│                                  ┌───────────────┬───────────────┘         │
│                                  ▼               ▼                         │
│                           ┌──────────┐    ┌──────────┐                     │
│                           │ FRONTEND │    │ BACKEND  │  (parallel)         │
│                           │  AGENT   │    │  AGENT   │                     │
│                           └────┬─────┘    └────┬─────┘                     │
│                                │               │                           │
│                   writes       │               │  writes                   │
│                   src/frontend │               │  src/backend              │
│                                └───────┬───────┘                           │
│                                        ▼                                   │
│       ┌────────────────────────────────────────────────────────┐           │
│       │              REVIEW COUNCIL (parallel)                  │           │
│       │  ┌──────────┐ ┌──────┐ ┌──────────┐ ┌──────────────┐  │           │
│       │  │ Reviewer  │ │  QA  │ │ Security │ │    DevOps    │  │           │
│       │  │  Agent    │ │Agent │ │  Agent   │ │    Agent     │  │           │
│       │  │          │ │      │ │          │ │              │  │           │
│       │  │code quality│test  │ │OWASP     │ │Dockerfile    │  │           │
│       │  │spec match │coverage│ │vulns     │ │deploy config │  │           │
│       │  │best pracs │edge   │ │secrets   │ │infra review  │  │           │
│       │  └─────┬─────┘cases ─┘ └────┬─────┘ └──────┬───────┘  │           │
│       │        │       │            │              │          │           │
│       │        └───────┴─────┬──────┴──────────────┘          │           │
│       │                      ▼                                 │           │
│       │              ┌──────────────┐                          │           │
│       │              │  CONSENSUS   │ (deterministic scoring)  │           │
│       │              │   ENGINE     │                          │           │
│       │              └──────┬───────┘                          │           │
│       └─────────────────────┼──────────────────────────────────┘           │
│                             │                                              │
│                    APPROVE / REJECT                                        │
│                             │                                              │
│              ┌──────────────┼─────────────────┐                           │
│              ▼                                ▼                            │
│       ┌──────────┐                     ┌──────────┐                       │
│       │ QA AGENT │ (test execution)    │   DOCS   │                       │
│       │ + SANDBOX│                     │  AGENT   │                       │
│       └────┬─────┘                     └──────────┘                       │
│            │                                                               │
│         Fail? ──► DEBUG AGENT ──► QA AGENT (loop ≤ 5x)                    │
│            │                                                               │
│         Pass ▼                                                             │
│       ┌──────────┐     ┌──────────┐     ┌────────────────┐                │
│       │   GIT    │────►│  DEPLOY  │────►│  POST-DEPLOY   │                │
│       │  AGENT   │     │  AGENT   │     │  MONITOR AGENT │                │
│       └──────────┘     └──────────┘     └───────┬────────┘                │
│                                                 │                          │
│                                          ┌──────▼──────┐                  │
│                                          │  Live URL   │                  │
│                                          │  + Health   │                  │
│                                          │  Dashboard  │                  │
│                                          └─────────────┘                  │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Core Services

The v2.0 architecture decomposes the monolithic backend into **6 dedicated services** + the API gateway + the orchestration layer. Each service has a single responsibility, its own database schema (where applicable), and communicates via internal REST/gRPC or the Celery task queue.

### 2.1 API Gateway (`api-gateway`)

**Technology:** FastAPI (Python 3.12+)

| Responsibility | Details |
|---|---|
| Accept user prompts | `POST /api/v1/projects` with Pydantic validation |
| Stream real-time updates | WebSocket at `/ws/projects/{id}/stream` via FastAPI WebSocket support |
| Authentication | JWT (PyJWT) with refresh tokens, bcrypt password hashing |
| Rate limiting | `slowapi` middleware, per-user token bucket |
| Request routing | Forwards validated requests to orchestrator or services |

```python
# FastAPI route example
from fastapi import FastAPI, WebSocket, Depends
from pydantic import BaseModel, Field

class ProjectCreate(BaseModel):
    prompt: str = Field(..., min_length=10, max_length=10000)
    tech_stack: str | None = None  # Optional override
    github_token: str | None = None
    vercel_token: str | None = None

@app.post("/api/v1/projects", response_model=ProjectResponse)
async def create_project(
    project: ProjectCreate,
    user: User = Depends(get_current_user)
):
    # Validate, persist, trigger orchestrator
    ...
```

**Why FastAPI over Express.js:**
- **Pydantic** provides compile-time-like type safety and automatic OpenAPI docs — eliminates the need for separate Zod schemas.
- **Native async/await** with `asyncio` — superior coroutine model for I/O-bound LLM calls.
- **Python ecosystem alignment** — LangGraph, LangChain, OpenAI SDK, Anthropic SDK, Google GenAI SDK are all Python-first.
- **Automatic OpenAPI** — generated docs reduce frontend integration friction.

### 2.2 Agent Registry Service (`agent-registry`)

Manages agent definitions, capabilities, model assignments, and health status. Enables dynamic agent discovery so the orchestrator can scale to 10+ agents without hardcoded routing.

| Responsibility | Details |
|---|---|
| Register agents | Store agent metadata (name, capabilities, model, prompts) |
| Agent discovery | Orchestrator queries registry to find capable agents for a task type |
| Health tracking | Track agent availability, last heartbeat, current load |
| Prompt versioning | Store and version system prompts per agent role |
| Model assignment | Map agent roles to preferred LLM models |

```python
# Agent registry schema (SQLAlchemy)
class AgentDefinition(Base):
    __tablename__ = "agent_definitions"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)    # "architect"
    role: Mapped[str] = mapped_column(String(50))                  # "architecture_design"
    tier: Mapped[int] = mapped_column(default=2)                   # 1=planning, 2=execution, 3=review, 4=delivery, 5=monitoring
    capabilities: Mapped[list[str]] = mapped_column(ARRAY(String)) # ["system_design", "api_design"]
    system_prompt: Mapped[str] = mapped_column(Text)
    model_preference: Mapped[str] = mapped_column(String(100))     # "gemini-2.5-pro"
    model_fallback: Mapped[str] = mapped_column(String(100))       # "claude-sonnet-4"
    max_concurrency: Mapped[int] = mapped_column(default=3)
    is_active: Mapped[bool] = mapped_column(default=True)
    is_council_member: Mapped[bool] = mapped_column(default=False) # Part of Review Council?
    prompt_version: Mapped[int] = mapped_column(default=1)
    created_at: Mapped[datetime] = mapped_column(default=func.now())
    updated_at: Mapped[datetime] = mapped_column(onupdate=func.now())
```

**Why a dedicated registry instead of config files:**
- Enables **hot-reloading** agent configurations without restarting the orchestrator.
- Supports **A/B testing** different system prompts or model assignments.
- Provides the foundation for **self-registering agents** in Phase 3+.

### 2.3 Memory Service (`memory-service`)

Manages both short-term project context and long-term semantic memory using **PostgreSQL + pgvector**. See [Section 9](#9-memory-system-design) for full design.

| Responsibility | Details |
|---|---|
| Store agent outputs | Persist code, specs, test results as structured records |
| Semantic search | Vector similarity search over past code patterns and solutions |
| Context assembly | Build per-agent context windows from relevant memories |
| Memory consolidation | Periodic deduplication and summarization of stale memories |

### 2.4 Sandbox Service (`sandbox-service`)

Manages the lifecycle of isolated Docker containers for code execution. See [Section 8](#8-sandbox-execution-design) for full design.

| Responsibility | Details |
|---|---|
| Container lifecycle | Create, start, execute, capture, destroy containers |
| Resource management | Enforce CPU, memory, network, and time limits |
| Execution API | Internal REST endpoint for "run this command in a sandbox" |
| Pool management | Maintain warm pool of pre-built containers for fast cold start |

### 2.5 GitHub Service (`github-service`)

Encapsulates all Git and GitHub operations. See [Section 10](#10-github-integration-design) for full design.

| Responsibility | Details |
|---|---|
| Repository management | Create repos, manage branches, push code |
| Commit automation | Stage, commit with conventional messages, push |
| PR creation | Create pull requests with structured descriptions (Phase 2) |
| Token management | Encrypt/decrypt user PATs, handle OAuth flows |

### 2.6 Deployment Service (`deployment-service`)

Manages deployment lifecycle across target platforms. See [Section 11](#11-deployment-flow) for full design.

| Responsibility | Details |
|---|---|
| Deploy to Vercel | API-driven deployment with status polling |
| Build validation | Pre-deploy checks (tests pass, scripts exist) |
| URL management | Track deployment URLs and their status |
| Multi-target (future) | Abstract deployment interface for Netlify, Railway, AWS |

### 2.7 Observability Service (`observability-service`)

Centralizes logging, metrics, tracing, and cost tracking. See [Section 12](#12-observability-design) for full design.

| Responsibility | Details |
|---|---|
| Structured logging | Aggregate logs from all services via structured JSON |
| Metrics collection | Prometheus metrics for agent performance, LLM costs |
| Real-time streaming | Fan-out events to WebSocket connections |
| Cost accounting | Per-project, per-agent, per-model cost tracking |
| Alerting | Threshold-based alerts for failures, cost overruns |

### 2.8 LLM Gateway (`llm-gateway`)

A **multi-provider** proxy that abstracts LLM provider details and enables intelligent routing.

```
┌─────────────────────────────────────────────────┐
│                  LLM Gateway                     │
│                                                  │
│  ┌──────────────────────────────────────────┐   │
│  │           Provider Router                 │   │
│  │  ┌─────────┐ ┌─────────┐ ┌────────────┐ │   │
│  │  │ Gemini  │ │ Claude  │ │ OpenAI-    │ │   │
│  │  │ (Google)│ │(Anthro.)│ │ Compatible │ │   │
│  │  └─────────┘ └─────────┘ └────────────┘ │   │
│  └──────────────────────────────────────────┘   │
│                                                  │
│  ┌────────────┐ ┌────────────┐ ┌─────────────┐ │
│  │ Rate       │ │ Response   │ │ Cost        │ │
│  │ Limiter    │ │ Cache      │ │ Calculator  │ │
│  │ (per-key)  │ │ (Redis)    │ │             │ │
│  └────────────┘ └────────────┘ └─────────────┘ │
│                                                  │
│  ┌────────────┐ ┌────────────┐                  │
│  │ Fallback   │ │ Circuit    │                  │
│  │ Chain      │ │ Breaker    │                  │
│  └────────────┘ └────────────┘                  │
└─────────────────────────────────────────────────┘
```

**Multi-Provider Model Routing (13 Agents):**

| Agent | Task Type | Primary Model | Fallback | Rationale |
|---|---|---|---|---|
| Spec Agent | Spec generation | Gemini 2.5 Pro | Claude Sonnet | Strong reasoning, long context |
| Architect Agent | Architecture design | Gemini 2.5 Pro | Claude Sonnet | System design needs deep reasoning |
| Frontend Agent | Frontend code gen | Claude Sonnet | Gemini 2.5 Pro | Best-in-class code quality |
| Backend Agent | Backend code gen | Claude Sonnet | Gemini 2.5 Pro | API design + code quality |
| Reviewer Agent | Code review | Gemini 2.5 Pro | Claude Sonnet | Deep analytical reasoning |
| QA Agent | Test generation | Gemini 2.5 Flash | GPT-4o-mini | Structured output, cost-efficient |
| Security Agent | Security review | Claude Sonnet | Gemini 2.5 Pro | Safety-aware reasoning |
| DevOps Agent | Infra review | Gemini 2.5 Pro | Claude Sonnet | Config analysis, deployment review |
| Debug Agent | Bug fixing | Claude Sonnet | Gemini 2.5 Pro | Code understanding + editing |
| Docs Agent | Documentation | Gemini 2.5 Flash | GPT-4o-mini | Template-driven, cheaper |
| Deploy Agent | Deployment | Gemini 2.5 Flash | GPT-4o-mini | Scripted operations, low complexity |
| Post-Deploy Monitor | Monitoring | Gemini 2.5 Flash | GPT-4o-mini | Log analysis, pattern detection |

```python
# LLM Gateway provider abstraction
from abc import ABC, abstractmethod

class LLMProvider(ABC):
    @abstractmethod
    async def complete(self, messages: list[dict], **kwargs) -> LLMResponse: ...

class GeminiProvider(LLMProvider):
    """Google Gemini via google-genai SDK."""
    async def complete(self, messages, **kwargs):
        response = await self.client.aio.models.generate_content(...)
        return LLMResponse(content=response.text, usage=...)

class ClaudeProvider(LLMProvider):
    """Anthropic Claude via anthropic SDK."""
    async def complete(self, messages, **kwargs):
        response = await self.client.messages.create(...)
        return LLMResponse(content=response.content[0].text, usage=...)

class OpenAICompatibleProvider(LLMProvider):
    """Any OpenAI-compatible API (OpenAI, Groq, Together, local)."""
    async def complete(self, messages, **kwargs):
        response = await self.client.chat.completions.create(...)
        return LLMResponse(content=response.choices[0].message.content, usage=...)
```

---

## 3. Agent Roles and the Review Council

### 3.1 Agent Hierarchy

The architecture organizes **13 agents** into five tiers:

```
┌──────────────────────────────────────────────────────────────────────┐
│  TIER 1: PLANNING & DESIGN                                          │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────────────────┐  │
│  │ Orchestrator │  │ Spec Agent   │  │ Architect Agent           │  │
│  │ (LangGraph)  │  │ (NL → spec) │  │ (spec → system design)   │  │
│  └──────────────┘  └──────────────┘  └───────────────────────────┘  │
├──────────────────────────────────────────────────────────────────────┤
│  TIER 2: CODE GENERATION                                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐              │
│  │ Frontend     │  │ Backend      │  │ Debug        │              │
│  │ Agent        │  │ Agent        │  │ Agent        │              │
│  └──────────────┘  └──────────────┘  └──────────────┘              │
├──────────────────────────────────────────────────────────────────────┤
│  TIER 3: REVIEW COUNCIL (4 reviewers + consensus)                   │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐              │
│  │ Reviewer     │  │ QA           │  │ Security     │              │
│  │ Agent        │  │ Agent        │  │ Agent        │              │
│  └──────────────┘  └──────────────┘  └──────────────┘              │
│  ┌──────────────┐  ┌────────────────────────────────────────────┐  │
│  │ DevOps       │  │            Consensus Engine                │  │
│  │ Agent        │  │         (Deterministic scoring)            │  │
│  └──────────────┘  └────────────────────────────────────────────┘  │
├──────────────────────────────────────────────────────────────────────┤
│  TIER 4: DELIVERY                                                    │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐              │
│  │ Docs Agent   │  │ Git Agent    │  │ Deploy Agent │              │
│  └──────────────┘  └──────────────┘  └──────────────┘              │
├──────────────────────────────────────────────────────────────────────┤
│  TIER 5: POST-DEPLOYMENT                                            │
│  ┌────────────────────────────────────────────────────────────────┐ │
│  │ Post-Deployment Monitoring Agent                               │ │
│  │ (Health checks, error log analysis, uptime monitoring)        │ │
│  └────────────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────┘

           Agent Count: 13 (12 LLM-powered + 1 deterministic Consensus Engine)
```

### 3.2 Orchestrator (LangGraph Graph — Not an LLM Agent)

The orchestrator is a **deterministic LangGraph state graph**, not an LLM agent. It manages task decomposition, routing, and state transitions using graph nodes and conditional edges.

| Responsibility | Implementation |
|---|---|
| Decompose user request | LLM-assisted task planning (Spec Agent produces the plan) |
| Route to agents | Conditional edges in the LangGraph graph |
| Track state | `TypedDict` graph state with PostgreSQL checkpoint persistence |
| Handle branching | Conditional edges for pass/fail, review approve/reject |
| Support human-in-the-loop | `interrupt_before` on review nodes |
| Enable parallel execution | `Send()` API for fan-out to independent agents |

### 3.3 Spec Agent

**Role:** Translate natural language into structured technical specifications.

| Input | Output |
|---|---|
| User's natural language prompt | `spec/requirements.json` — Structured requirements (Pydantic schema) |
| Memory context (similar past projects) | `spec/functional_spec.md` — User stories, acceptance criteria |

**Behavior:**
- Queries the Memory Service for similar past project specs (semantic search).
- Analyzes the prompt for functional and non-functional requirements.
- Produces structured output validated against a Pydantic schema.
- Identifies ambiguities and documents assumptions.
- Does **not** decide architecture — that is the Architect Agent's job.

### 3.4 Architect Agent *(NEW)*

**Role:** Design system architecture, define file structure, select patterns, and produce the technical blueprint that Frontend and Backend agents implement.

| Input | Output |
|---|---|
| `spec/requirements.json` | `spec/architecture.md` — System design document |
| `spec/functional_spec.md` | `spec/file_tree.json` — Complete file tree with descriptions |
| Memory context (similar architectures) | `spec/api_contract.json` — API endpoints, request/response schemas |
| | `spec/data_models.json` — Database schemas and relationships |

**Behavior:**
- Reads the Spec Agent's output from the shared project volume.
- Queries Memory Service for similar past architectural patterns.
- Selects tech stack (constrained to MVP scope: HTML/CSS/JS + Node.js unless overridden).
- Defines API contract so Frontend and Backend agents can work in parallel.
- Produces a deterministic file tree so both code agents know exactly which files to generate.
- Does **not** write application code — only design documents.

**Why a separate Architect Agent (vs. merging with Spec)?**
- **Context isolation:** The spec task (understanding user intent) and the architecture task (system design) require different LLM reasoning modes. Separating them keeps each agent's context lean.
- **Enables parallel code gen:** The Architect produces an API contract that decouples Frontend from Backend, allowing them to run simultaneously.
- **Reviewable checkpoint:** Users can approve the architecture before code generation starts.

### 3.5 Frontend Agent *(NEW)*

**Role:** Generate all frontend/client-side code.

| Input | Output |
|---|---|
| `spec/architecture.md` | `src/frontend/index.html` |
| `spec/api_contract.json` | `src/frontend/styles.css` |
| `spec/file_tree.json` | `src/frontend/app.js` |
| Review feedback (if revision cycle) | `src/frontend/**/*` — All frontend files |

**Behavior:**
- Reads architecture and API contract from shared volume (no telephone game).
- Generates HTML pages, CSS stylesheets, and client-side JavaScript.
- Implements API calls to the backend using the contract (fetch/axios).
- Focuses on responsive layout, accessibility basics, and clean semantic HTML.
- On revision cycles, reads Reviewer feedback and applies targeted fixes.
- Does **not** run or test code — only writes files.

### 3.6 Backend Agent *(NEW)*

**Role:** Generate all server-side code.

| Input | Output |
|---|---|
| `spec/architecture.md` | `src/backend/server.js` — Express.js server |
| `spec/api_contract.json` | `src/backend/routes/*.js` — API route handlers |
| `spec/data_models.json` | `src/backend/models/*.js` — Data models |
| `spec/file_tree.json` | `package.json` — Dependencies with pinned versions |
| Review feedback (if revision cycle) | `src/backend/**/*` — All backend files |

**Behavior:**
- Reads architecture, API contract, and data models from shared volume.
- Generates Express.js server, route handlers, middleware, and data models.
- Implements API endpoints matching the contract exactly.
- Includes error handling, input validation, and CORS configuration.
- On revision cycles, reads Reviewer feedback and applies targeted fixes.
- Does **not** run or test code — only writes files.

**Why separate Frontend and Backend agents (vs. a single Developer)?**
- **Parallel execution:** Frontend and Backend can generate code simultaneously since both read from the same API contract. This cuts code generation time nearly in half.
- **Domain specialization:** Frontend agents carry HTML/CSS/JS-specific prompt engineering; Backend agents carry Node.js/Express-specific patterns. Neither dilutes the other's context.
- **Independent review cycles:** A frontend-only bug doesn't require re-running the backend agent.

### 3.7 Agent Review Council

The Review Council is a **LangGraph subgraph** with **4 review agents** that provides multi-perspective quality assurance.

```
              ┌───────────────────────────────────┐
              │  Frontend + Backend Agent Output   │
              │  (combined code in src/)           │
              └─────────────┬─────────────────────┘
                            │
              ┌─────────────▼─────────────────────┐
              │        Fan-out (Send)               │
              └──┬──────┬──────────┬──────────┬───┘
                 │      │          │          │
        ┌────────▼┐  ┌──▼────┐ ┌──▼────────┐ ┌▼──────────┐
        │Reviewer │  │ QA    │ │ Security  │ │  DevOps   │   (parallel)
        │ Agent   │  │ Agent │ │ Agent     │ │  Agent    │
        └────┬────┘  └──┬───┘ └─────┬─────┘ └─────┬────┘
             │          │           │              │
        ┌────▼──────────▼───────────▼──────────────▼───┐
        │              Consensus Engine                 │
        │         (Weighted aggregation)                │
        └──────────────────┬───────────────────────────┘
                           │
                  ┌────────┼────────┐
                  │                 │
               APPROVE           REJECT
                  │                 │
                  ▼                 ▼
            Continue to       Frontend/Backend Agent
            Testing           (apply targeted fixes)
                                    │
                             Back to Review
                             (max 3 cycles)
```

#### 3.7.1 Reviewer Agent

**Role:** Code quality, architecture adherence, and spec conformance review.

| Evaluates | Criteria |
|---|---|
| Code structure | Clean separation of concerns, appropriate patterns |
| Spec adherence | Does the code implement all requirements from the spec? |
| Architecture adherence | Does the code follow the Architect Agent's design? |
| Best practices | Error handling, naming conventions, DRY principles |
| Frontend-backend contract | Do API calls match the contract exactly? |
| Maintainability | Code readability, documentation completeness |

**Output:** Structured review with severity-tagged findings:

```python
class ReviewFinding(BaseModel):
    file: str
    line_range: tuple[int, int] | None
    severity: Literal["critical", "major", "minor", "suggestion"]
    category: Literal["architecture", "logic", "style", "spec_mismatch", "contract_mismatch"]
    description: str
    suggested_fix: str | None
    target_agent: Literal["frontend", "backend", "both"] | None  # Who should fix this
```

#### 3.7.2 QA Agent

**Role:** Test generation, coverage analysis, and test execution.

| Evaluates | Criteria |
|---|---|
| Test coverage | Does the code have adequate test coverage? (target: 80%) |
| Edge cases | Are boundary conditions and error paths tested? |
| Test quality | Are tests meaningful (not trivially passing)? |
| Integration points | Do frontend API calls work with backend endpoints? |
| Execution results | Do all generated tests pass in the sandbox? |

**Behavior:**
- Generates unit tests (Jest/Vitest) for both frontend and backend.
- Executes tests in the Sandbox Service.
- Reports structured results including coverage metrics.
- Flags code paths that lack test coverage.

#### 3.7.3 Security Agent

**Role:** Security review and vulnerability detection.

| Evaluates | Criteria |
|---|---|
| OWASP Top 10 | Injection, XSS, CSRF, auth flaws |
| Dependency safety | Known vulnerabilities in `package.json` dependencies |
| Secret exposure | Hardcoded API keys, tokens, credentials in source |
| Input validation | User input sanitization (frontend and backend) |
| CORS policy | Correct CORS configuration on the backend |

**Output:** Security findings with OWASP category tags:

```python
class SecurityFinding(BaseModel):
    file: str
    line_range: tuple[int, int] | None
    severity: Literal["critical", "high", "medium", "low", "info"]
    owasp_category: str | None   # e.g., "A03:2021 - Injection"
    cwe_id: str | None           # e.g., "CWE-79"
    description: str
    remediation: str
```

#### 3.7.4 DevOps Agent *(NEW — Review Council Member)*

**Role:** Review deployment readiness, infrastructure configuration, and operational concerns.

| Evaluates | Criteria |
|---|---|
| Deployment configuration | Is `package.json` correct? Are scripts defined? |
| Environment variables | Are env vars documented? No hardcoded config? |
| Build pipeline | Does the project build successfully? |
| Docker compatibility | Can this app run in a container? |
| Performance basics | Obvious N+1 queries, missing caching, large bundle sizes |
| `.gitignore` completeness | Are `node_modules`, `.env`, build artifacts excluded? |

**Output:** DevOps findings:

```python
class DevOpsFinding(BaseModel):
    file: str | None
    severity: Literal["critical", "major", "minor", "suggestion"]
    category: Literal["deployment", "config", "performance", "infra", "build"]
    description: str
    suggested_fix: str | None
```

**Why DevOps in the Review Council (not Tier 4)?**
- Deployment issues caught *after* code is committed are expensive to fix.
- The DevOps Agent reviews deployment readiness *before* code enters the test/deploy pipeline.
- It also generates `Dockerfile`, `.dockerignore`, and `vercel.json` if missing.

#### 3.7.5 Consensus Engine

The Consensus Engine is **deterministic code** (not an LLM agent). It aggregates findings from all **4 review agents** and makes a pass/fail decision.

**Weighted Scoring:**

```python
# Consensus engine logic — updated for 4 review agents
SEVERITY_WEIGHTS = {
    "critical": 10,
    "high": 5,
    "major": 5,
    "medium": 3,
    "minor": 1,
    "low": 1,
    "suggestion": 0,
    "info": 0,
}

AGENT_AUTHORITY = {
    "security": 1.5,   # Security findings are weighted highest
    "qa": 1.2,          # Test failures are important
    "devops": 1.1,      # Deployment issues matter
    "reviewer": 1.0,    # Baseline weight for code quality
}

def evaluate_consensus(findings: list[Finding]) -> ConsensusResult:
    total_score = sum(
        SEVERITY_WEIGHTS[f.severity] * AGENT_AUTHORITY[f.source_agent]
        for f in findings
    )

    # Auto-reject thresholds
    has_critical = any(f.severity == "critical" for f in findings)
    tests_failing = any(f.category == "test_failure" for f in findings)
    deploy_blocker = any(
        f.source_agent == "devops" and f.severity in ("critical", "major")
        for f in findings
    )

    if has_critical or tests_failing or deploy_blocker:
        return ConsensusResult(
            decision="REJECT", score=total_score,
            reason="Critical findings, test failures, or deployment blockers"
        )

    if total_score > 20:  # Raised from 15 to accommodate 4 reviewers
        return ConsensusResult(
            decision="REJECT", score=total_score,
            reason=f"Weighted score {total_score} exceeds threshold 20"
        )

    return ConsensusResult(decision="APPROVE", score=total_score, reason="All checks passed")
```

**Anti-Sycophancy Measures:**
- All 4 review agents run in **parallel with isolated contexts** — they cannot see each other's output.
- The Consensus Engine is **deterministic** — it cannot be persuaded by LLM reasoning.
- Critical/test-failure/deploy-blocker findings trigger **automatic rejection**.
- Review cycles are capped at **3 iterations** to prevent infinite loops.

### 3.8 Debug Agent

**Role:** Fix failing tests and compilation errors autonomously.

| Input | Output |
|---|---|
| `src/*` — Current source code | Modified `src/*` files (targeted to frontend or backend) |
| Test results with stack traces | `.agent/debug_log_N.json` — Debug reasoning log |
| Error output from sandbox | |
| `spec/api_contract.json` | |

**Behavior:**
- Reads the failing test output, error traces, and relevant source code.
- Queries Memory Service for similar past bug fixes (semantic search).
- Checks the API contract to verify frontend-backend integration.
- Applies targeted fixes to specific files (knows whether to fix frontend or backend based on the error).
- Re-runs tests in sandbox to verify.
- Loops up to **5 iterations** (PRD-mandated limit).
- If unresolved → escalates to `NEEDS_REVIEW` (human-in-the-loop).

### 3.9 Docs Agent

**Role:** Generate documentation.

| Input | Output |
|---|---|
| `spec/*` + `src/*` | `docs/README.md` — Project README |
| `spec/api_contract.json` | `docs/API.md` — API endpoint documentation |
| | Inline code comments (added to source files) |

### 3.10 Deploy Agent

**Role:** Orchestrate deployment pipeline.

| Input | Output |
|---|---|
| Verified `src/*` | GitHub repository URL |
| Test results (all passing) | Live deployment URL |
| DevOps Agent's config files | |

**Behavior:**
- Calls GitHub Service to create repo and push code.
- Uses DevOps Agent's generated config (Dockerfile, vercel.json) if available.
- Calls Deployment Service to trigger Vercel deployment.
- Monitors deployment status.
- Returns live URL to orchestrator.

### 3.11 Post-Deployment Monitoring Agent *(NEW)*

**Role:** Verify deployed application health and detect runtime errors.

| Input | Output |
|---|---|
| Live deployment URL | `.agent/health_report.json` — Health check results |
| `spec/api_contract.json` | `.agent/smoke_test_results.json` — Endpoint test results |
| Expected behavior from spec | |

**Behavior:**
- Sends HTTP requests to the live deployment URL to verify it responds.
- Runs smoke tests against documented API endpoints from the contract.
- Checks for common runtime errors (500s, CORS failures, missing assets).
- If critical issues found → triggers a feedback loop:
  - Writes a structured error report to `.agent/post_deploy_issues.json`.
  - Orchestrator can route back to Debug Agent → re-test → re-deploy.
- Reports deployment health status to the user via WebSocket.

**Post-Deployment Feedback Loop:**

```
Deploy Agent ──► Post-Deploy Monitor
                       │
                  ┌────┼────┐
                  │         │
               HEALTHY   UNHEALTHY
                  │         │
                  ▼         ▼
             COMPLETE   Debug Agent ──► Test ──► Re-deploy
                        (max 2 post-deploy fix cycles)
```

**Why a separate Post-Deploy Monitor (vs. checking in Deploy Agent)?**
- **Separation of concerns:** The Deploy Agent handles deployment mechanics (git push, Vercel API). The Monitor Agent handles behavioral verification (does the app *work*?).
- **Different failure modes:** Deploy failures (build errors, timeouts) are infrastructure issues. Runtime failures (500s, broken routes) are code/integration issues requiring Debug Agent intervention.
- **Foundation for Phase 4:** The PRD's Phase 4 roadmap calls for "autonomous post-deployment monitoring." This agent is the MVP seed for that capability.

---

## 4. Task Orchestration with LangGraph

### 4.1 Graph State Definition

```python
from typing import TypedDict, Annotated, Literal
from langgraph.graph.message import add_messages

class ProjectState(TypedDict):
    # Project metadata
    project_id: str
    user_id: str
    user_prompt: str

    # Phase tracking
    current_phase: Literal[
        "planning", "architecting", "coding_frontend", "coding_backend",
        "reviewing", "testing", "debugging", "documenting",
        "deploying", "monitoring", "complete", "failed"
    ]

    # Agent outputs (accumulated)
    spec: dict | None                    # Structured specification (Spec Agent)
    architecture: dict | None            # Architecture design (Architect Agent)
    api_contract: dict | None            # API contract for FE/BE decoupling
    frontend_files: list[str]            # Paths written by Frontend Agent
    backend_files: list[str]             # Paths written by Backend Agent
    review_findings: list[dict]          # Aggregated review findings (4 agents)
    test_results: dict | None            # Test execution results
    debug_attempts: int                  # Counter for debug loop
    review_cycles: int                   # Counter for review loop
    post_deploy_fix_attempts: int        # Counter for post-deploy fix loop

    # Consensus
    consensus_decision: Literal["approve", "reject", "pending"] | None
    consensus_score: float | None

    # Delivery
    github_url: str | None
    deployment_url: str | None

    # Post-deployment
    health_status: Literal["healthy", "unhealthy", "pending"] | None
    post_deploy_issues: list[dict] | None

    # Control
    error: str | None
    messages: Annotated[list, add_messages]  # LangGraph message accumulator
```

### 4.2 Graph Definition

```python
from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.constants import Send

# Initialize graph
builder = StateGraph(ProjectState)

# ── TIER 1: Planning & Design ──
builder.add_node("plan", spec_agent_node)
builder.add_node("architect", architect_agent_node)

# ── TIER 2: Code Generation (parallel frontend + backend) ──
builder.add_node("frontend", frontend_agent_node)
builder.add_node("backend", backend_agent_node)
builder.add_node("join_code", join_code_outputs_node)  # Merge FE + BE outputs

# ── TIER 3: Review Council ──
builder.add_node("review_council", review_council_subgraph)
builder.add_node("apply_feedback", apply_review_feedback_node)

# ── TIER 2 (continued): Testing & Debug ──
builder.add_node("test", qa_test_execution_node)
builder.add_node("debug", debug_agent_node)

# ── TIER 4: Delivery ──
builder.add_node("generate_docs", docs_agent_node)
builder.add_node("git_commit", github_service_node)
builder.add_node("deploy", deployment_service_node)

# ── TIER 5: Post-Deployment ──
builder.add_node("monitor", post_deploy_monitor_node)
builder.add_node("post_deploy_debug", debug_agent_node)  # Reuses Debug Agent

# ════════════════════════════════════════════════════════
# EDGES: Define the execution flow
# ════════════════════════════════════════════════════════

# Planning → Architecture
builder.add_edge(START, "plan")
builder.add_edge("plan", "architect")

# Architecture → Parallel code generation (Frontend + Backend)
def fan_out_code_gen(state: ProjectState) -> list[Send]:
    """Fan out to Frontend and Backend agents in parallel."""
    return [
        Send("frontend", state),
        Send("backend", state),
    ]

builder.add_conditional_edges("architect", fan_out_code_gen)
builder.add_edge("frontend", "join_code")
builder.add_edge("backend", "join_code")

# Joined code → Review Council
builder.add_edge("join_code", "review_council")

# Conditional: review council decision
builder.add_conditional_edges(
    "review_council",
    route_after_review,
    {
        "approve": "test",
        "reject": "apply_feedback",
        "max_cycles": "test",  # Force proceed after 3 review cycles
    }
)

builder.add_edge("apply_feedback", "review_council")  # Re-review after fixes

# Conditional: test results
builder.add_conditional_edges(
    "test",
    route_after_test,
    {
        "pass": "generate_docs",
        "fail": "debug",
        "max_retries": "fail_project",
    }
)

builder.add_edge("debug", "test")  # Re-test after debug fix
builder.add_edge("generate_docs", "git_commit")
builder.add_edge("git_commit", "deploy")
builder.add_edge("deploy", "monitor")

# Conditional: post-deployment health check
builder.add_conditional_edges(
    "monitor",
    route_after_monitoring,
    {
        "healthy": END,
        "unhealthy": "post_deploy_debug",
        "max_post_deploy_fixes": END,  # Accept after 2 attempts
    }
)

builder.add_edge("post_deploy_debug", "test")  # Re-test, then re-deploy if pass

# Compile with PostgreSQL checkpointing
checkpointer = PostgresSaver.from_conn_string(DATABASE_URL)
graph = builder.compile(
    checkpointer=checkpointer,
    interrupt_before=["deploy"],  # Optional: human approval before deploy
)
```

### 4.3 Routing Functions

```python
def route_after_review(state: ProjectState) -> str:
    if state["review_cycles"] >= 3:
        return "max_cycles"  # Prevent infinite review loops
    if state["consensus_decision"] == "approve":
        return "approve"
    return "reject"

def route_after_test(state: ProjectState) -> str:
    if state["test_results"] and state["test_results"]["passed"]:
        return "pass"
    if state["debug_attempts"] >= 5:
        return "max_retries"  # PRD-mandated limit
    return "fail"

def route_after_monitoring(state: ProjectState) -> str:
    if state["health_status"] == "healthy":
        return "healthy"
    if state["post_deploy_fix_attempts"] >= 2:
        return "max_post_deploy_fixes"  # Accept imperfect deploy after 2 attempts
    return "unhealthy"
```

### 4.4 Review Council Subgraph

The Review Council is itself a LangGraph subgraph with parallel fan-out to **4 review agents**:

```python
from langgraph.constants import Send

def fan_out_reviews(state: ProjectState) -> list[Send]:
    """Fan out code to all 4 review agents in parallel."""
    return [
        Send("reviewer_agent", state),
        Send("qa_agent", state),
        Send("security_agent", state),
        Send("devops_agent", state),
    ]

# Subgraph
review_builder = StateGraph(ReviewState)
review_builder.add_node("reviewer_agent", reviewer_node)
review_builder.add_node("qa_agent", qa_node)
review_builder.add_node("security_agent", security_node)
review_builder.add_node("devops_agent", devops_node)
review_builder.add_node("consensus", consensus_engine_node)

review_builder.add_conditional_edges(START, fan_out_reviews)
review_builder.add_edge("reviewer_agent", "consensus")
review_builder.add_edge("qa_agent", "consensus")
review_builder.add_edge("security_agent", "consensus")
review_builder.add_edge("devops_agent", "consensus")
review_builder.add_edge("consensus", END)

review_council_subgraph = review_builder.compile()
```

### 4.5 Task Payload Schema (v2.0)

```python
class TaskPayload(BaseModel):
    task_id: uuid.UUID
    project_id: uuid.UUID
    task_type: Literal[
        "SPEC_GENERATE", "ARCHITECTURE_DESIGN",
        "FRONTEND_GENERATE", "BACKEND_GENERATE",
        "CODE_REVIEW", "QA_REVIEW", "SECURITY_REVIEW", "DEVOPS_REVIEW",
        "CONSENSUS", "TEST_RUN", "DEBUG_FIX",
        "DOC_GENERATE", "GIT_COMMIT", "GIT_PUSH", "DEPLOY",
        "POST_DEPLOY_MONITOR", "POST_DEPLOY_DEBUG"
    ]
    agent_id: uuid.UUID          # From Agent Registry
    depends_on: list[uuid.UUID]
    context: TaskContext
    config: TaskConfig
    status: Literal["PENDING", "QUEUED", "RUNNING", "COMPLETED", "FAILED", "ESCALATED"]
    attempt: int = 1
    max_retries: int = 3
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None

class TaskContext(BaseModel):
    files_to_read: list[str]
    files_to_write: list[str]
    sandbox_required: bool = False
    memory_query: str | None = None  # Semantic search query for context enrichment
    review_findings: list[dict] | None = None  # Previous review feedback

class TaskConfig(BaseModel):
    model_preference: str = "gemini-2.5-pro"
    model_fallback: str = "claude-sonnet-4"
    timeout_seconds: int = 300
    temperature: float = 0.1
    max_output_tokens: int = 8192
```

### 4.6 State Machine (Project Lifecycle)

```
SUBMITTED ──► PLANNING ──► ARCHITECTING ──► CODING (FE + BE parallel) ──► REVIEWING ──┐
                                                                              │        │
                                                                          APPROVE   REJECT
                                                                              │        │
                                                                              │    REVISING ──► REVIEWING
                                                                              │                (max 3 cycles)
                                                                              ▼
                                                                          TESTING ──┐
                                                                              │     │
                                                                           PASS   FAIL
                                                                              │     │
                                                                              │  DEBUGGING ──► TESTING
                                                                              │              (max 5 loops)
                                                                              ▼
       DOCUMENTING ──► COMMITTING ──► DEPLOYING ──► MONITORING ──┐
                                                         │       │
                                                      HEALTHY  UNHEALTHY
                                                         │       │
                                                     COMPLETE  POST_DEPLOY_DEBUG ──► TESTING
                                                                (max 2 cycles)

Any State ──► FAILED (terminal, after all retries exhausted)
Any State ──► NEEDS_REVIEW (human escalation)
```

---

## 5. Dependency Management

### 5.1 Inter-Task Dependencies (LangGraph Edges)

Dependencies are now modeled as **graph edges** in LangGraph rather than explicit `depends_on` arrays. The graph topology itself enforces execution order:

```python
# Sequential dependency: plan must complete before develop
builder.add_edge("plan", "develop")

# Parallel independence: docs can run alongside testing
# (both start after review approval)
builder.add_conditional_edges("review_council", fan_out_post_review)
```

### 5.2 Project Dependency Management (npm)

Unchanged from v1.0 — the Developer Agent generates `package.json` with pinned versions. The sandbox runs `npm install --ignore-scripts`.

### 5.3 LLM Provider Dependencies

The LLM Gateway implements a **configurable fallback chain** per agent:

```python
# Fallback chain is per-agent, resolved from Agent Registry
FALLBACK_CHAINS = {
    "spec":       ["gemini-2.5-pro", "claude-sonnet-4", "gpt-4o"],
    "architect":  ["gemini-2.5-pro", "claude-sonnet-4", "gpt-4o"],
    "frontend":   ["claude-sonnet-4", "gemini-2.5-pro", "gpt-4o"],
    "backend":    ["claude-sonnet-4", "gemini-2.5-pro", "gpt-4o"],
    "reviewer":   ["gemini-2.5-pro", "claude-sonnet-4", "gpt-4o"],
    "qa":         ["gemini-2.5-flash", "gpt-4o-mini"],
    "security":   ["claude-sonnet-4", "gemini-2.5-pro"],
    "devops":     ["gemini-2.5-pro", "claude-sonnet-4"],
    "debug":      ["claude-sonnet-4", "gemini-2.5-pro"],
    "docs":       ["gemini-2.5-flash", "gpt-4o-mini"],
    "deploy":     ["gemini-2.5-flash", "gpt-4o-mini"],
    "monitor":    ["gemini-2.5-flash", "gpt-4o-mini"],
}
```

### 5.4 Python Backend Dependencies

```
# Core framework
fastapi==0.115.*
uvicorn[standard]==0.34.*
pydantic==2.11.*

# Database
sqlalchemy==2.0.*
asyncpg==0.30.*
alembic==1.16.*
pgvector==0.3.*

# Orchestration
langgraph==0.4.*
langgraph-checkpoint-postgres==2.0.*

# Task queue
celery[redis]==5.5.*
redis==5.3.*

# LLM providers
google-genai==1.*
anthropic==0.52.*
openai==1.82.*

# Utilities
pyjwt==2.10.*
bcrypt==4.3.*
httpx==0.28.*
structlog==25.*
docker==7.*
gitpython==3.1.*
```

---

## 6. Parallel Execution Strategy

### 6.1 LangGraph Parallel Fan-Out

LangGraph's `Send()` API enables declarative parallel execution:

| Parallel Group | Agents | Implementation |
|---|---|---|
| **Code Generation** | Frontend Agent + Backend Agent | `Send()` fan-out after Architect, `join_code` merge |
| **Review Council** | Reviewer + QA + Security + DevOps | `Send()` fan-out, `consensus` join (4 agents) |
| **Post-review** | Docs Agent + Test execution | `Send()` after review approval |
| **Multi-file per agent** (future) | Multiple Frontend/Backend instances | `Send()` with file-set partitioning |

### 6.2 Sequential Constraints

| Sequence | Reason |
|---|---|
| PLAN → DEVELOP | Code depends on spec |
| DEVELOP → REVIEW | Review needs code to exist |
| REVIEW REJECT → DEVELOP → REVIEW | Revision cycle is sequential |
| TEST FAIL → DEBUG → TEST | Debug loop is sequential |
| TEST PASS → DEPLOY | Only deploy verified code |

### 6.3 Celery Worker Concurrency

For I/O-heavy operations that should not block the LangGraph graph (sandbox execution, GitHub API, Vercel API), tasks are offloaded to **Celery workers**:

```python
# Celery worker concurrency per queue
CELERY_WORKER_CONFIG = {
    "sandbox": {"concurrency": 4, "prefetch": 1},     # CPU-bound, one-at-a-time per worker
    "github":  {"concurrency": 2, "prefetch": 2},     # API-bound
    "deploy":  {"concurrency": 1, "prefetch": 1},     # Serialize deployments
    "memory":  {"concurrency": 4, "prefetch": 4},     # Fast DB queries
}
```

### 6.4 Queue Architecture

```
Redis (Broker + Result Backend)

Celery Queues:
  sandbox.execute       ──► Sandbox worker pool (Docker operations)
  github.operations     ──► GitHub worker pool (API calls)
  deploy.operations     ──► Deployment worker pool (Vercel API)
  memory.operations     ──► Memory worker pool (pgvector queries)
  llm.completions       ──► LLM call pool (provider API calls)

LangGraph manages its own execution via asyncio; Celery handles
only the I/O-heavy side-effects that agents trigger.
```

---

## 7. Failure Recovery Strategy

### 7.1 Failure Categories and Responses

| Failure Type | Detection | Response | Max Retries |
|---|---|---|---|
| **LLM API timeout** | `httpx.TimeoutException` | Exponential backoff + retry | 3 |
| **LLM rate limit** | HTTP 429 | Wait for `Retry-After` header, rotate provider | 5 |
| **LLM malformed output** | Pydantic validation failure | Re-prompt with stricter schema + example | 2 |
| **Review council reject** | Consensus Engine → REJECT | Route back to Developer Agent with feedback | 3 cycles |
| **Code compilation error** | Sandbox exit code ≠ 0 | Route to Debug Agent | 5 (PRD) |
| **Test failure** | Jest/Vitest exit code ≠ 0 | Route to Debug Agent | 5 (PRD) |
| **Sandbox OOM/timeout** | Docker OOM kill / timeout | Kill container, retry with increased limits | 2 |
| **Deployment failure** | Vercel API error | Retry deploy, inspect build logs | 3 |
| **Provider outage** | Circuit breaker OPEN | Failover to fallback provider | 1 per provider |
| **Database failure** | SQLAlchemy connection error | Connection pool retry, then fail | 3 |
| **LangGraph checkpoint failure** | PostgresSaver error | Retry with exponential backoff | 3 |

### 7.2 Circuit Breaker Pattern

Applied to: LLM Gateway (per-provider), GitHub API, Vercel API, Sandbox Service.

```python
from circuitbreaker import circuit

@circuit(failure_threshold=5, recovery_timeout=30, expected_exception=ProviderError)
async def call_llm_provider(provider: LLMProvider, messages: list[dict]) -> LLMResponse:
    return await provider.complete(messages)
```

- **Threshold:** 5 consecutive failures within 60 seconds.
- **Cooldown:** 30 seconds in OPEN state.
- **Half-Open:** 1 test request; success → CLOSED, failure → OPEN.

### 7.3 LangGraph Checkpoint Recovery

LangGraph's PostgreSQL checkpointing enables **resumable workflows**:

```python
# Resume a failed graph execution from last checkpoint
config = {"configurable": {"thread_id": project_id}}

# This automatically resumes from the last successful node
result = await graph.ainvoke(state, config=config)
```

If the entire server crashes, the graph state is persisted in PostgreSQL and can be resumed by any worker instance.

### 7.4 Human Escalation

Unchanged from v1.0. When automated recovery is exhausted:

1. Project state → `NEEDS_REVIEW`.
2. User notification via WebSocket with failure summary, agent logs, and suggested actions.
3. User can: **retry**, **modify prompt**, **override decision**, or **abort**.

### 7.5 Idempotency

- Agents overwrite output files on retry (not append).
- LangGraph nodes are idempotent — re-executing a node with the same state produces the same output.
- Celery tasks use `task_id` deduplication to prevent double-execution.
- Git commits use `--amend` on retry within the same task.

---

## 8. Sandbox Execution Design

### 8.1 Architecture

Unchanged from v1.0 — each project gets an **isolated Docker container**. The Sandbox Service wraps this in a clean API.

```
┌────────────────────────────────────────┐
│          Sandbox Container             │
│  ┌──────────────────────────────────┐  │
│  │  Node.js 20 LTS Runtime         │  │
│  │  ┌────────┐  ┌───────────────┐  │  │
│  │  │ npm    │  │ Project Files │  │  │
│  │  │ install│  │ (mounted vol) │  │  │
│  │  └────────┘  └───────────────┘  │  │
│  └──────────────────────────────────┘  │
│                                        │
│  Restrictions:                         │
│  ✗ No outbound network (except npm)    │
│  ✗ No host filesystem access           │
│  ✗ No privileged operations            │
│  ✗ Memory limit: 512 MB               │
│  ✗ CPU limit: 1 core                  │
│  ✗ Execution timeout: 120 seconds     │
│  ✓ Read/write to mounted project vol   │
└────────────────────────────────────────┘
```

### 8.2 Sandbox Service API

```python
# Sandbox Service internal API (FastAPI)
class SandboxRequest(BaseModel):
    project_id: str
    command: str                      # "npm install", "npm test", etc.
    timeout_seconds: int = 120
    memory_limit_mb: int = 512
    cpu_limit: float = 1.0
    environment: dict[str, str] = {}  # Env vars (no secrets)

class SandboxResponse(BaseModel):
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: int
    timed_out: bool

@app.post("/internal/sandbox/execute")
async def execute_in_sandbox(req: SandboxRequest) -> SandboxResponse:
    container = await sandbox_pool.acquire(req.project_id)
    result = await container.execute(req.command, timeout=req.timeout_seconds)
    await sandbox_pool.release(container)
    return SandboxResponse(...)
```

### 8.3 Warm Container Pool

For fast startup, the Sandbox Service maintains a **warm pool** of pre-initialized containers:

```python
POOL_CONFIG = {
    "min_idle": 2,          # Always keep 2 warm containers ready
    "max_total": 10,        # Maximum concurrent sandboxes
    "idle_timeout": 300,    # Destroy idle containers after 5 min
    "base_image": "sandbox-node20:latest",
}
```

### 8.4 Security Constraints

Unchanged from v1.0:

| Control | Implementation |
|---|---|
| **Network isolation** | Docker network `none`; NPM registry via proxy |
| **Filesystem isolation** | Bind-mount only the project directory |
| **Resource limits** | `--memory=512m --cpus=1` |
| **User namespace** | Non-root user inside container |
| **Timeout** | Kill after 120 seconds |
| **No privileges** | `--security-opt=no-new-privileges` |
| **Dependency safety** | `npm install --ignore-scripts` |

### 8.5 Base Image

```dockerfile
FROM node:20-slim

# Install common tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m sandbox
WORKDIR /workspace
USER sandbox
```

---

## 9. Memory System Design

### 9.1 Architecture: PostgreSQL + pgvector

The v2.0 memory system replaces file-system-only coordination with a **three-layer memory architecture** backed by PostgreSQL with the pgvector extension.

```
┌────────────────────────────────────────────────────────┐
│                    Memory Service                       │
│                                                         │
│  ┌─────────────────────────────────────────────────┐   │
│  │  Layer 1: Working Memory (Agent Context Window)  │   │
│  │  - Current task instructions                     │   │
│  │  - Injected files (just-in-time)                 │   │
│  │  - Retrieved similar patterns from pgvector      │   │
│  └─────────────────────────────────────────────────┘   │
│                                                         │
│  ┌─────────────────────────────────────────────────┐   │
│  │  Layer 2: Project Memory (File System + PG)      │   │
│  │  - Shared project volume (agent coordination)    │   │
│  │  - Structured task/agent outputs in PostgreSQL   │   │
│  │  - Review findings, test results, debug logs     │   │
│  └─────────────────────────────────────────────────┘   │
│                                                         │
│  ┌─────────────────────────────────────────────────┐   │
│  │  Layer 3: Long-Term Memory (pgvector)            │   │
│  │  - Code pattern embeddings (cross-project)       │   │
│  │  - Bug fix patterns (problem → solution pairs)   │   │
│  │  - Spec templates (prompt → spec mappings)       │   │
│  │  - Architectural patterns                        │   │
│  └─────────────────────────────────────────────────┘   │
└────────────────────────────────────────────────────────┘
```

### 9.2 pgvector Schema

```sql
-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Long-term memory: code patterns
CREATE TABLE code_memories (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id UUID REFERENCES projects(id),
    agent_id UUID REFERENCES agent_definitions(id),
    memory_type VARCHAR(50) NOT NULL,  -- 'code_pattern', 'bug_fix', 'spec_template', 'review_finding', 'architecture_pattern', 'deploy_config', 'post_deploy_issue'
    content TEXT NOT NULL,
    metadata JSONB DEFAULT '{}',
    embedding vector(1536) NOT NULL,   -- OpenAI text-embedding-3-small dimension
    created_at TIMESTAMPTZ DEFAULT NOW(),
    valid_until TIMESTAMPTZ,           -- Temporal validity (null = forever)
    access_count INT DEFAULT 0,
    last_accessed TIMESTAMPTZ
);

-- HNSW index for fast approximate nearest neighbor search
CREATE INDEX ON code_memories
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Index for filtering by type and temporal validity
CREATE INDEX ON code_memories (memory_type, valid_until);

-- Project-scoped outputs (structured)
CREATE TABLE agent_outputs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id UUID NOT NULL REFERENCES projects(id),
    task_id UUID NOT NULL,
    agent_name VARCHAR(100) NOT NULL,
    output_type VARCHAR(50) NOT NULL,  -- 'spec', 'code', 'review', 'test_result', 'debug_log'
    content JSONB NOT NULL,
    file_paths TEXT[],                 -- Paths to files written by this agent
    created_at TIMESTAMPTZ DEFAULT NOW()
);
```

### 9.3 Semantic Search for Context Enrichment

Before executing a task, the Memory Service queries pgvector for relevant past patterns:

```python
# Memory Service: context enrichment
async def enrich_agent_context(
    agent_name: str,
    task_description: str,
    project_context: dict,
    top_k: int = 5
) -> list[MemoryResult]:
    """Retrieve relevant memories to inject into agent context."""

    # Generate embedding for the current task
    embedding = await embed_text(task_description)

    # Semantic search with type filtering
    query = """
        SELECT id, content, metadata,
               1 - (embedding <=> $1::vector) AS similarity
        FROM code_memories
        WHERE memory_type = ANY($2)
          AND (valid_until IS NULL OR valid_until > NOW())
        ORDER BY embedding <=> $1::vector
        LIMIT $3
    """

    results = await db.fetch(
        query,
        embedding,
        AGENT_MEMORY_TYPES[agent_name],
        top_k
    )

    # Update access tracking
    await db.execute(
        "UPDATE code_memories SET access_count = access_count + 1, last_accessed = NOW() WHERE id = ANY($1)",
        [r["id"] for r in results]
    )

    return [MemoryResult(**r) for r in results if r["similarity"] > 0.7]

# Memory type mappings per agent
AGENT_MEMORY_TYPES = {
    "spec":       ["spec_template"],
    "architect":  ["architecture_pattern", "spec_template"],
    "frontend":   ["code_pattern"],
    "backend":    ["code_pattern"],
    "reviewer":   ["review_finding"],
    "qa":         ["code_pattern", "bug_fix"],
    "security":   ["review_finding"],
    "devops":     ["deploy_config", "architecture_pattern"],
    "debug":      ["bug_fix", "code_pattern"],
    "docs":       ["spec_template"],
    "deploy":     ["deploy_config"],
    "monitor":    ["post_deploy_issue", "bug_fix"],
}
```

### 9.4 Memory Consolidation

Periodic job to prevent unbounded growth:

```python
# Run weekly via Celery beat
@celery_app.task
async def consolidate_memories():
    """Deduplicate and prune stale memories."""

    # 1. Expire old memories with valid_until
    await db.execute(
        "UPDATE code_memories SET valid_until = NOW() WHERE valid_until < NOW()"
    )

    # 2. Prune memories never accessed in 90 days
    await db.execute("""
        DELETE FROM code_memories
        WHERE last_accessed < NOW() - INTERVAL '90 days'
          AND access_count < 3
    """)

    # 3. Deduplicate by similarity (merge near-identical memories)
    # ... (cosine similarity threshold 0.95)
```

### 9.5 File-System Coordination (Preserved)

Agents still coordinate through the shared project volume for **current-project** artifacts. The file system eliminates the telephone game for raw code and spec files:

```
/projects/{project_id}/
├── spec/
│   ├── requirements.json          # Structured spec (Pydantic-validated)
│   └── architecture.md
├── src/
│   ├── frontend/
│   └── backend/
├── tests/
├── docs/
│   └── README.md
├── .agent/
│   ├── task_plan.json
│   ├── review_findings.json       # Aggregated review council output
│   ├── test_results.json
│   ├── debug_logs/
│   └── consensus_history.json     # Review cycle history
└── .git/
```

### 9.6 Context Injection Budget

| Agent | Injected Files | Memory Query | Max Context |
|---|---|---|---|
| Spec Agent | User prompt | Similar past specs | ~8K tokens |
| Architect Agent | `requirements.json` + `functional_spec.md` | Past architecture patterns | ~16K tokens |
| Frontend Agent | `architecture.md` + `api_contract.json` + `file_tree.json` + review feedback | Similar frontend patterns | ~16K tokens |
| Backend Agent | `architecture.md` + `api_contract.json` + `data_models.json` + review feedback | Similar backend patterns | ~16K tokens |
| Reviewer Agent | `src/*` + `spec/*` + `api_contract.json` | Past review patterns | ~20K tokens |
| QA Agent | `src/*` + `spec/requirements.json` | Past test patterns | ~16K tokens |
| Security Agent | `src/*` | Past vulnerability patterns | ~16K tokens |
| DevOps Agent | `src/*` + `package.json` + config files | Past deploy configs | ~12K tokens |
| Debug Agent | Failing source + errors + `api_contract.json` | Past bug fix patterns | ~16K tokens |
| Docs Agent | `src/*` + `spec/*` + `api_contract.json` | Doc templates | ~12K tokens |
| Deploy Agent | `package.json` + DevOps configs | Past deploy configs | ~4K tokens |
| Post-Deploy Monitor | Deployment URL + `api_contract.json` + health logs | Past post-deploy issues | ~8K tokens |

---

## 10. GitHub Integration Design

### 10.1 GitHub Service Architecture

The GitHub Service encapsulates all Git operations behind an internal API:

```python
# GitHub Service internal API
class GitHubService:
    async def create_repository(self, name: str, user_token: str) -> RepoInfo:
        """Create a new GitHub repository."""
        ...

    async def commit_files(self, project_id: str, message: str, files: list[str]) -> str:
        """Stage and commit files, return commit SHA."""
        ...

    async def push(self, project_id: str, remote: str = "origin", branch: str = "main") -> None:
        """Push local commits to remote."""
        ...

    async def create_pull_request(self, project_id: str, title: str, body: str) -> str:
        """Create a PR (Phase 2). Returns PR URL."""
        ...
```

### 10.2 Commit Strategy

```
Phase: Planning
  → "feat(spec): generate project specification"

Phase: Development
  → "feat(app): implement application code"
  → "feat(frontend): add HTML/CSS/JS frontend"
  → "feat(backend): add Node.js/Express backend"

Phase: Review Fixes
  → "refactor: apply review council feedback (cycle N)"

Phase: Bug Fixes
  → "fix: resolve test failures (debug attempt N)"

Phase: Documentation
  → "docs: add README and API documentation"

Phase: Deployment
  → "chore: configure deployment settings"
```

### 10.3 Authentication

- User provides GitHub **Personal Access Token (PAT)** with `repo` scope.
- Token encrypted at rest with **Fernet symmetric encryption** (Python `cryptography` library) in PostgreSQL.
- Token decrypted only in-memory during Git operations within the GitHub Service.
- **Never** passed to LLM context or logged.

```python
# Token encryption
from cryptography.fernet import Fernet

class TokenManager:
    def __init__(self, encryption_key: str):
        self.fernet = Fernet(encryption_key.encode())

    def encrypt(self, token: str) -> str:
        return self.fernet.encrypt(token.encode()).decode()

    def decrypt(self, encrypted: str) -> str:
        return self.fernet.decrypt(encrypted.encode()).decode()
```

---

## 11. Deployment Flow

### 11.1 Target Platform: Vercel (MVP)

Unchanged rationale: zero-config, free tier, API-driven, automatic HTTPS.

### 11.2 Deployment Service Architecture

```python
# Deployment Service internal API
class DeploymentService:
    async def deploy_to_vercel(
        self,
        project_id: str,
        github_url: str,
        vercel_token: str
    ) -> DeploymentResult:
        """Trigger Vercel deployment and poll until complete."""
        ...

    async def check_status(self, deployment_id: str) -> DeploymentStatus:
        """Check deployment status."""
        ...

    async def get_live_url(self, deployment_id: str) -> str:
        """Get the live deployment URL."""
        ...
```

### 11.3 Deployment Pipeline

```
┌──────────────┐     ┌────────────────┐     ┌──────────────┐
│ Git Push     │────►│ Vercel GitHub   │────►│ Build +      │
│ (GitHub Svc) │     │ Integration    │     │ Deploy       │
└──────────────┘     └────────────────┘     └──────┬───────┘
                                                   │
                                            ┌──────▼───────┐
                                            │ Status Poll  │
                                            │ (Deployment  │
                                            │  Service)    │
                                            └──────┬───────┘
                                                   │
                                            ┌──────▼───────┐
                                            │ Live URL     │
                                            │ → WebSocket  │
                                            └──────────────┘
```

### 11.4 Pre-Deploy Validation

```python
async def validate_for_deployment(project_id: str) -> list[str]:
    """Return list of validation errors (empty = ready to deploy)."""
    errors = []

    # 1. All tests must pass
    test_results = await get_test_results(project_id)
    if not test_results or not test_results.passed:
        errors.append("Tests have not passed")

    # 2. package.json must have start/build script
    pkg = await read_project_file(project_id, "package.json")
    if "start" not in pkg.get("scripts", {}):
        errors.append("package.json missing 'start' script")

    # 3. No critical security findings
    findings = await get_security_findings(project_id)
    if any(f.severity == "critical" for f in findings):
        errors.append("Unresolved critical security findings")

    return errors
```

---

## 12. Observability Design

### 12.1 Observability Service Architecture

```
┌─────────────────────────────────────────────────────┐
│              Observability Service                    │
│                                                       │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────┐ │
│  │ structlog   │  │ Prometheus   │  │ WebSocket   │ │
│  │ (Structured │  │ Metrics      │  │ Event       │ │
│  │  Logging)   │  │ Exporter     │  │ Fan-out     │ │
│  └──────┬──────┘  └──────┬───────┘  └──────┬──────┘ │
│         │                │                  │        │
│  ┌──────▼──────┐  ┌──────▼───────┐  ┌──────▼──────┐ │
│  │ JSON logs   │  │ Grafana      │  │ Dashboard   │ │
│  │ (stdout)    │  │ Dashboards   │  │ (Next.js)   │ │
│  └─────────────┘  └──────────────┘  └─────────────┘ │
│                                                       │
│  ┌─────────────────────────────────────────────────┐ │
│  │           Cost Tracking Engine                   │ │
│  │  Per-project, per-agent, per-model accounting   │ │
│  └─────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────┘
```

### 12.2 Structured Logging with structlog

```python
import structlog

logger = structlog.get_logger()

# Example: agent task completion log
logger.info(
    "agent_task_completed",
    project_id=project_id,
    task_id=task_id,
    agent="developer",
    phase="code_generation",
    duration_ms=4523,
    tokens_used={"prompt": 2100, "completion": 1800},
    model="claude-sonnet-4",
    files_written=["src/app.js", "src/routes/api.js"],
    review_cycle=1,
)
```

### 12.3 Prometheus Metrics

```python
from prometheus_client import Counter, Histogram, Gauge

# Project metrics
project_duration = Histogram(
    "project_duration_seconds", "Total project duration",
    buckets=[60, 120, 300, 600, 900]
)
project_status = Counter(
    "project_status_total", "Project completion status",
    ["status"]  # complete, failed, escalated
)

# Agent metrics
agent_task_duration = Histogram(
    "agent_task_duration_seconds", "Agent task duration",
    ["agent_name", "task_type"]
)
agent_task_retries = Counter(
    "agent_task_retries_total", "Agent task retries",
    ["agent_name", "failure_type"]
)

# Review Council metrics
review_cycles = Histogram(
    "review_council_cycles", "Number of review cycles before approval",
    buckets=[1, 2, 3]
)
consensus_score = Histogram(
    "consensus_score", "Consensus engine score",
    buckets=[0, 5, 10, 15, 20, 30]
)

# LLM metrics
llm_request_duration = Histogram(
    "llm_request_duration_seconds", "LLM API call duration",
    ["provider", "model"]
)
llm_tokens_used = Counter(
    "llm_tokens_total", "LLM tokens consumed",
    ["provider", "model", "direction"]  # direction: prompt/completion
)
llm_cost_usd = Counter(
    "llm_cost_usd_total", "LLM API cost in USD",
    ["provider", "model", "agent_name"]
)

# Sandbox metrics
sandbox_execution_duration = Histogram(
    "sandbox_execution_seconds", "Sandbox command execution time",
    ["command_type"]  # npm_install, npm_test, npm_build
)
sandbox_pool_size = Gauge(
    "sandbox_pool_size", "Current sandbox pool size",
    ["state"]  # idle, active
)
```

### 12.4 Real-Time Dashboard Events

```python
# WebSocket event types
class DashboardEvent(BaseModel):
    project_id: str
    timestamp: datetime
    event_type: Literal[
        "state_change", "agent_started", "agent_completed",
        "review_finding", "consensus_decision", "test_result",
        "debug_attempt", "deployment_status", "error", "cost_update"
    ]
    payload: dict

# Example events
# Agent started
{"event_type": "agent_started", "payload": {"agent": "reviewer", "task": "code_review"}}

# Review finding
{"event_type": "review_finding", "payload": {"agent": "security", "severity": "high", "description": "XSS vulnerability in user input"}}

# Consensus decision
{"event_type": "consensus_decision", "payload": {"decision": "reject", "score": 18.5, "cycle": 1}}

# Debug attempt
{"event_type": "debug_attempt", "payload": {"attempt": 2, "fixed_files": ["src/app.js"], "tests_passing": 8, "tests_total": 10}}
```

### 12.5 Cost Tracking

```sql
-- Per-project cost tracking table
CREATE TABLE project_costs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id UUID NOT NULL REFERENCES projects(id),
    agent_name VARCHAR(100) NOT NULL,
    model VARCHAR(100) NOT NULL,
    provider VARCHAR(50) NOT NULL,
    prompt_tokens INT NOT NULL,
    completion_tokens INT NOT NULL,
    cost_usd DECIMAL(10, 6) NOT NULL,
    task_id UUID,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Materialized view for dashboard
CREATE MATERIALIZED VIEW project_cost_summary AS
SELECT
    project_id,
    agent_name,
    SUM(prompt_tokens) as total_prompt_tokens,
    SUM(completion_tokens) as total_completion_tokens,
    SUM(cost_usd) as total_cost_usd,
    COUNT(*) as total_calls
FROM project_costs
GROUP BY project_id, agent_name;
```

---

## 13. Recommended Tech Stack

### 13.1 Full Stack (v2.0)

| Layer | Technology | Rationale |
|---|---|---|
| **Frontend** | Next.js 16 (App Router) | SSR, WebSocket support, Vercel-native |
| **Backend API** | FastAPI (Python 3.12+) | Async, Pydantic, Python AI ecosystem |
| **Orchestration** | LangGraph | Graph-based state machine, checkpointing, human-in-the-loop |
| **Task Queue** | Celery + Redis | Mature, Python-native, supports priorities and routing |
| **Database** | PostgreSQL 16 + pgvector | ACID, relational integrity, vector search |
| **Cache** | Redis 7 | Session cache, Celery broker, pub/sub for WebSocket |
| **Containerization** | Docker + Docker Compose | Sandbox isolation, reproducible stack |
| **LLM (Primary)** | Google Gemini (google-genai SDK) | Strong reasoning, long context, competitive pricing |
| **LLM (Secondary)** | Anthropic Claude (anthropic SDK) | Best code generation, safety-aware |
| **LLM (Tertiary)** | OpenAI-compatible (openai SDK) | Broad compatibility, fallback |
| **Embedding** | OpenAI text-embedding-3-small | 1536 dimensions, good cost/quality ratio |
| **Git** | GitPython | Programmatic Git operations in Python |
| **GitHub** | PyGithub / httpx | GitHub REST API integration |
| **Deployment** | Vercel API (httpx) | Free tier, zero-config |
| **Logging** | structlog | Structured JSON logging, async-friendly |
| **Metrics** | Prometheus + Grafana | Industry standard, self-hosted |
| **Auth** | PyJWT + bcrypt | Stateless JWT authentication |
| **Validation** | Pydantic v2 | Runtime schema validation, automatic OpenAPI |
| **ORM** | SQLAlchemy 2.0 + asyncpg | Async PostgreSQL, type-safe queries |
| **Migrations** | Alembic | Database schema versioning |

### 13.2 Why LangGraph Now (vs "Revisit in Phase 2")

The v1.0 architecture deferred LangGraph. The v2.0 architecture adopts it because:

| v1.0 Concern | v2.0 Resolution |
|---|---|
| "Learning curve" | LangGraph's `StateGraph` API is straightforward; the graph topology maps directly to our agent pipeline |
| "BullMQ + custom DAG is more transparent" | Custom DAG reimplements what LangGraph provides natively (checkpointing, branching, parallel fan-out) |
| "Simpler for a student project" | The Review Council's parallel fan-out + consensus + conditional retry is complex enough to justify a framework |
| "Phase 2 complexity" | We are now at Phase 2 scope (10+ agents, review council, multi-provider) |

**Tradeoff accepted:** LangGraph adds a framework dependency. Mitigation: agent logic (LLM calls, file I/O) is decoupled from the graph topology — agents can be tested independently.

---

## 14. Architecture Tradeoffs

### 14.1 Decisions and Rationale

| Decision | Alternative Considered | Why This Choice | Accepted Risk |
|---|---|---|---|
| **FastAPI** over Express.js | Express.js, Django | Python-first AI ecosystem, native async, Pydantic | Frontend team needs JS ↔ Python context switch |
| **PostgreSQL + pgvector** over MongoDB | MongoDB, Qdrant, Pinecone | Single database for relational + vector; ACID; no separate vector DB | pgvector ANN recall slightly lower than dedicated vector DBs |
| **LangGraph** over custom DAG | BullMQ custom, CrewAI, AutoGen | Native checkpointing, parallel fan-out, human-in-the-loop | Framework lock-in; must track LangGraph breaking changes |
| **Celery** over BullMQ | BullMQ, Dramatiq, Huey | Python-native, battle-tested, routing/priorities | Heavier than BullMQ; Redis broker less durable than RabbitMQ |
| **Review Council** over single pass | Single test-then-fix | Multi-perspective quality (security, code quality, tests) | 3x review tokens per project; added latency |
| **Multi-provider LLM** over single | OpenAI-only | Redundancy, cost optimization, model specialization | Provider-specific prompt tuning needed |
| **Monorepo** | Polyrepo microservices | Shared types, single CI, simpler local dev | Services share a Python runtime (version coupling) |
| **Docker** over Firecracker | Firecracker microVMs, gVisor | Simpler, widely available, sufficient for MVP | Weaker isolation than microVMs |
| **structlog** over Python logging | stdlib logging, loguru | Structured JSON, async-friendly, processor pipeline | Smaller community than loguru |

### 14.2 Known Limitations

1. **Single output tech stack in MVP:** Only generates HTML/CSS/JS/Node.js apps. The architecture supports adding stacks via Agent Registry without code changes.
2. **Review Council adds latency:** 4 parallel LLM calls + consensus adds ~30-60 seconds per review cycle. Mitigated by parallel fan-out.
3. **pgvector is not a dedicated vector DB:** Slightly lower recall than Qdrant/Pinecone for very large embedding collections (>1M). Sufficient for MVP scale.
4. **LangGraph version sensitivity:** As a relatively young framework, breaking changes between versions are possible. Pin the version strictly.
5. **Python backend with JS frontend:** Context-switching cost for full-stack development. Mitigated by clear API contract (OpenAPI) and shared types via code generation.

---

## 15. MVP vs Future Version

| Capability | MVP (Current) | Phase 2 (3-6 months) | Phase 3+ (6-12 months) |
|---|---|---|---|
| **Backend** | FastAPI monolith | FastAPI + separate worker services | Full microservice decomposition |
| **Agents** | Spec, Architect, Frontend, Backend, Reviewer, QA, Security, DevOps, Debug, Docs, Deploy, Post-Deploy Monitor (13 total) | + Performance, Accessibility, Database agents | + Migration, Scaling, Cost Optimizer agents |
| **Review Council** | 4 reviewers (Reviewer + QA + Security + DevOps) | + Performance Reviewer, Accessibility Reviewer | + Domain-specific reviewers |
| **Tech Stacks** | HTML/CSS/JS + Node.js | + React, Python/Flask, Go | + Java/Spring, mobile |
| **Testing** | Unit tests (Jest) | + Integration, E2E (Playwright) | + Performance, load tests |
| **Git** | Auto-commit + push | + PR creation, branch strategy | + Multi-repo, merge resolution |
| **Deployment** | Vercel only | + Netlify, Railway | + AWS, Kubernetes |
| **Memory** | pgvector (pattern retrieval) | + Cross-project learning, user preference memory | + Temporal knowledge graph |
| **Observability** | structlog + Prometheus + WebSocket | + Grafana dashboards, PagerDuty alerts | + OpenTelemetry distributed tracing |
| **Concurrency** | 5-10 concurrent projects | 20-50 concurrent projects | 100+ with horizontal scaling |
| **LLM Providers** | Gemini + Claude + OpenAI-compatible | + Local models (Ollama), fine-tuned models | + Custom trained models |
| **Human-in-the-loop** | Optional spec review, deploy approval | Inline code review, iterative refinement | Full conversational iteration |

---

## 16. Assumptions from the PRD

| # | Assumption | PRD Reference | Impact on Architecture |
|---|---|---|---|
| 1 | "Simple web applications" means HTML/CSS/JS + Node.js backend — not React/Vue SPAs in MVP | §5 MVP Scope | Developer Agent constrained to vanilla web stack |
| 2 | The 15-minute performance target includes all phases including review council cycles | §6 Performance | Review council limited to 3 cycles; aggressive agent timeouts |
| 3 | "Multiple concurrent users" means 5-10 in MVP, scaling to 100+ | §6 Scalability | PostgreSQL + Celery sufficient; no Kubernetes yet |
| 4 | "Bug fixing" means build/test failures, not production runtime bugs | §4, §5 | Debug Agent operates only within sandbox |
| 5 | "PaaS deployment" = Vercel as primary target | §5 MVP Scope | Deployment Service wraps Vercel API |
| 6 | MVP includes basic security review (Security Agent in Review Council) despite PRD deferring to Phase 2 | §9 Roadmap | Security Agent implemented as lightweight OWASP checker |
| 7 | Users provide GitHub PAT and Vercel token directly (no OAuth in MVP) | §4 | Simple encrypted token storage |
| 8 | Platform runs as Docker Compose stack locally | Student project | No cloud deployment of the platform itself in MVP |
| 9 | Human-in-the-loop is optional — system can run fully autonomously | §4, §7 | LangGraph `interrupt_before` is configurable |
| 10 | Review Council consensus threshold (score ≤ 15) is tunable without code changes | New in v2.0 | Threshold stored in config, adjustable at runtime |

---

## Appendix A: Project Directory Structure

```
multi-agent-coding-platform/
├── docs/
│   ├── prd.md
│   └── architecture.md              ← This document
│
├── frontend/                         # Next.js 16 dashboard
│   ├── app/
│   ├── components/
│   └── package.json
│
├── backend/                          # FastAPI + LangGraph (Python)
│   ├── app/
│   │   ├── main.py                   # FastAPI entrypoint
│   │   ├── config.py                 # Settings (Pydantic BaseSettings)
│   │   ├── models/                   # SQLAlchemy models
│   │   │   ├── project.py
│   │   │   ├── task.py
│   │   │   ├── agent.py
│   │   │   ├── memory.py
│   │   │   └── cost.py
│   │   ├── api/                      # FastAPI routes
│   │   │   ├── projects.py
│   │   │   ├── auth.py
│   │   │   └── websocket.py
│   │   ├── services/                 # Dedicated service modules
│   │   │   ├── agent_registry.py
│   │   │   ├── memory_service.py
│   │   │   ├── sandbox_service.py
│   │   │   ├── github_service.py
│   │   │   ├── deployment_service.py
│   │   │   └── observability_service.py
│   │   ├── agents/                   # Agent implementations (13 agents)
│   │   │   ├── spec_agent.py
│   │   │   ├── architect_agent.py
│   │   │   ├── frontend_agent.py
│   │   │   ├── backend_agent.py
│   │   │   ├── reviewer_agent.py
│   │   │   ├── qa_agent.py
│   │   │   ├── security_agent.py
│   │   │   ├── devops_agent.py
│   │   │   ├── debug_agent.py
│   │   │   ├── docs_agent.py
│   │   │   ├── deploy_agent.py
│   │   │   └── post_deploy_monitor_agent.py
│   │   ├── orchestrator/             # LangGraph orchestration
│   │   │   ├── graph.py              # Main graph definition
│   │   │   ├── state.py              # ProjectState TypedDict
│   │   │   ├── nodes.py              # Graph node implementations
│   │   │   ├── routing.py            # Conditional edge functions
│   │   │   └── review_council.py     # Review council subgraph
│   │   ├── llm_gateway/              # Multi-provider LLM gateway
│   │   │   ├── gateway.py
│   │   │   ├── providers/
│   │   │   │   ├── gemini.py
│   │   │   │   ├── claude.py
│   │   │   │   └── openai_compat.py
│   │   │   ├── router.py
│   │   │   └── cost_calculator.py
│   │   └── utils/
│   │       ├── encryption.py
│   │       └── embedding.py
│   ├── migrations/                   # Alembic migrations
│   │   └── versions/
│   ├── tests/
│   ├── alembic.ini
│   ├── pyproject.toml
│   └── requirements.txt
│
├── docker/
│   ├── sandbox/
│   │   └── Dockerfile                # Sandbox base image
│   ├── backend.Dockerfile            # Backend service image
│   └── docker-compose.yml            # Full local stack
│
├── .env.example
└── README.md
```

---

## Appendix B: API Contract Summary

### REST Endpoints (FastAPI)

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/auth/register` | Register a new user |
| `POST` | `/api/v1/auth/login` | Login, receive JWT |
| `POST` | `/api/v1/auth/refresh` | Refresh access token |
| `POST` | `/api/v1/projects` | Submit a new project prompt |
| `GET` | `/api/v1/projects` | List user's projects |
| `GET` | `/api/v1/projects/{id}` | Get project details + status |
| `GET` | `/api/v1/projects/{id}/logs` | Get agent execution logs |
| `GET` | `/api/v1/projects/{id}/artifacts` | Download generated code |
| `GET` | `/api/v1/projects/{id}/costs` | Get cost breakdown |
| `GET` | `/api/v1/projects/{id}/reviews` | Get review council findings |
| `POST` | `/api/v1/projects/{id}/retry` | Retry a failed project |
| `POST` | `/api/v1/projects/{id}/approve` | Approve spec / deploy (human-in-the-loop) |
| `DELETE` | `/api/v1/projects/{id}` | Cancel/delete a project |
| `GET` | `/api/v1/agents` | List registered agents |
| `GET` | `/api/v1/agents/{id}/health` | Agent health status |
| `GET` | `/docs` | Auto-generated OpenAPI docs (Swagger UI) |

### WebSocket Events

| Event | Direction | Payload |
|---|---|---|
| `project:state_change` | Server → Client | `{ project_id, from_state, to_state, timestamp }` |
| `project:agent_started` | Server → Client | `{ project_id, agent, task_type, timestamp }` |
| `project:agent_completed` | Server → Client | `{ project_id, agent, duration_ms, tokens_used }` |
| `project:review_finding` | Server → Client | `{ project_id, agent, severity, description }` |
| `project:consensus` | Server → Client | `{ project_id, decision, score, cycle }` |
| `project:test_result` | Server → Client | `{ project_id, passed, total, failures }` |
| `project:debug_attempt` | Server → Client | `{ project_id, attempt, fixed_files }` |
| `project:error` | Server → Client | `{ project_id, error, recoverable }` |
| `project:deployed` | Server → Client | `{ project_id, url, timestamp }` |
| `project:cost_update` | Server → Client | `{ project_id, agent, cost_usd, cumulative_usd }` |
| `project:complete` | Server → Client | `{ project_id, summary, github_url, deploy_url }` |

---

## Appendix C: Database Schema Overview (PostgreSQL)

```sql
-- Core tables
CREATE TABLE users (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email VARCHAR(255) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    github_token_encrypted TEXT,
    vercel_token_encrypted TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE projects (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES users(id),
    prompt TEXT NOT NULL,
    status VARCHAR(50) NOT NULL DEFAULT 'SUBMITTED',
    current_phase VARCHAR(50),
    github_url TEXT,
    deployment_url TEXT,
    spec JSONB,
    review_cycles INT DEFAULT 0,
    debug_attempts INT DEFAULT 0,
    total_cost_usd DECIMAL(10, 6) DEFAULT 0,
    error_message TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    completed_at TIMESTAMPTZ
);

CREATE TABLE tasks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id UUID NOT NULL REFERENCES projects(id),
    task_type VARCHAR(50) NOT NULL,
    agent_id UUID REFERENCES agent_definitions(id),
    status VARCHAR(50) NOT NULL DEFAULT 'PENDING',
    attempt INT DEFAULT 1,
    max_retries INT DEFAULT 3,
    input_context JSONB,
    output JSONB,
    error TEXT,
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE agent_definitions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name VARCHAR(100) UNIQUE NOT NULL,
    role VARCHAR(50) NOT NULL,
    capabilities TEXT[] DEFAULT '{}',
    system_prompt TEXT NOT NULL,
    model_preference VARCHAR(100),
    model_fallback VARCHAR(100),
    max_concurrency INT DEFAULT 3,
    is_active BOOLEAN DEFAULT TRUE,
    prompt_version INT DEFAULT 1,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE review_findings (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id UUID NOT NULL REFERENCES projects(id),
    task_id UUID NOT NULL REFERENCES tasks(id),
    agent_name VARCHAR(100) NOT NULL,
    cycle INT NOT NULL,
    severity VARCHAR(20) NOT NULL,
    category VARCHAR(50),
    file_path TEXT,
    line_range INT[],
    description TEXT NOT NULL,
    suggested_fix TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE project_costs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id UUID NOT NULL REFERENCES projects(id),
    task_id UUID REFERENCES tasks(id),
    agent_name VARCHAR(100) NOT NULL,
    model VARCHAR(100) NOT NULL,
    provider VARCHAR(50) NOT NULL,
    prompt_tokens INT NOT NULL,
    completion_tokens INT NOT NULL,
    cost_usd DECIMAL(10, 6) NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- pgvector memory table (see Section 9)
CREATE TABLE code_memories (...);

-- Indexes
CREATE INDEX idx_projects_user ON projects(user_id);
CREATE INDEX idx_projects_status ON projects(status);
CREATE INDEX idx_tasks_project ON tasks(project_id);
CREATE INDEX idx_tasks_status ON tasks(status);
CREATE INDEX idx_findings_project ON review_findings(project_id, cycle);
CREATE INDEX idx_costs_project ON project_costs(project_id);
```

---

*End of Architecture Document — v2.0*
