"""
All database enums — used by SQLAlchemy models and Pydantic schemas.
Single source of truth for status/type values across the system.
"""

import enum


# ─── Project Enums ────────────────────────────────────────────────────────────

class ProjectStatus(str, enum.Enum):
    SUBMITTED    = "SUBMITTED"
    WAITING_FOR_LLM_APPROVAL = "WAITING_FOR_LLM_APPROVAL"
    PLANNING     = "PLANNING"
    ARCHITECTING = "ARCHITECTING"
    CODING       = "CODING"
    REVIEWING    = "REVIEWING"
    REVISING     = "REVISING"
    TESTING      = "TESTING"
    DEBUGGING    = "DEBUGGING"
    STARTING     = "STARTING"
    HEALTH_CHECKING = "HEALTH_CHECKING"
    BROWSER_TESTING = "BROWSER_TESTING"
    DOCUMENTING  = "DOCUMENTING"
    COMMITTING   = "COMMITTING"
    WAITING_FOR_DEPLOY_APPROVAL = "WAITING_FOR_DEPLOY_APPROVAL"
    DEPLOYING    = "DEPLOYING"
    MONITORING   = "MONITORING"
    COMPLETE     = "COMPLETE"
    FAILED       = "FAILED"
    CANCELLED    = "CANCELLED"
    NEEDS_REVIEW = "NEEDS_REVIEW"


# ─── Task Enums ───────────────────────────────────────────────────────────────

class TaskType(str, enum.Enum):
    SPEC_GENERATE      = "SPEC_GENERATE"
    ARCHITECTURE_DESIGN = "ARCHITECTURE_DESIGN"
    FRONTEND_GENERATE  = "FRONTEND_GENERATE"
    BACKEND_GENERATE   = "BACKEND_GENERATE"
    CODE_REVIEW        = "CODE_REVIEW"
    QA_REVIEW          = "QA_REVIEW"
    SECURITY_REVIEW    = "SECURITY_REVIEW"
    DEVOPS_REVIEW      = "DEVOPS_REVIEW"
    CONSENSUS          = "CONSENSUS"
    TEST_RUN           = "TEST_RUN"
    DEBUG_FIX          = "DEBUG_FIX"
    DOC_GENERATE       = "DOC_GENERATE"
    GIT_COMMIT         = "GIT_COMMIT"
    GIT_PUSH           = "GIT_PUSH"
    DEPLOY             = "DEPLOY"
    POST_DEPLOY_MONITOR = "POST_DEPLOY_MONITOR"
    POST_DEPLOY_DEBUG  = "POST_DEPLOY_DEBUG"
    APP_START           = "APP_START"
    HEALTH_CHECK        = "HEALTH_CHECK"
    BROWSER_TEST        = "BROWSER_TEST"


class TaskStatus(str, enum.Enum):
    PENDING   = "PENDING"
    QUEUED    = "QUEUED"
    RUNNING   = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED    = "FAILED"
    ESCALATED = "ESCALATED"
    SKIPPED   = "SKIPPED"


# ─── Agent Enums ──────────────────────────────────────────────────────────────

class AgentRole(str, enum.Enum):
    SPEC_GENERATION      = "spec_generation"
    ARCHITECTURE_DESIGN  = "architecture_design"
    FRONTEND_CODE_GEN    = "frontend_code_generation"
    BACKEND_CODE_GEN     = "backend_code_generation"
    CODE_REVIEW          = "code_review"
    QA_REVIEW            = "qa_review"
    SECURITY_REVIEW      = "security_review"
    DEVOPS_REVIEW        = "devops_review"
    DEBUG_FIX            = "debug_fix"
    DOC_GENERATION       = "doc_generation"
    DEPLOYMENT           = "deployment"
    POST_DEPLOY_MONITOR  = "post_deploy_monitoring"


class AgentTier(int, enum.Enum):
    PLANNING   = 1
    CODE_GEN   = 2
    REVIEW     = 3
    DELIVERY   = 4
    MONITORING = 5


# ─── Review Enums ─────────────────────────────────────────────────────────────

class FindingSeverity(str, enum.Enum):
    CRITICAL = "critical"
    HIGH     = "high"
    MEDIUM   = "medium"
    LOW      = "low"
    INFO     = "info"


class FindingCategory(str, enum.Enum):
    SECURITY        = "security"
    CODE_QUALITY    = "code_quality"
    SPEC_ADHERENCE  = "spec_adherence"
    TEST_COVERAGE   = "test_coverage"
    PERFORMANCE     = "performance"
    DEPLOYMENT      = "deployment"
    DOCUMENTATION   = "documentation"
    ACCESSIBILITY   = "accessibility"


# ─── Memory Enums ─────────────────────────────────────────────────────────────

class MemoryType(str, enum.Enum):
    SPEC_TEMPLATE       = "spec_template"
    ARCHITECTURE_PATTERN = "architecture_pattern"
    CODE_PATTERN        = "code_pattern"
    BUG_FIX             = "bug_fix"
    REVIEW_FINDING      = "review_finding"
    DEPLOY_CONFIG       = "deploy_config"
    POST_DEPLOY_ISSUE   = "post_deploy_issue"


# ─── LLM Provider Enums ───────────────────────────────────────────────────────

class LLMProvider(str, enum.Enum):
    GEMINI  = "gemini"
    CLAUDE  = "claude"
    OPENAI  = "openai"
