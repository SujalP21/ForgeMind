"""
Pydantic Schemas.

Provides data validation and serialization for API requests and responses.
All schemas inherit from a common base that enables ORM mode for seamless
integration with SQLAlchemy models.
"""

from app.schemas.common import (
    BaseSchema,
    PaginatedResponse,
    ErrorResponse,
    HealthCheckResponse,
    WebSocketEvent,
)
from app.schemas.auth import (
    UserRegister,
    UserLogin,
    Token,
    UserResponse,
    TokenUpdate,
)
from app.schemas.project import (
    ProjectCreate,
    ProjectUpdate,
    ProjectResponse,
    ProjectWithTasksResponse,
)
from app.schemas.task import (
    TaskCreate,
    TaskUpdate,
    TaskResponse,
)
from app.schemas.agent import (
    AgentCreate,
    AgentUpdate,
    AgentResponse,
)
from app.schemas.review import (
    ReviewFindingCreate,
    ReviewFindingResponse,
    ConsensusResult,
)
from app.schemas.deployment import (
    DeploymentRequest,
    DeploymentResponse,
)

__all__ = [
    # Common
    "BaseSchema",
    "PaginatedResponse",
    "ErrorResponse",
    "HealthCheckResponse",
    "WebSocketEvent",
    # Auth
    "UserRegister",
    "UserLogin",
    "Token",
    "UserResponse",
    "TokenUpdate",
    # Project
    "ProjectCreate",
    "ProjectUpdate",
    "ProjectResponse",
    "ProjectWithTasksResponse",
    # Task
    "TaskCreate",
    "TaskUpdate",
    "TaskResponse",
    # Agent
    "AgentCreate",
    "AgentUpdate",
    "AgentResponse",
    # Review
    "ReviewFindingCreate",
    "ReviewFindingResponse",
    "ConsensusResult",
    # Deployment
    "DeploymentRequest",
    "DeploymentResponse",
]
