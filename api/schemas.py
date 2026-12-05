from enum import Enum
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field


class TaskStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class TaskCreateRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        description="Consulta del cliente o solicitud de cotización",
        examples=["Quiero cotizar 20 cajas de Fra-Nui de chocolate con leche"]
    )
    thread_id: Optional[str] = Field(
        default=None,
        description="Identificador de hilo para persistencia; si se omite, se usa el task_id"
    )


class TaskApprovalRequest(BaseModel):
    approved: bool = Field(
        ...,
        description="True para aprobar la cotización, False para rechazarla"
    )
    feedback: Optional[str] = Field(
        default="",
        description="Motivo del rechazo o aclaración del supervisor humano"
    )


class TaskResponse(BaseModel):
    task_id: str
    thread_id: str
    status: TaskStatus
    result: Optional[Dict[str, Any]] = None
    approval_context: Optional[Dict[str, Any]] = None
    token_usage: Optional[Dict[str, int]] = None
    error: Optional[str] = None
