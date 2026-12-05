import uuid
from typing import Any, Dict
from fastapi import APIRouter, BackgroundTasks, HTTPException, status
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from api.schemas import (
    TaskApprovalRequest,
    TaskCreateRequest,
    TaskResponse,
    TaskStatus,
)
from agents.graph import graph

router = APIRouter(prefix="/tasks", tags=["Tasks"])

# Almacén en memoria para el seguimiento de tareas
tasks_db: Dict[str, dict] = {}


def _update_task_from_state(task: dict, state: Any) -> None:
    task["token_usage"] = state.values.get("token_usage")

    if state.next:
        task["status"] = TaskStatus.AWAITING_APPROVAL
        interrupt_val = None
        if state.tasks and state.tasks[0].interrupts:
            interrupt_val = state.tasks[0].interrupts[0].value
        task["approval_context"] = interrupt_val
        return

    messages = state.values.get("messages", [])
    task["status"] = TaskStatus.COMPLETED
    task["approval_context"] = None
    task["result"] = {
        "final_message": messages[-1].content if messages else "",
    }
    proposal = state.values.get("budget_proposal")
    if proposal is not None:
        task["result"]["budget_proposal"] = proposal


async def run_graph_task(task_id: str, query: str, thread_id: str):
    """Ejecuta el grafo en segundo plano y actualiza el estado de la tarea."""
    tasks_db[task_id]["status"] = TaskStatus.RUNNING
    config = {"configurable": {"thread_id": thread_id}}

    try:
        async for _ in graph.astream(
            {"messages": [HumanMessage(content=query)]},
            config=config,
            stream_mode="values",
        ):
            pass

        state = graph.get_state(config)
        _update_task_from_state(tasks_db[task_id], state)
    except Exception as e:
        tasks_db[task_id]["status"] = TaskStatus.FAILED
        tasks_db[task_id]["error"] = str(e)


@router.post("", response_model=TaskResponse, status_code=status.HTTP_202_ACCEPTED)
async def create_task(request: TaskCreateRequest, background_tasks: BackgroundTasks):
    task_id = str(uuid.uuid4())
    thread_id = request.thread_id or task_id

    tasks_db[task_id] = {
        "task_id": task_id,
        "thread_id": thread_id,
        "status": TaskStatus.PENDING,
        "result": None,
        "approval_context": None,
        "token_usage": None,
        "error": None,
    }

    background_tasks.add_task(run_graph_task, task_id, request.query, thread_id)
    return tasks_db[task_id]


@router.get("/{task_id}", response_model=TaskResponse)
async def get_task_status(task_id: str):
    task = tasks_db.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Tarea no encontrada")
    return task


@router.post("/{task_id}/approve", response_model=TaskResponse)
async def approve_task(
    task_id: str,
    request: TaskApprovalRequest,
    background_tasks: BackgroundTasks,
):
    task = tasks_db.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Tarea no encontrada")

    if task["status"] != TaskStatus.AWAITING_APPROVAL:
        raise HTTPException(
            status_code=400,
            detail="La tarea no está esperando aprobación humana"
        )

    task["status"] = TaskStatus.RUNNING
    thread_id = task["thread_id"]
    config = {"configurable": {"thread_id": thread_id}}

    async def resume_graph():
        try:
            async for _ in graph.astream(
                Command(resume={"approved": request.approved, "feedback": request.feedback}),
                config=config,
                stream_mode="values",
            ):
                pass

            state = graph.get_state(config)
            _update_task_from_state(task, state)
        except Exception as e:
            task["status"] = TaskStatus.FAILED
            task["error"] = str(e)

    background_tasks.add_task(resume_graph)
    return task
