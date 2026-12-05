import os
import unicodedata
from typing import Any, Dict, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from agents.state import AgentState
from tools.rag import search_rapanui_knowledge

APPROVAL_THRESHOLD = 10000

llm = ChatOllama(
    model=os.getenv("OLLAMA_MODEL", "qwen2.5:3b"),
    temperature=0.1,
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
)


class BudgetProposal(BaseModel):
    text: str = Field(description="Propuesta en español para el cliente")
    amount_estimate: Optional[float] = Field(
        default=None,
        ge=0,
        description="Importe respaldado por el catálogo; null si no puede calcularse",
    )


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _latest_user_query(messages: list[Any]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return str(message.content)
    return ""


def _is_budget_request(query: str) -> bool:
    normalized = _normalize(query)
    return any(
        phrase in normalized
        for phrase in ("cotiz", "presupuesto", "armame un presupuesto", "quote")
    )


def _requires_rag(query: str) -> bool:
    normalized = _normalize(query)
    return _is_budget_request(query) or any(
        term in normalized
        for term in (
            "rapanui",
            "producto",
            "chocolate",
            "catalogo",
            "precio",
            "cuanto cuesta",
            "cuanto sale",
            "envio",
            "sucursal",
            "promocion",
            "stock",
            "sabores",
        )
    )


def _search(query: str) -> str:
    return search_rapanui_knowledge.invoke(query)


def _token_usage(message: Any) -> Dict[str, int]:
    usage = getattr(message, "usage_metadata", None) or {}
    input_tokens = int(usage.get("input_tokens", 0))
    output_tokens = int(usage.get("output_tokens", 0))
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": int(usage.get("total_tokens", input_tokens + output_tokens)),
    }


def supervisor_node(state: AgentState) -> dict:
    """Conserva la consulta original y busca contexto solo para temas comerciales."""
    query = _latest_user_query(state.get("messages", []))
    intent = "budget" if _is_budget_request(query) else "answer"
    rag_context = _search(query) if _requires_rag(query) else ""
    return {
        "user_query": query,
        "intent": intent,
        "rag_context": rag_context,
    }


def route_by_intent(state: AgentState) -> str:
    return "budget" if state.get("intent") == "budget" else "answer"


def answer_node(state: AgentState) -> dict:
    query = state.get("user_query", "")
    rag_context = state.get("rag_context") or "No se consultó el catálogo."
    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    "Sos un asistente de Rapanui. Respondé en español y no inventes "
                    "datos de productos, precios o políticas."
                )
            ),
            HumanMessage(
                content=f"Contexto del catálogo:\n{rag_context}\n\nConsulta: {query}"
            ),
        ]
    )
    return {
        "messages": [AIMessage(content=str(response.content))],
        "token_usage": _token_usage(response),
    }


def budget_node(state: AgentState) -> dict:
    """Genera una propuesta estructurada con fallback para modelos locales en CPU."""
    parser = PydanticOutputParser(pydantic_object=BudgetProposal)

    prompt = PromptTemplate(
        template=(
            "Sos el agente de cotizaciones de Rapanui. Prepará la propuesta en español usando el contexto entregado.\n"
            "No inventes precios: si no hay información suficiente para calcular el importe total, devolvé amount_estimate como null y explicá qué falta en text.\n\n"
            "Contexto del catálogo:\n{rag_context}\n\n"
            "Solicitud original: {user_query}\n\n"
            "{format_instructions}\n"
        ),
        input_variables=["rag_context", "user_query"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )

    try:
        structured_llm = llm.with_structured_output(BudgetProposal, include_raw=True)
        response = structured_llm.invoke(
            [
                SystemMessage(
                    content=(
                        "Sos el agente de cotizaciones de Rapanui. Prepará la propuesta "
                        "en español usando el contexto entregado. No inventes precios: "
                        "si no hay información suficiente para calcular el importe total, "
                        "devolvé amount_estimate como null y explicá qué falta en text."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Contexto del catálogo:\n{state.get('rag_context') or 'Sin datos'}"
                        f"\n\nSolicitud original: {state.get('user_query', '')}"
                    )
                ),
            ]
        )
        proposal = response.get("parsed")
        raw_response = response.get("raw")
        tokens = (
            _token_usage(raw_response)
            if raw_response
            else {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        )

        if proposal is None:
            raise ValueError("Structured output devolvió None")

    except Exception:
        chain = prompt | llm | parser
        proposal = chain.invoke(
            {
                "rag_context": state.get("rag_context") or "Sin datos",
                "user_query": state.get("user_query", ""),
            }
        )
        tokens = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    return {
        "budget_proposal": proposal.model_dump(),
        "token_usage": tokens,
    }


def approval_node(state: AgentState) -> dict:
    """Pausa después de guardar la propuesta, evitando regenerarla al reanudar."""
    proposal = state.get("budget_proposal") or {}
    amount = proposal.get("amount_estimate")
    if amount is not None and amount < APPROVAL_THRESHOLD:
        return {"is_approved": True, "human_feedback": ""}

    if amount is None:
        message = "No se pudo calcular el importe con el catálogo; requiere revisión humana."
    else:
        formatted_threshold = f"{APPROVAL_THRESHOLD:,}".replace(",", ".")
        message = (
            f"El presupuesto es de ${formatted_threshold} o más y requiere "
            "validación humana."
        )

    human_decision = interrupt(
        {
            "action": "approve_budget",
            "details": proposal,
            "message": message,
        }
    )
    return {
        "is_approved": bool(human_decision.get("approved", False)),
        "human_feedback": human_decision.get("feedback", ""),
    }


def finalizer_node(state: AgentState) -> dict:
    if not state.get("is_approved", False):
        message = (
            f"La solicitud no fue aprobada. Motivo: "
            f"{state.get('human_feedback') or 'Sin detalles'}."
        )
    else:
        proposal = state.get("budget_proposal") or {}
        message = f"Cotización confirmada exitosamente: {proposal.get('text', '')}"
    return {"messages": [AIMessage(content=message)]}


# --- Definición y compilación del grafo ---
builder = StateGraph(AgentState)
builder.add_node("supervisor", supervisor_node)
builder.add_node("answer", answer_node)
builder.add_node("budget", budget_node)
builder.add_node("approval", approval_node)
builder.add_node("finalizer", finalizer_node)

builder.add_edge(START, "supervisor")
builder.add_conditional_edges(
    "supervisor",
    route_by_intent,
    {"budget": "budget", "answer": "answer"},
)
builder.add_edge("answer", END)
builder.add_edge("budget", "approval")
builder.add_edge("approval", "finalizer")
builder.add_edge("finalizer", END)

checkpointer = MemorySaver()
graph = builder.compile(checkpointer=checkpointer)
