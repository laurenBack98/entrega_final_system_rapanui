from typing import Annotated, Any, Dict, List, Literal, NotRequired
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[List[Any], add_messages]
    user_query: NotRequired[str]
    intent: NotRequired[Literal["answer", "budget"]]
    rag_context: NotRequired[str]
    budget_proposal: NotRequired[Dict[str, Any]]
    is_approved: NotRequired[bool]
    human_feedback: NotRequired[str]
    token_usage: NotRequired[Dict[str, int]]
