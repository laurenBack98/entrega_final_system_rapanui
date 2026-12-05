import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command
from pydantic import ValidationError

from agents import graph as graph_module
from tools import rag as rag_module


class GraphBehaviorTests(unittest.TestCase):
    def test_budget_proposal_rejects_negative_amounts(self):
        with self.assertRaises(ValidationError):
            graph_module.BudgetProposal(text="Importe inválido", amount_estimate=-1)

    def test_supervisor_preserves_latest_user_query_and_skips_unneeded_rag(self):
        messages = [
            HumanMessage(content="¿Cuál es el horario de atención?"),
            AIMessage(content="Respuesta anterior"),
            HumanMessage(content="Hola"),
        ]
        with patch.object(graph_module, "_search") as search:
            result = graph_module.supervisor_node({"messages": messages})

        self.assertEqual(result["user_query"], "Hola")
        self.assertEqual(result["rag_context"], "")
        self.assertEqual(result["intent"], "answer")
        search.assert_not_called()

    def test_general_question_uses_answer_path_without_catalog_lookup(self):
        async def run_graph():
            response = AIMessage(
                content="¡Hola! ¿En qué puedo ayudarte?",
                usage_metadata={
                    "input_tokens": 4,
                    "output_tokens": 8,
                    "total_tokens": 12,
                },
            )
            model = Mock()
            model.invoke.return_value = response
            config = {"configurable": {"thread_id": str(uuid4())}}

            with (
                patch.object(graph_module, "llm", model),
                patch.object(graph_module, "_search") as search,
            ):
                async for _ in graph_module.graph.astream(
                    {"messages": [HumanMessage(content="Hola")]},
                    config=config,
                    stream_mode="values",
                ):
                    pass
                state = graph_module.graph.get_state(config)

            self.assertFalse(state.next)
            self.assertEqual(
                state.values["messages"][-1].content,
                "¡Hola! ¿En qué puedo ayudarte?",
            )
            self.assertEqual(state.values["token_usage"]["total_tokens"], 12)
            search.assert_not_called()

        asyncio.run(run_graph())

    def test_supervisor_uses_rag_for_product_questions(self):
        with patch.object(
            graph_module,
            "_search",
            return_value="Chocolate amargo",
        ) as search:
            result = graph_module.supervisor_node(
                {"messages": [HumanMessage(content="¿Qué chocolates tienen?")]}
            )

        self.assertEqual(result["rag_context"], "Chocolate amargo")
        search.assert_called_once_with("¿Qué chocolates tienen?")

    def test_quote_is_generated_once_and_approval_resumes_saved_proposal(self):
        async def run_graph():
            proposal = graph_module.BudgetProposal(
                text="Propuesta de prueba", amount_estimate=15000
            )
            raw_response = AIMessage(
                content="",
                usage_metadata={
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 15,
                },
            )
            structured_model = Mock()
            structured_model.invoke.return_value = {
                "parsed": proposal,
                "raw": raw_response,
            }
            model = Mock()
            model.with_structured_output.return_value = structured_model
            config = {"configurable": {"thread_id": str(uuid4())}}

            with (
                patch.object(graph_module, "llm", model),
                patch.object(
                    graph_module,
                    "_search",
                    return_value="Precio de catálogo: $15.000",
                ) as search,
            ):
                async for _ in graph_module.graph.astream(
                    {"messages": [HumanMessage(content="Cotizame una caja") ]},
                    config=config,
                    stream_mode="values",
                ):
                    pass

                waiting_state = graph_module.graph.get_state(config)
                self.assertEqual(waiting_state.next, ("approval",))
                self.assertEqual(
                    waiting_state.values["budget_proposal"]["amount_estimate"],
                    15000,
                )

                async for _ in graph_module.graph.astream(
                    Command(resume={"approved": True, "feedback": ""}),
                    config=config,
                    stream_mode="values",
                ):
                    pass

                completed_state = graph_module.graph.get_state(config)

            self.assertFalse(completed_state.next)
            self.assertEqual(
                completed_state.values["messages"][-1].content,
                "Cotización confirmada exitosamente: Propuesta de prueba",
            )
            self.assertEqual(
                completed_state.values["token_usage"]["total_tokens"], 15
            )
            structured_model.invoke.assert_called_once()
            search.assert_called_once_with("Cotizame una caja")

        asyncio.run(run_graph())


class RagBehaviorTests(unittest.TestCase):
    def test_search_reads_matches_from_pinecone_response_object(self):
        index = Mock()
        index.query.return_value = SimpleNamespace(
            matches=[
                SimpleNamespace(metadata={"text": "Chocolate amargo"}),
                SimpleNamespace(metadata={"text": "Chocolate blanco"}),
            ]
        )
        embeddings = Mock()
        embeddings.embed_query.return_value = [0.1, 0.2]

        with patch.object(
            rag_module,
            "_get_search_components",
            return_value=(index, embeddings),
        ):
            result = rag_module.search_rapanui_knowledge.invoke(
                {"query": "chocolate"}
            )

        self.assertEqual(
            result,
            "Chocolate amargo\n\n---\n\nChocolate blanco",
        )
        index.query.assert_called_once_with(
            vector=[0.1, 0.2],
            top_k=3,
            include_metadata=True,
        )


if __name__ == "__main__":
    unittest.main()
