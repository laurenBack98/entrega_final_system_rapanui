import os
from dotenv import load_dotenv

load_dotenv()

from langchain_core.tools import tool
from pinecone import Pinecone
from langchain_community.embeddings import FastEmbedEmbeddings

index = None
embeddings = None


def _get_search_components():
    global index, embeddings
    if index is None or embeddings is None:
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            raise ValueError(
                "PINECONE_API_KEY no encontrada en las variables de entorno."
            )
        pinecone = Pinecone(api_key=api_key)
        index = pinecone.Index(
            os.getenv("PINECONE_INDEX_NAME", "rag-pinecone-768")
        )
        embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-base-en-v1.5")
    return index, embeddings


@tool
def search_rapanui_knowledge(query: str) -> str:
    """Consulta la base vectorial de Rapanui para obtener información de productos,
    políticas de envío, promociones o presupuestos."""
    search_index, query_embeddings = _get_search_components()
    query_vector = query_embeddings.embed_query(query)
    response = search_index.query(
        vector=query_vector,
        top_k=3,
        include_metadata=True,
    )
    matches = getattr(response, "matches", None) or []
    documents = []
    for match in matches:
        metadata = getattr(match, "metadata", None) or {}
        text = metadata.get("text")
        if text:
            documents.append(text)
    if not documents:
        return "No se encontró información relevante en el catálogo."
    return "\n\n---\n\n".join(documents)
