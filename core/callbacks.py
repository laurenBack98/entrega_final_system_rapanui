from typing import Any, Dict, List
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult


class TokenTrackerCallbackHandler(BaseCallbackHandler):
    """Callback para monitorear y registrar el consumo de tokens por ejecución."""

    def __init__(self):
        super().__init__()
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.total_tokens: int = 0

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        """Captura los metadatos de uso reportados por Ollama / LangChain."""
        for generations in response.generations:
            for generation in generations:
                # Intenta extraer metadatos de uso si el modelo los publica
                info = getattr(generation, "generation_info", {}) or {}
                usage = info.get("usage_metadata") or info.get("token_usage", {})
                
                if usage:
                    self.input_tokens += usage.get("input_tokens", usage.get("prompt_tokens", 0))
                    self.output_tokens += usage.get("output_tokens", usage.get("completion_tokens", 0))
                    self.total_tokens += usage.get("total_tokens", 0)

    def get_summary(self) -> Dict[str, int]:
        """Devuelve el acumulado de tokens de la sesión."""
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens or (self.input_tokens + self.output_tokens)
        }

    def reset(self) -> None:
        """Reinicia los contadores."""
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0
