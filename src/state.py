# Arquivo: src/state.py

from typing import TypedDict, Optional

class AgentState(TypedDict):
    """
    Define a estrutura do estado que é passada entre os nós do grafo.
    """
    session_id: str
    file_path: str
    llm_choice: str
    gemini_model: Optional[str]
    ollama_model: Optional[str]
    ollama_host: Optional[str]
    gemini_api_key: Optional[str]
    # 'data_profile' foi renomeado para 'data_context' para refletir o conteúdo mais rico.
    data_context: Optional[str]
    plan: Optional[str]
    code: Optional[str]
    execution_log: Optional[str]
    final_output: Optional[str]
    error: Optional[bool]
