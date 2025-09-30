# Arquivo: src/graph.py

from langgraph.graph import StateGraph, END
# As importações são absolutas, a partir da raiz do pacote 'src'
from src.state import AgentState
from src.agents.planner_agent import planner_agent
from src.agents.coder_agent import code_generation_agent
from src.agents.executor_agent import execute_code_agent

def should_continue(state: AgentState) -> str:
    """
    Função de decisão para a aresta condicional.
    """
    if state.get("error"):
        return "retry_coding"
    else:
        return "end"

def get_graph():
    """
    Cria e retorna o grafo de agentes compilado.
    """
    workflow = StateGraph(AgentState)

    # Adiciona os nós (agentes) ao grafo
    workflow.add_node("planner", planner_agent)
    workflow.add_node("coder", code_generation_agent)
    workflow.add_node("executor", execute_code_agent)

    # Define as arestas (fluxo de trabalho)
    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "coder")
    workflow.add_edge("coder", "executor")

    # Adiciona a aresta condicional
    workflow.add_conditional_edges(
        "executor",
        should_continue,
        {
            "retry_coding": "coder",
            "end": END
        }
    )
    
    app = workflow.compile()
    return app