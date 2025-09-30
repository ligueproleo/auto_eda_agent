# Arquivo: src/agents/router_agent.py

from src.state import AgentState
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.chat_models import ChatOllama

def get_llm_for_router(state: AgentState):
    """
    Retorna um LLM para a tarefa de roteamento, usando a chave de API e o modelo já validados.
    """
    llm_choice = state['llm_choice']
    if llm_choice == "gemini":
        # CORREÇÃO DEFINITIVA: Usa o modelo selecionado pelo usuário na interface,
        # garantindo que a chave de API tem permissão para usá-lo.
        model_name = state.get("gemini_model", "gemini-1.5-pro-latest") # Fallback seguro
        return ChatGoogleGenerativeAI(
            model=model_name, 
            temperature=0,
            google_api_key=state.get("gemini_api_key")
        )
    elif llm_choice == "ollama":
        ollama_model = state.get('ollama_model', 'llama3')
        return ChatOllama(model=ollama_model, base_url=state.get('ollama_host'), temperature=0)
    else:
        raise ValueError(f"Escolha de LLM inválida: {llm_choice}")

def router_agent(state: AgentState, user_request: str) -> str:
    """
    Este agente classifica a intenção do usuário em 'full_eda' ou 'specific_qna'.
    """
    print("---EXECUTANDO O AGENTE ROTEADOR---")
    
    prompt_template = """
    Você é um agente de classificação de intenção. Sua única tarefa é analisar a solicitação do usuário e classificá-la em uma de duas categorias.

    As categorias são:
    1. `full_eda`: Use esta categoria para solicitações abertas e genéricas que pedem uma análise exploratória completa dos dados. Exemplos: "Realizar Análise Automática Completa", "gere uma nova análise exploratória completa dos dados", "analise este dataset".
    2. `specific_qna`: Use esta categoria para perguntas diretas e específicas sobre os dados. Exemplos: "qual a média de idade?", "crie um gráfico de barras das vendas por região", "existe correlação entre salário e idade?".

    Analise a solicitação do usuário abaixo e responda APENAS com o nome da categoria (`full_eda` ou `specific_qna`), e nada mais.

    Solicitação do Usuário:
    "{user_request}"
    """
    
    prompt = ChatPromptTemplate.from_template(prompt_template)
    llm = get_llm_for_router(state)
    chain = prompt | llm | StrOutputParser()

    print(f"---ROTEADOR: Classificando a solicitação: '{user_request}'...---")
    route = chain.invoke({"user_request": user_request})
    print(f"---ROTEADOR: Rota decidida: {route}---")
    
    if 'full_eda' in route.lower():
        return 'full_eda'
    else:
        return 'specific_qna'