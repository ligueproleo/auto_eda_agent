# Arquivo: src/agents/planner_agent.py - Versão com Correção de Tratamento de Erro e Seleção de Modelo

import pandas as pd
from io import StringIO
import os
from src.state import AgentState

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.chat_models import ChatOllama

def get_llm_for_planner(state: AgentState):
    """
    Retorna uma instância de LLM para a tarefa de planejamento.
    CORREÇÃO: Agora usa o modelo selecionado pelo usuário para garantir compatibilidade.
    """
    llm_choice = state['llm_choice']
    if llm_choice == "gemini":
        # Usa o mesmo modelo que o usuário selecionou na interface.
        model_name = state.get('gemini_model', 'gemini-1.5-pro-latest')
        return ChatGoogleGenerativeAI(model=model_name, temperature=0)
    elif llm_choice == "ollama":
        return ChatOllama(
            model=state.get('ollama_model', 'llama3'),
            base_url=state.get('ollama_host'),
            temperature=0
        )
    else:
        raise ValueError(f"Escolha de LLM inválida no estado: {llm_choice}")

def planner_agent(state: AgentState) -> AgentState:
    """
    Agente dinâmico que usa uma LLM para criar um plano de EDA customizado.
    """
    print("---EXECUTANDO O AGENTE PLANEJADOR (DINÂMICO)---")
    file_path = state['file_path']
    data_profile = "" # Inicializa a variável para garantir que ela exista no скоуп

    try:
        df = pd.read_csv(file_path)
        
        buffer = StringIO()
        df.info(buf=buffer)
        info_str = buffer.getvalue()

        data_profile = f"""
        Perfil Detalhado do Dataset:
        - Nome do Arquivo: {os.path.basename(file_path)}
        - Número de Linhas: {len(df)}
        - Número de Colunas: {len(df.columns)}
        - Primeiras 5 Linhas:\n{df.head().to_string()}
        - Informações das Colunas (Tipos de Dados, Contagem de Nulos):\n{info_str}
        - Estatísticas Descritivas (para colunas numéricas):\n{df.describe().to_string()}
        - Contagem de Valores Únicos por Coluna (Cardinalidade):\n{df.nunique().to_string()}
        """

        planner_prompt_template = """
        Você é um cientista de dados sênior especialista em Análise Exploratória de Dados (EDA).
        Sua tarefa é criar um plano de análise conciso, rápido e relevante, baseado no perfil de dados de um arquivo CSV.
        O plano deve ser uma sequência de passos lógicos em formato de comentários Python.

        **Instruções para o Plano:**
        1. Analise o "Perfil Detalhado do Dataset" fornecido abaixo.
        2. Identifique as 3 a 5 colunas mais importantes ou promissoras para análise.
        3. Crie um plano passo a passo focado em gerar os insights mais valiosos de forma eficiente, incluindo:
            - Verificação inicial da qualidade dos dados.
            - Análise univariada para as colunas mais importantes.
            - Análise bivariada para as relações mais promissoras.
            - Uma instrução final para gerar um resumo conclusivo em markdown.
        4. Seja sintético. O objetivo é relevância e velocidade.

        **Perfil Detalhado do Dataset:**
        {data_profile}

        Agora, gere apenas o plano de análise em formato de comentários Python.
        """
        
        prompt = ChatPromptTemplate.from_template(planner_prompt_template)
        llm = get_llm_for_planner(state)
        chain = prompt | llm | StrOutputParser()

        print("---PLANEJADOR: Solicitando plano de análise customizado à LLM...---")
        dynamic_plan = chain.invoke({"data_profile": data_profile})
        
        print("---PLANO DINÂMICO GERADO COM SUCESSO---")
        print(dynamic_plan)

        return {"data_profile": data_profile, "plan": dynamic_plan, "error": None}

    except Exception as e:
        print(f"ERRO NO AGENTE PLANEJADOR: {e}")
        error_message = f"Erro ao executar o agente planejador: {e}"
        # CORREÇÃO: Garante que TODAS as chaves esperadas sejam retornadas em caso de erro,
        # para evitar o KeyError no próximo agente.
        return {"error": True, "execution_log": error_message, "plan": "", "data_profile": data_profile}