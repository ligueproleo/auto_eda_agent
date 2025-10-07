# Arquivo: src/agents/qna_planner_agent.py

import pandas as pd
from io import StringIO
import os
import numpy as np
from src.state import AgentState
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.chat_models import ChatOllama

def get_llm_for_qna_planner(state: AgentState):
    """
    Retorna uma instância de LLM para a tarefa de planejamento de Q&A.
    """
    llm_choice = state['llm_choice']
    if llm_choice == "gemini":
        model_name = state.get("gemini_model", "gemini-1.5-pro-latest")
        return ChatGoogleGenerativeAI(model=model_name, temperature=0, google_api_key=state.get("gemini_api_key"))
    elif llm_choice == "ollama":
        return ChatOllama(model=state.get('ollama_model', 'llama3'), base_url=state.get('ollama_host'), temperature=0)
    else:
        raise ValueError(f"Escolha de LLM inválida no estado: {llm_choice}")

def qna_planner_agent(state: AgentState) -> AgentState:
    """
    Agente que gera um plano específico e contextualizado para perguntas do usuário.
    """
    print("---EXECUTANDO O AGENTE PLANEJADOR DE Q&A---")
    file_path = state['file_path']
    user_question = state.get('user_question', '')
    
    try:
        # Carrega os dados para entender o contexto
        df = pd.read_csv(file_path)
        
        # Gera informações básicas do dataset
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Cria um contexto resumido para o planejamento
        dataset_summary = f"""
        **Resumo do Dataset:**
        - Arquivo: {os.path.basename(file_path)}
        - Dimensões: {df.shape[0]} linhas, {df.shape[1]} colunas
        - Colunas Numéricas: {numeric_cols[:10]}  # Limitado a 10 para não sobrecarregar
        - Colunas Categóricas: {categorical_cols[:10]}  # Limitado a 10 para não sobrecarregar
        - Amostra: {df.head(2).to_string()}
        """
        
        # Prompt específico para gerar planos contextualizados
        planner_prompt_template = """
        Você é um especialista em análise de dados. Sua tarefa é criar um plano de análise ULTRA-ESPECÍFICO e DIRETO para responder EXATAMENTE à pergunta do usuário.

        **REGRAS CRÍTICAS:**
        1. Analise a pergunta e identifique EXATAMENTE o que está sendo solicitado
        2. Crie um plano que responda APENAS à pergunta específica - NADA MAIS
        3. Seja ULTRA-CONCISO - evite análises extras ou desnecessárias
        4. Foque em gerar código que responda DIRETAMENTE à pergunta
        5. NÃO gere análises gerais ou relatórios completos

        **Pergunta do Usuário:**
        {user_question}

        **Contexto do Dataset:**
        {dataset_summary}

        **Exemplos de Planos ULTRA-FOCADOS:**
        - "Quais são os tipos de dados?": "# Analisar e listar os tipos de dados de cada coluna"
        - "Qual a distribuição da variável Amount?": "# Criar histograma da variável Amount"
        - "Existem padrões temporais?": "# Analisar padrões temporais na variável Time"
        - "Quais os valores mais frequentes?": "# Calcular e mostrar os valores mais frequentes de cada coluna"
        - "Existem clusters nos dados?": "# Analisar agrupamentos usando correlação e percentis (sem sklearn)"

        **IMPORTANTE:** Se a pergunta for sobre padrões/tendências, foque APENAS nisso. Se for sobre valores frequentes, foque APENAS nisso. Se for sobre clusters, foque APENAS nisso.

        Gere um plano de análise em formato de comentários Python que seja ULTRA-ESPECÍFICO para a pergunta do usuário.
        O plano deve ser conciso e focado APENAS no que foi perguntado - NADA MAIS.
        """
        
        prompt = ChatPromptTemplate.from_template(planner_prompt_template)
        llm = get_llm_for_qna_planner(state)
        chain = prompt | llm | StrOutputParser()
        
        print(f"---PLANEJADOR Q&A: Gerando plano específico para: '{user_question}'...---")
        
        # Tratamento especial para perguntas sobre padrões e tendências
        if any(keyword in user_question.lower() for keyword in ['padrões', 'tendências', 'temporal', 'frequentes', 'clusters', 'agrupamentos']):
            specific_plan = f"""
# Análise específica para: {user_question}
# 1. Analisar padrões temporais na variável Time (se existir)
# 2. Identificar valores mais frequentes e menos frequentes
# 3. Analisar agrupamentos usando correlação e percentis (sem sklearn)
# 4. Apresentar resultados de forma clara e objetiva
"""
        else:
            specific_plan = chain.invoke({
                "user_question": user_question,
                "dataset_summary": dataset_summary
            })
        
        print("---PLANO ESPECÍFICO GERADO COM SUCESSO---")
        
        return {
            "plan": specific_plan,
            "error": None
        }
        
    except Exception as e:
        print(f"ERRO NO AGENTE PLANEJADOR Q&A: {e}")
        error_message = f"Erro ao gerar plano específico: {e}"
        return {
            "error": True, 
            "execution_log": error_message, 
            "plan": f"# Plano de análise para: {user_question}\n# Erro ao gerar plano específico"
        }
