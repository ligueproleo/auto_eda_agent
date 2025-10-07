# Arquivo: src/agents/planner_agent.py - Versão com Correção de Seleção de Modelo

import pandas as pd
from io import StringIO
import os
import numpy as np
from src.state import AgentState
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.chat_models import ChatOllama

def get_llm_for_planner(state: AgentState):
    """
    Retorna uma instância de LLM para a tarefa de planejamento, usando o modelo
    selecionado pelo usuário para garantir compatibilidade.
    """
    llm_choice = state['llm_choice']
    if llm_choice == "gemini":
        # CORREÇÃO: Usa o modelo que o usuário selecionou na interface, com um fallback seguro.
        model_name = state.get("gemini_model", "gemini-1.5-pro-latest")
        return ChatGoogleGenerativeAI(model=model_name, temperature=0, google_api_key=state.get("gemini_api_key"))
    elif llm_choice == "ollama":
        return ChatOllama(model=state.get('ollama_model', 'llama3'), base_url=state.get('ollama_host'), temperature=0)
    else:
        raise ValueError(f"Escolha de LLM inválida no estado: {llm_choice}")

def planner_agent(state: AgentState) -> AgentState:
    """
    Agente dinâmico que pré-calcula estatísticas (enriquecimento de contexto) e
    usa uma LLM para criar um plano de EDA customizado e inteligente.
    """
    print("---EXECUTANDO O AGENTE PLANEJADOR (COM ENRIQUECIMENTO DE CONTEXTO)---")
    file_path = state['file_path']
    data_context = ""

    try:
        # Verifica se o arquivo existe antes de tentar carregá-lo
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"O arquivo '{file_path}' não foi encontrado. Certifique-se de que está no diretório correto.")
        
        df = pd.read_csv(file_path)

        buffer = StringIO()
        df.info(buf=buffer)
        info_str = buffer.getvalue()

        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

        # Análise de correlação
        correlation_matrix_str = "Nenhuma ou apenas uma coluna numérica para correlação."
        if len(numeric_cols) > 1:
            correlation_matrix_str = df[numeric_cols].corr().to_string()

        # Análise de dados ausentes
        missing_data_str = "Nenhum dado ausente encontrado."
        if df.isnull().sum().sum() > 0:
            missing_data_str = f"Total de valores ausentes: {df.isnull().sum().sum()}\n"
            missing_cols = df.isnull().sum()[df.isnull().sum() > 0]
            for col, count in missing_cols.items():
                missing_data_str += f"- {col}: {count} valores ausentes ({count/len(df)*100:.2f}%)\n"

        # Detecção de outliers usando IQR
        outliers_str = "Nenhum outlier detectado."
        if len(numeric_cols) > 0:
            outliers_str = "Análise de Outliers (método IQR):\n"
            for col in numeric_cols[:5]:  # Limita a 5 colunas para não sobrecarregar
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
                outliers_str += f"- {col}: {len(outliers)} outliers ({len(outliers)/len(df)*100:.2f}%)\n"

        # Identificação de colunas temporais
        temporal_cols = []
        for col in df.columns:
            if any(keyword in col.lower() for keyword in ['time', 'date', 'timestamp', 'hora', 'data', 'ano', 'mes', 'dia']):
                temporal_cols.append(col)
        
        temporal_analysis_str = "Nenhuma coluna temporal identificada."
        if temporal_cols:
            temporal_analysis_str = f"Colunas temporais identificadas: {temporal_cols}\n"
            for col in temporal_cols:
                if col in df.columns:
                    temporal_analysis_str += f"- {col}: tipo {df[col].dtype}, valores únicos: {df[col].nunique()}\n"

        # Análise de variáveis categóricas
        value_counts_str = "Nenhuma coluna categórica de baixa cardinalidade encontrada."
        top_cats = [col for col in categorical_cols if df[col].nunique() < 20][:3]
        if top_cats:
            value_counts_str = ""
            for col in top_cats:
                value_counts_str += f"\n- Contagem de valores para a coluna '{col}':\n{df[col].value_counts().head(5).to_string()}\n"

        data_context = f"""
        **Perfil Detalhado e Fatos Pré-calculados do Dataset:**
        - Nome do Arquivo: {os.path.basename(file_path)}
        - Formato (Linhas, Colunas): {df.shape}
        - Colunas Numéricas Identificadas: {numeric_cols}
        - Colunas Categóricas Identificadas: {categorical_cols}
        - Amostra dos Dados (Primeiras 5 Linhas):\n{df.head().to_string()}
        - Informações das Colunas (Tipos, Nulos):\n{info_str}
        - Estatísticas Descritivas (Colunas Numéricas):\n{df.describe().to_string()}
        - Análise de Dados Ausentes:\n{missing_data_str}
        - Detecção de Outliers:\n{outliers_str}
        - Análise Temporal:\n{temporal_analysis_str}
        - Matriz de Correlação (FATO PRÉ-CALCULADO):\n{correlation_matrix_str}
        - Contagem de Valores (FATO PRÉ-CALCULADO):\n{value_counts_str}
        """

        planner_prompt_template = """
        Você é um cientista de dados sênior. Crie um plano de EDA completo seguindo EXATAMENTE esta estrutura em formato de comentários Python:

        # 1. Carregar e inspecionar o arquivo
        # 2. Verificar tipos de dados e converter se necessário
        # 3. Gerar estatísticas descritivas e explorar dados ausentes
        # 4. Analisar variáveis categóricas e suas distribuições
        # 5. Calcular e visualizar correlações entre variáveis
        # 6. Detectar outliers
        # 7. Criar gráficos de visualização para as distribuições e relações
        # 8. Realizar análise de tendências temporais (se aplicável)

        **Perfil Detalhado e Fatos Pré-calculados do Dataset:**
        {data_context}

        **INSTRUÇÕES CRÍTICAS:**
        - Siga EXATAMENTE os 8 passos acima
        - Para cada passo, gere comentários específicos sobre o que fazer
        - Use as informações pré-calculadas para complementar a análise
        - Se houver colunas temporais identificadas, inclua análise temporal no passo 8
        - Se houver outliers detectados, foque na análise de outliers no passo 6
        - Seja específico sobre quais gráficos criar e quais análises realizar

        Gere um plano detalhado seguindo exatamente os 8 passos em formato de comentários Python.
        """

        prompt = ChatPromptTemplate.from_template(planner_prompt_template)
        llm = get_llm_for_planner(state)
        chain = prompt | llm | StrOutputParser()

        print("---PLANEJADOR: Solicitando plano de análise customizado à LLM...---")
        dynamic_plan = chain.invoke({"data_context": data_context})

        print("---PLANO DINÂMICO GERADO COM SUCESSO---")

        return {"data_context": data_context, "plan": dynamic_plan, "error": None}

    except Exception as e:
        print(f"ERRO NO AGENTE PLANEJADOR: {e}")
        error_message = f"Erro ao executar o agente planejador: {e}"
        return {"error": True, "execution_log": error_message, "plan": "", "data_context": data_context}
