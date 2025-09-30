# Arquivo: src/agents/coder_agent.py

import re
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.state import AgentState

def get_llm(llm_choice: str, gemini_model: str = None, ollama_model: str = None, ollama_host: str = None, gemini_api_key: str = None):
    """Retorna a instância do modelo de linguagem escolhido, usando a chave de API."""
    if llm_choice == "gemini":
        model_name = gemini_model if gemini_model else "gemini-1.5-pro"
        # CORREÇÃO: Passa a chave de API explicitamente para o construtor
        return ChatGoogleGenerativeAI(model=model_name, temperature=0, google_api_key=gemini_api_key)
    elif llm_choice == "ollama":
        model_name = ollama_model if ollama_model else "llama3"
        return ChatOllama(model=model_name, base_url=ollama_host, temperature=0)
    else:
        raise ValueError(f"Escolha de LLM inválida: {llm_choice}")

def code_generation_agent(state: AgentState) -> AgentState:
    """Gera código Python para realizar a análise de dados."""
    print("---EXECUTANDO O AGENTE GERADOR DE CÓDIGO---")
    
    session_id = state.get("session_id", "analise")
    
    llm = get_llm(
        state['llm_choice'], 
        state.get('gemini_model'), 
        state.get('ollama_model'),
        state.get('ollama_host'),
        state.get('gemini_api_key') # CORREÇÃO: Passa a chave para a função
    )

    prompt_template = """
    Você é um cientista de dados IA sênior que escreve código Python robusto e à prova de falhas.
    Sua tarefa é escrever um código para realizar uma análise com base no plano fornecido.

    **ID da Análise Atual:** {session_id}

    **REGRAS CRÍTICAS DE CODIFICAÇÃO DEFENSIVA:**
    1.  **TRATAMENTO DE TIPOS DE DADOS:** Antes de qualquer operação matemática (média, soma, correlação, etc.) em uma coluna, **SEMPRE** garanta que a coluna seja numérica. Use `pd.to_numeric(df['coluna'], errors='coerce')` para forçar a conversão. Valores que não puderem ser convertidos se tornarão Nulos (`NaN`).
    2.  **TRATAMENTO DE VALORES NULOS:** Antes de plotar gráficos ou fazer cálculos, verifique a presença de valores nulos (`NaN`) gerados no passo anterior e trate-os apropriadamente (ex: `df.dropna()`, `df.fillna(df['coluna'].median())`).
    3.  **USE TRY-EXCEPT:** Para operações críticas, como acesso a colunas específicas, envolva o código em blocos `try-except KeyError` para imprimir uma mensagem de erro amigável em vez de quebrar o script.

    **Instruções da Tarefa:**
    - O código DEVE ser um único bloco de código Python.
    - Use APENAS as bibliotecas `pandas`, `matplotlib`, `seaborn` e `tabulate`.
    - O código DEVE ler o arquivo CSV do caminho: '{file_path}'.
    - **REGRA DE NOMENCLATURA:** Salve TODOS os gráficos gerados como arquivos .png no diretório 'outputs/', seguindo o padrão: `outputs/grafico_{session_id}_<numero_sequencial>.png`.
    - Ao final, o código DEVE imprimir um resumo em markdown com os principais insights.

    **Contexto da Análise:**
    - **Plano de Análise:** {plan}
    - **Perfil dos Dados:** {data_profile}

    **Ciclo de Correção de Erro (se aplicável):**
    - **Código Anterior que Falhou:** {previous_code}
    - **Erro Recebido:** {error_log}

    Gere um novo e completo script Python que siga TODAS as regras acima. Comece com ```python e termine com ```.
    """
    
    prompt = ChatPromptTemplate.from_template(prompt_template)
    chain = prompt | llm | StrOutputParser()
    
    response = chain.invoke({
        "file_path": state['file_path'],
        "plan": state['plan'],
        "data_profile": state['data_profile'],
        "session_id": session_id,
        "previous_code": state.get('code', 'N/A'),
        "error_log": state.get('execution_log', 'N/A')
    })
    
    code_match = re.search(r"```python\n(.*?)\n```", response, re.DOTALL)
    if code_match:
        generated_code = code_match.group(1).strip()
        print("---CÓDIGO (ROBUSTO) GERADO COM SUCESSO---")
        return {"code": generated_code, "error": None}
    else:
        print("ERRO: O LLM não retornou um bloco de código Python válido.")
        return {"error": True, "execution_log": "O LLM falhou em gerar um bloco de código Python formatado corretamente."}