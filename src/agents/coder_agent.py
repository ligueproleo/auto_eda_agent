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
        return ChatGoogleGenerativeAI(model=model_name, temperature=0, google_api_key=gemini_api_key)
    elif llm_choice == "ollama":
        model_name = ollama_model if ollama_model else "llama3"
        return ChatOllama(model=model_name, base_url=ollama_host, temperature=0)
    else:
        raise ValueError(f"Escolha de LLM inválida: {llm_choice}")

def code_generation_agent(state: AgentState) -> AgentState:
    """Gera código Python para realizar a análise de dados, agora com Chain of Thought."""
    print("---EXECUTANDO O AGENTE GERADOR DE CÓDIGO---")

    session_id = state.get("session_id", "analise")

    # ### ALTERAÇÃO 1: Garantir que o file_path seja uma string e tratar barras invertidas no Windows ###
    # Isso evita problemas com caminhos de arquivo em diferentes sistemas operacionais.
    file_path_str = str(state['file_path']).replace('\\', '/')

    llm = get_llm(
        state['llm_choice'],
        state.get('gemini_model'),
        state.get('ollama_model'),
        state.get('ollama_host'),
        state.get('gemini_api_key')
    )

    prompt_template = """
    Você é um cientista de dados IA sênior que escreve código Python robusto e à prova de falhas.
    Sua tarefa é traduzir um plano de análise em um script Python executável.

    ### ALTERAÇÃO 2: Adicionada uma seção explícita para o caminho do arquivo ###
    **Caminho do Arquivo de Dados:**
    O arquivo CSV a ser analisado está localizado no seguinte caminho absoluto:
    `{file_path}`

    **Instrução Crítica:** Você DEVE usar este caminho completo ao carregar os dados. Exemplo: `df = pd.read_csv('{file_path}')`.

    **Processo de Raciocínio Obrigatório (Chain of Thought):**
    1.  **Objetivo:** Releia o 'Plano de Análise' para entender a tarefa específica.
    2.  **Dados:** Use o `Caminho do Arquivo de Dados` para carregar o CSV em um dataframe pandas. Em seguida, consulte o 'Contexto de Dados Enriquecido' para confirmar nomes de colunas e tipos de dados.
    3.  **Funções:** Determine as principais funções do Pandas/Matplotlib/Seaborn a serem usadas.
    4.  **Saída:** Planeje como formatar a saída final usando `print()` para texto/tabelas e `plt.savefig()` para gráficos.

    **REGRAS CRÍTICAS DE CODIFICAÇÃO DEFENSIVA:**
    - Antes de qualquer operação matemática, SEMPRE garanta que a coluna seja numérica usando `pd.to_numeric(df['coluna'], errors='coerce')`.
    - Sempre trate valores Nulos (`NaN`) antes de plotar ou calcular.
    - Use blocos `try-except` para capturar erros (como `FileNotFoundError` ou `KeyError`) e imprimir mensagens amigáveis.
    - **REGRA DE NOMENCLATURA:** Salve TODOS os gráficos no diretório 'outputs/' com o padrão: `outputs/grafico_{session_id}_<numero>.png`.

    **Contexto de Dados Enriquecido:**
    {data_context}

    **Plano de Análise:**
    {plan}

    **Ciclo de Correção (se aplicável):**
    - Erro Recebido: {error_log}

    Agora, seguindo seu Processo de Raciocínio e as Regras Críticas, gere o script Python completo.
    Comece com ```python e termine com ```.
    """

    prompt = ChatPromptTemplate.from_template(prompt_template)
    chain = prompt | llm | StrOutputParser()

    response = chain.invoke({
        "file_path": file_path_str, # ### ALTERAÇÃO 3: Passar a string do caminho tratada ###
        "plan": state['plan'],
        "data_context": state['data_context'],
        "session_id": session_id,
        "error_log": state.get('execution_log', 'N/A')
    })

    code_match = re.search(r"```python\n(.*?)\n```", response, re.DOTALL)
    if code_match:
        generated_code = code_match.group(1).strip()
        print("---CÓDIGO (INTELIGENTE) GERADO COM SUCESSO---")
        return {"code": generated_code, "error": None}
    else:
        print("ERRO: O LLM não retornou um bloco de código Python válido.")
        return {"error": True, "execution_log": "O LLM falhou em gerar um bloco de código Python formatado corretamente."}
