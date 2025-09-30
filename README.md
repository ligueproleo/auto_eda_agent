# DioLeo - o AutoEDA Agent

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Autor:** Leonardo Alves Pereira, MSc Eng

## Descrição

O **DioLeo - AutoEDA Agent** é uma aplicação web avançada que utiliza um sistema multi-agente autônomo de IA para revolucionar o processo de Análise Exploratória de Dados (EDA). Construída com Streamlit e orquestrada por LangGraph, esta ferramenta permite que usuários façam o upload de um dataset genérico em formato CSV e recebam uma análise inicial completa, gerada dinamicamente, ou engajem em um chat interativo para fazer perguntas específicas em linguagem natural sobre os dados.

Este projeto foi desenvolvido como uma tarefa para o curso de Agentes Autônomos de IA da [i2a2 (International Association of Artificial Intelligence)](https://www.i2a2.org/), demonstrando a aplicação prática de arquiteturas de agentes complexas, como o padrão Roteador (Router), para criar soluções de IA flexíveis e inteligentes. O sistema é capaz de entender a intenção do usuário, rotear a tarefa para o fluxo de agente apropriado (EDA completa ou Q&A específico), gerar e executar código Python de forma segura, e apresentar os resultados, incluindo gráficos e relatórios em PDF.

## Funcionalidades Principais

-   **Arquitetura Multi-Agente:** Utiliza agentes especializados para roteamento de intenção, planejamento de análise, geração de código e execução segura.
-   **Planejador Dinâmico:** O Agente Planejador usa uma LLM para criar um plano de EDA customizado, baseado no perfil estatístico de cada dataset.
-   **Chat Interativo (Q&A):** Após a análise inicial, o usuário pode "conversar" com seus dados, fazendo perguntas em linguagem natural.
-   **Geração de Relatórios em PDF:** Capacidade de baixar o relatório de análise completo ou respostas individuais em formato PDF de alta qualidade, com suporte a caracteres multi-idioma.
-   **Suporte a Múltiplas LLMs:** Flexibilidade para usar modelos da Google (Gemini) via API ou modelos locais através do Ollama.
-   **Interface Reativa e Profissional:** Construída com Streamlit para uma experiência de usuário limpa e intuitiva.

## Arquitetura do Sistema

O sistema opera com base em um Agente Roteador que direciona as solicitações do usuário para o fluxo de trabalho correto:

```mermaid
graph TD
    A[Usuário] --> B{app.py: Interface Streamlit};
    B -- Solicitação de Análise --> C[src.agents.router_agent];
    C -- Classifica a Intenção --> D{Decisão};
    D -- Intenção: 'full_eda' --> E[Grafo de Análise EDA Completa];
    E --> F[1. Agente Planejador];
    F --> G[2. Agente Gerador de Código];
    G --> H[3. Agente Executor];
    H --> I[Resultados no Chat];
    D -- Intenção: 'specific_qna' --> J[Fluxo de Q&A Específico];
    J --> G;

## Stack Tecnológico

Frontend: Streamlit

Orquestração de Agentes: LangChain & LangGraph

LLM Providers: Google Gemini, Ollama

Análise de Dados: Pandas, Matplotlib, Seaborn, Tabulate

Geração de PDF: FPDF2

Gerenciamento de Dependências: pip-tools

Configuração e Execução

Rodando Localmente
Pré-requisitos:

Python 3.10+
Git

Passos:

1. Clone o repositório:
git clone <URL_DO_SEU_REPOSITORIO>
cd auto-eda-agent

2. Crie e Ative o Ambiente Virtual
# No Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\activate

3. Instale as ferramentas de dependência:
pip install pip-tools

4. Compile e instale as dependências:

# Compila o requirements.txt a partir do .in
python -m piptools compile requirements.in
# Instala as versões exatas
pip install -r requirements.txt

5. Configure a Fonte para os PDFs:
    - Baixe as fontes DejaVu: DejaVu Fonts Download (ZIP).
    - Crie uma pasta fonts na raiz do projeto.
    - Extraia o .zip e copie o arquivo DejaVuSans.ttf para dentro da pasta fonts.

6. Execute a aplicação:
    - streamlit run app.py

Implantação no Streamlit Community Cloud
 - Faça o fork/upload deste projeto para um repositório público no seu GitHub.

 - Garanta que o arquivo fonts/DejaVuSans.ttf esteja no repositório.

 - Crie uma conta no Streamlit Community Cloud.

 - Crie um novo app e aponte para o seu repositório do GitHub.

 - Configure os Segredos (Secrets): No menu avançado de configurações do seu app no Streamlit Cloud, adicione sua chave de API do Google no seguinte formato:
    Ini, TOML
    # .streamlit/secrets.toml
    GOOGLE_API_KEY = "SUA_CHAVE_DE_API_AQUI"
 - Clique em "Deploy!". O Streamlit Cloud irá instalar as dependências do requirements.txt automaticamente.

Estrutura do Projeto

/auto-eda-agent/
|-- fonts/
|   |-- DejaVuSans.ttf
|-- src/
|   |-- agents/
|   |   |-- __init__.py
|   |   |-- coder_agent.py
|   |   |-- executor_agent.py
|   |   |-- planner_agent.py
|   |   |-- router_agent.py
|   |-- __init__.py
|   |-- backend_utils.py
|   |-- graph.py
|   |-- pdf_utils.py
|   |-- state.py
|-- uploads/
|-- outputs/
|-- .gitignore
|-- app.py
|-- LICENSE
|-- requirements.in
|-- requirements.txt

Licença
Este projeto está licenciado sob a Licença MIT. Veja o arquivo LICENSE para mais detalhes.
