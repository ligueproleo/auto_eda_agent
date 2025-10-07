# DioLeo - AutoEDA Agent 🤖

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Autor:** Leonardo Alves Pereira, MSc Eng

---

## Descrição

O **DioLeo - AutoEDA Agent** é uma aplicação web avançada para Análise Exploratória de Dados (EDA) automatizada e interativa, baseada em agentes de IA. Com uma arquitetura multi-agente orquestrada por LangGraph, permite ao usuário fazer upload de um arquivo CSV, obter uma análise exploratória completa e interagir via chat para perguntas específicas sobre os dados, tudo em uma interface Streamlit moderna.

O sistema utiliza modelos LLM locais (Ollama) ou em nuvem (Google Gemini), gera código Python seguro, executa análises, produz gráficos e permite baixar relatórios em PDF de alta qualidade.

---

## Funcionalidades Principais

- **Arquitetura Multi-Agente:** Agentes especializados para roteamento de intenção, planejamento, geração de código e execução.
- **Análise Automática Completa:** Geração de plano EDA customizado e execução automática.
- **Chat Interativo (Q&A):** Pergunte em linguagem natural sobre seus dados e obtenha respostas com gráficos.
- **Geração de Relatórios em PDF:** Baixe o histórico completo ou respostas individuais em PDF, com suporte a caracteres especiais.
- **Suporte a Múltiplos LLMs:** Use modelos Gemini (Google) ou Ollama (local).
- **Interface Profissional:** Streamlit com autenticação, upload seguro e gerenciamento de sessões.

---

## Arquitetura do Sistema

```mermaid
graph TD
    A[Usuário] --> B[app.py: Interface Streamlit]
    B --> C[src/agents/router_agent.py: Router Agent]
    C -- Intenção: full_eda --> D[Grafo EDA Completa (src/graph.py)]
    D --> E[Planner Agent]
    E --> F[Code Generation Agent]
    F --> G[Executor Agent]
    G --> H[Resultados e PDF]
    C -- Intenção: specific_qna --> I[Q&A Planner Agent]
    I --> F
```

---

## Estrutura do Projeto

```
auto-eda-agent/
│
├── app.py
├── check_font.py
├── requirements.in
├── requirements.txt
├── LICENSE
├── README.md
├── .env
├── .gitignore
├── .editorconfig
│
├── fonts/
│   └── DejaVuSans.ttf
│
├── outputs/
│   └── .gitkeep
│   └── grafico_*.png
│
├── uploads/
│   └── .gitkeep
│
└── src/
    ├── agents/
    │   ├── coder_agent.py
    │   ├── executor_agent.py
    │   ├── planner_agent.py
    │   ├── qna_planner_agent.py
    │   ├── router_agent.py
    ├── backend_utils.py
    ├── graph.py
    ├── pdf_utils.py
    ├── state.py
```

---

## Instalação e Execução

### Pré-requisitos

- Python 3.10+
- Git

### Passos

1. **Clone o repositório:**
    ```sh
    git clone <URL_DO_SEU_REPOSITORIO>
    cd auto-eda-agent
    ```

2. **Crie e ative o ambiente virtual:**
    ```sh
    python -m venv .venv
    # Windows:
    .\.venv\Scripts\activate
    # Linux/Mac:
    source .venv/bin/activate
    ```

3. **Instale as ferramentas de dependência:**
    ```sh
    pip install pip-tools
    ```

4. **Compile e instale as dependências:**
    ```sh
    pip-compile requirements.in
    pip install -r requirements.txt
    ```

5. **Configure a fonte para PDF:**
    - Baixe o arquivo `DejaVuSans.ttf` (https://dejavu-fonts.github.io/).
    - Crie a pasta `fonts/` na raiz do projeto.
    - Coloque o arquivo `DejaVuSans.ttf` dentro da pasta `fonts/`.

6. **Execute a aplicação:**
    ```sh
    streamlit run app.py
    ```

---

## Uso

1. **Acesse a interface web** (geralmente em http://localhost:8501).
2. **Faça login ou registre-se** (usuários são salvos apenas em memória).
3. **Configure o provedor LLM** (Ollama ou Gemini) na barra lateral.
4. **Faça upload do seu arquivo CSV.**
5. **Escolha entre análise automática completa ou chat interativo.**
6. **Baixe relatórios em PDF conforme desejar.**

---

## Observações Técnicas

- **Modelos Gemini:** É necessário fornecer uma chave de API válida do Google.
- **Modelos Ollama:** O servidor Ollama deve estar rodando localmente e acessível.
- **PDFs:** O arquivo de fonte `DejaVuSans.ttf` é obrigatório para PDFs com caracteres especiais.
- **Persistência:** Usuários e sessões não são persistidos entre execuções.

---

## Licença

Este projeto está licenciado sob a Licença MIT. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.

---

## Contato

Dúvidas ou sugestões? Entre em contato com o autor pelo [LinkedIn](https://www.linkedin.com/in/leonardopereiraeng/).
