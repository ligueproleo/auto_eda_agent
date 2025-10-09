# Arquivo: app.py (NA PASTA RAIZ) - Versão Corrigida

import streamlit as st
import os
import uuid
from pathlib import Path
from dotenv import load_dotenv
import time
import httpx
import requests

# Importações dos módulos do projeto
from src.graph import get_graph
from src.pdf_utils import create_pdf_report
from src.agents.router_agent import router_agent
from src.agents.coder_agent import code_generation_agent
from src.agents.executor_agent import execute_code_agent
from src.agents.qna_planner_agent import qna_planner_agent
from src.backend_utils import (
    init_session_state, handle_login_register,
    connect_and_fetch_ollama_models, verify_and_fetch_gemini_models,
    clear_output_files
)

def clean_invalid_images_from_history():
    """Remove referências a imagens inexistentes do histórico do chat."""
    for message in st.session_state.chat_history:
        if message.get("role") == "assistant" and message.get("images"):
            valid_images = [img for img in message["images"] if os.path.exists(img)]
            message["images"] = valid_images

# --- Configuração Inicial ---
st.set_page_config(page_title="DioLeo - AutoEDA Agent 🤖", layout="wide")
load_dotenv()

if "chat_history" in st.session_state:
    clean_invalid_images_from_history()

# =================================================================================================
# --- LÓGICA DE EXECUÇÃO DOS AGENTES (Controladores de Fluxo) ---
# =================================================================================================

def handle_full_eda(status_container):
    """Dispara o grafo para uma análise EDA completa com tratamento de erro gracioso."""
    provider = st.session_state.llm_provider
    with status_container:
        try:
            # Prepara o caminho do arquivo
            uploads_dir = Path("uploads"); uploads_dir.mkdir(exist_ok=True)
            file_path = uploads_dir / st.session_state.uploaded_file.name
            with open(file_path, "wb") as f: f.write(st.session_state.uploaded_file.getbuffer())

            # --- CORREÇÃO 1: Converter para caminho absoluto e verificar ---
            absolute_file_path = str(file_path.resolve())
            if not os.path.exists(absolute_file_path):
                raise FileNotFoundError(f"Erro ao salvar o arquivo. O caminho '{absolute_file_path}' não foi encontrado após o upload.")

            clear_output_files(st.session_state.analysis_id)
            graph = get_graph()
            config = {"configurable": {"thread_id": st.session_state.session_id}}

            initial_state = {
                "session_id": st.session_state.analysis_id,
                "file_path": absolute_file_path, # <-- ALTERAÇÃO: Usar sempre o caminho absoluto
                "llm_choice": provider.lower(),
                "gemini_model": st.session_state.get("gemini_model_selected"),
                "ollama_model": st.session_state.get("ollama_model_selected"),
                "ollama_host": st.session_state.get("ollama_host"),
                "gemini_api_key": st.session_state.get("gemini_api_key")
            }

            final_results = None
            for event in graph.stream(initial_state, config=config):
                node_name = list(event.keys())[0]
                status_container.write(f"Agente **{node_name.replace('_', ' ').title()}** está trabalhando...")
                final_results = list(event.values())[0]

            if final_results and not final_results.get("error"):
                st.session_state.analysis_started = True
                summary = final_results.get("final_output", "")
                image_paths = sorted([str(p) for p in Path("outputs").glob(f"grafico_{st.session_state.analysis_id}_*.png") if p.exists()])
                st.session_state.chat_history.append({"role": "assistant", "text": summary, "images": image_paths, "code": final_results.get("code"), "log": final_results.get("execution_log")})
                status_container.update(label="Análise Automática Concluída!", state="complete")
            else:
                error_log = final_results.get('execution_log', 'Erro desconhecido.')
                st.session_state.chat_history.append({"role": "assistant", "text": f"Ocorreu um erro:\n```\n{error_log}\n```", "images": [], "code": final_results.get("code"), "log": error_log})
                status_container.update(label="Erro na Análise!", state="error")
        except Exception as e:
            st.exception(e)
            status_container.update(label="Erro Crítico!", state="error", expanded=True)
    time.sleep(1); st.rerun()

def handle_qna(question):
    """Lida com uma pergunta específica do usuário (Q&A) com tratamento de erro gracioso."""
    with st.chat_message("assistant"):
        with st.spinner("O agente está pensando..."):
            try:
                # --- CORREÇÃO 2: Converter para caminho absoluto e verificar ---
                file_path = Path("uploads") / st.session_state.uploaded_file.name
                absolute_file_path = str(file_path.resolve())
                if not os.path.exists(absolute_file_path):
                    raise FileNotFoundError(f"O arquivo de dados '{absolute_file_path}' não foi encontrado. Por favor, faça o upload novamente.")

                # Gera o data_context para perguntas específicas
                try:
                    import pandas as pd
                    from io import StringIO
                    import numpy as np

                    df = pd.read_csv(absolute_file_path) # <-- ALTERAÇÃO: Usa o caminho absoluto para ler o CSV
                    buffer = StringIO()
                    df.info(buf=buffer)
                    info_str = buffer.getvalue()

                    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
                    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

                    data_context = f"""
                    **Perfil Detalhado do Dataset:**
                    - Nome do Arquivo: {os.path.basename(absolute_file_path)}
                    - Formato (Linhas, Colunas): {df.shape}
                    - Colunas Numéricas: {numeric_cols}
                    - Colunas Categóricas: {categorical_cols}
                    - Amostra dos Dados (Primeiras 3 Linhas):\n{df.head(3).to_string()}
                    - Informações das Colunas:\n{info_str}
                    """
                except Exception as e:
                    data_context = f"Erro ao carregar dados do arquivo: {e}"

                # --- CORREÇÃO 3: Usar caminho absoluto consistentemente ---

                # Primeiro, gera um plano específico para a pergunta
                qna_planner_state = {
                    "session_id": st.session_state.analysis_id,
                    "file_path": absolute_file_path, # <-- ALTERAÇÃO
                    "user_question": question,
                    "llm_choice": st.session_state.llm_provider.lower(),
                    "gemini_model": st.session_state.get("gemini_model_selected"),
                    "ollama_model": st.session_state.get("ollama_model_selected"),
                    "ollama_host": st.session_state.get("ollama_host"),
                    "gemini_api_key": st.session_state.get("gemini_api_key")
                }

                planner_result = qna_planner_agent(qna_planner_state)

                if planner_result.get("error"):
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "text": f"Erro ao gerar plano específico: {planner_result.get('execution_log', 'Erro desconhecido')}",
                        "images": []
                    })
                    return

                # Agora usa o plano específico para gerar o código
                qna_state = {
                    "session_id": st.session_state.analysis_id,
                    "file_path": absolute_file_path, # <-- ALTERAÇÃO
                    "plan": planner_result.get("plan", ""),
                    "data_context": data_context,
                    "llm_choice": st.session_state.llm_provider.lower(),
                    "gemini_model": st.session_state.get("gemini_model_selected"),
                    "ollama_model": st.session_state.get("ollama_model_selected"),
                    "ollama_host": st.session_state.get("ollama_host"),
                    "gemini_api_key": st.session_state.get("gemini_api_key")
                }

                code_state = code_generation_agent(qna_state)
                if not code_state.get("error"):
                    result_state = execute_code_agent(code_state)
                    summary = result_state.get("final_output", "Nenhuma saída de texto foi gerada pelo código.")
                    new_images = sorted([str(p) for p in Path("outputs").glob(f"grafico_{st.session_state.analysis_id}_*.png") if p.exists()])
                    existing_images = {img for msg in st.session_state.chat_history if msg['role'] == 'assistant' for img in msg.get('images', [])}
                    final_new_images = [img for img in new_images if img not in existing_images]
                    st.session_state.chat_history.append({
                        "role": "assistant", "text": summary, "images": final_new_images,
                        "code": None,
                        "log": result_state.get("execution_log")
                    })
                else:
                    st.session_state.chat_history.append({"role": "assistant", "text": "Desculpe, não consegui gerar o código para sua pergunta.", "images": [], "code": None, "log": code_state.get("execution_log")})
            except Exception as e:
                error_message = f"Ocorreu um erro inesperado:\n\n**Tipo:** `{type(e).__name__}`\n\n**Detalhes:**\n```\n{e}\n```"
                st.session_state.chat_history.append({"role": "assistant", "text": error_message, "images": []})
    st.rerun()

# --- Chamada de Inicialização ---
init_session_state()

# =================================================================================================
# --- INTERFACE GRÁFICA (UI) ---
# (Nenhuma alteração necessária na UI, o código abaixo permanece o mesmo)
# =================================================================================================

with st.sidebar:
    # Trecho novo e corrigido
with st.sidebar:
    # --- NOVO BLOCO PARA EXIBIR LOGOS ---
    # Define os caminhos para os logos dentro da pasta 'static'
    logo_app_path = "static/logo_app.png"
    logo_empresa_path = "static/logo_empresa.png"

    # Cria duas colunas para posicionar os logos lado a lado
    col1, col2 = st.columns(2)

    # Exibe o logo da aplicação na primeira coluna, se o arquivo existir
    if os.path.exists(logo_app_path):
        col1.image(logo_app_path, use_column_width=True)

    # Exibe o logo da empresa na segunda coluna, se o arquivo existir
    if os.path.exists(logo_empresa_path):
        col2.image(logo_empresa_path, use_column_width=True)

    # Adiciona uma linha divisória para organização
    st.markdown("---")

    st.title("DioLeo - AutoEDA Agent")
    # ... o resto do seu código da sidebar continua aqui
    #
    # ... (código da barra lateral sem alterações) ...
    #if os.path.exists("logo.png"): st.image("logo.png", width=100)
    #st.title("DioLeo - AutoEDA Agent")

    if st.session_state.authenticated:
        st.success(f"Logado como:\n**{st.session_state.user_email}**")
        if st.button("Sair"):
            user_db = st.session_state.user_db
            st.session_state.clear()
            st.session_state.user_db = user_db
            init_session_state()
            st.rerun()

        st.markdown("---")
        st.header("1. Configurar LLM")
        llm_provider = st.radio("Provedor:", ("Ollama", "Gemini"), key="llm_provider")

        if llm_provider == "Ollama":
            if st.button("Conectar e Listar Modelos Ollama"):
                connect_and_fetch_ollama_models()
            if st.session_state.ollama_error: st.error(st.session_state.ollama_error)
            if st.session_state.ollama_connected:
                st.success("Conectado ao Ollama!")
                if st.session_state.ollama_models:
                    st.selectbox("Modelo Ollama:", st.session_state.ollama_models, key="ollama_model_selected")
                else:
                    st.warning("Conectado, mas nenhum modelo foi encontrado.")

        elif llm_provider == "Gemini":
            api_key = st.text_input("Sua Google API Key:", type="password", key="google_api_key_input")
            if st.button("Verificar Chave e Listar Modelos"):
                verify_and_fetch_gemini_models(api_key)
            if st.session_state.gemini_error: st.error(st.session_state.gemini_error)
            if st.session_state.gemini_api_key_valid:
                st.success("Chave de API do Gemini validada!")
                if st.session_state.gemini_models:
                    st.selectbox("Modelo Gemini:", st.session_state.gemini_models, key="gemini_model_selected")
                else:
                    st.warning("Nenhum modelo compatível encontrado.")

        st.markdown("---")
        st.header("2. Fazer Upload")
        uploaded_file = st.file_uploader("Selecione um arquivo .CSV", type=["csv"], key="uploaded_file")

    else: # Se não estiver autenticado
        st.header("Acesso / Registro")
        with st.form("login_form"):
            email = st.text_input("Email"); password = st.text_input("Senha", type="password")
            submitted = st.form_submit_button("Entrar ou Registrar")
            if submitted:
                status, message = handle_login_register(email, password)
                if status in ["login_success", "register_success"]:
                    st.session_state.authenticated = True; st.session_state.user_email = email; st.success(message); time.sleep(1); st.rerun()
                else: st.error(message)

# --- PAINEL PRINCIPAL ---
if not st.session_state.authenticated:
    st.header("Bem-vindo!"); st.info("Faça seu login para começar.")
else:
    st.title("Painel de Análise Interativa")

    if 'uploaded_file' in st.session_state and st.session_state.uploaded_file:
        if st.session_state.analysis_started and st.session_state.chat_history and st.session_state.chat_history[-1]["role"] == "user":
            last_request = st.session_state.chat_history[-1]["content"]
            base_state = { "llm_choice": st.session_state.llm_provider.lower(), "gemini_model": st.session_state.get("gemini_model_selected"),
                           "ollama_model": st.session_state.get("ollama_model_selected"), "ollama_host": st.session_state.get("ollama_host"),
                           "gemini_api_key": st.session_state.get("gemini_api_key") }

            route = router_agent(base_state, last_request)
            if route == 'full_eda':
                handle_full_eda(st.status("Iniciando análise automática...", expanded=True))
            else: # specific_qna
                handle_qna(last_request)

        elif not st.session_state.analysis_started:
            st.success(f"Arquivo **{st.session_state.uploaded_file.name}** carregado."); st.markdown("---")
            st.subheader("Como você gostaria de começar?")
            col1, col2 = st.columns(2)
            if col1.button("🔍 Realizar Análise Automática Completa", type="primary", use_container_width=True):
                st.session_state.chat_history.append({"role": "user", "content": "Realizar Análise Automática Completa"})
                st.session_state.analysis_started = True; st.rerun()
            if col2.button("💬 Iniciar Chat e Fazer Perguntas", use_container_width=True):
                st.session_state.analysis_started = True; st.rerun()

        else: # Modo de chat já iniciado
            if st.button("🔄 Gerar (ou Refazer) Análise Automática Completa", use_container_width=True):
                st.session_state.chat_history.append({"role": "user", "content": "Por favor, gere uma nova análise exploratória completa dos dados."})
                st.rerun()

            if st.session_state.chat_history:
                st.markdown("---")
                pdf_buffer_full = create_pdf_report(st.session_state.chat_history)
                st.download_button(label="📥 Baixar Histórico Completo em PDF", data=pdf_buffer_full,
                    file_name=f"relatorio_completo_{st.session_state.analysis_id}.pdf", mime="application/pdf", key="full_report_download")

            for i, message in enumerate(st.session_state.chat_history):
                with st.chat_message(message["role"]):
                    if message["role"] == "user":
                        st.markdown(message.get("content", ""))
                    elif message["role"] == "assistant":
                        st.markdown(message.get("text", "*Nenhuma saída de texto gerada.*"));
                        for img_path in message.get("images", []):
                            if os.path.exists(img_path):
                                st.image(img_path)
                            else:
                                st.warning(f"Imagem não encontrada: {os.path.basename(img_path)}")

                        code = message.get("code"); log = message.get("log")
                        if code or log:
                            with st.expander("Ver Detalhes Técnicos (Código e Log)"):
                                if code: st.code(code, language="python")
                                if log: st.text(log)

                        pdf_buffer_part = create_pdf_report([message])
                        st.download_button(label="Baixar esta análise 📜", data=pdf_buffer_part,
                            file_name=f"analise_{st.session_state.analysis_id}_{i}.pdf", mime="application/pdf", key=f"part_download_{i}")

            if prompt := st.chat_input("Faça uma pergunta sobre seus dados..."):
                st.session_state.chat_history.append({"role": "user", "content": prompt}); st.rerun()
    else:
        st.info("Aguardando o upload do seu arquivo .CSV na barra lateral.")
