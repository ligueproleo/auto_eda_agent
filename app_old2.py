# Arquivo: app.py (NA PASTA RAIZ) - Versão com correção de bug do chat

import streamlit as st
import os
import uuid
from pathlib import Path
from dotenv import load_dotenv
import ollama
import google.generativeai as genai
import time
import httpx
import requests

# Importações dos módulos do projeto
from src.graph import get_graph
from src.state import AgentState
from src.pdf_utils import create_pdf_report
from src.agents.coder_agent import code_generation_agent
from src.agents.executor_agent import execute_code_agent

# --- Configuração Inicial ---
st.set_page_config(page_title="AutoEDA Agent 🤖", layout="wide")
load_dotenv()

# =================================================================================================
# --- LÓGICA DE BACKEND E FUNÇÕES AUXILIARES ---
# =================================================================================================

def init_session_state():
    """Define todos os valores iniciais para o estado da sessão."""
    defaults = {
        "session_id": str(uuid.uuid4()), "analysis_id": str(uuid.uuid4())[:8],
        "authenticated": False, "user_email": "", "user_db": {"usuario@exemplo.com": "1234"},
        "analysis_complete": False, "chat_history": [],
        "ollama_connected": False, "ollama_models": [], "ollama_error": "", "ollama_host": None,
        "gemini_api_key_valid": False, "gemini_models": [], "gemini_error": ""
    }
    for key, value in defaults.items():
        if key not in st.session_state: st.session_state[key] = value

def handle_login_register(email, password):
    if email in st.session_state.user_db:
        if st.session_state.user_db[email] == password: return "login_success", "Login bem-sucedido!"
        else: return "login_fail", "Senha incorreta."
    else:
        st.session_state.user_db[email] = password
        return "register_success", "Bem-vindo! Sua conta foi criada com sucesso."

def connect_and_fetch_ollama_models():
    st.session_state.ollama_connected = False; st.session_state.ollama_error = ""
    st.session_state.ollama_models = []
    candidates = [os.getenv("OLLAMA_HOST"), "http://127.0.0.1:11434", "http://localhost:11434"]
    with st.spinner("Conectando ao Ollama..."):
        for host in filter(None, candidates):
            try:
                url = f"{host}/api/tags"; response = requests.get(url, timeout=5)
                response.raise_for_status()
                data = response.json()
                models_list = [m.get('name') for m in data.get('models', []) if m.get('name')]
                st.session_state.ollama_host = host; st.session_state.ollama_models = models_list
                st.session_state.ollama_connected = True
                return
            except (requests.exceptions.RequestException, httpx.ReadTimeout):
                st.session_state.ollama_error = f"Falha na conexão com {host}."
    if not st.session_state.ollama_connected:
        st.session_state.ollama_error = "Servidor Ollama não foi encontrado."

def verify_and_fetch_gemini_models(api_key):
    st.session_state.gemini_api_key_valid = False; st.session_state.gemini_error = ""
    if not api_key:
        st.session_state.gemini_error = "A chave de API não pode estar vazia."; return
    with st.spinner("Verificando a chave e buscando modelos Gemini..."):
        try:
            genai.configure(api_key=api_key)
            models = [m.name.replace("models/", "") for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
            st.session_state.gemini_models = models
            st.session_state.gemini_api_key_valid = True
        except Exception as e:
            st.session_state.gemini_error = f"Falha ao validar a chave. Erro: {e}"; st.session_state.gemini_models = []

def clear_output_files(analysis_id):
    """Limpa os arquivos .png da sessão de análise especificada."""
    output_dir = Path("outputs")
    if not output_dir.exists(): return
    for f in output_dir.glob(f"grafico_{analysis_id}_*.png"): f.unlink()

# --- Chamada de Inicialização ---
init_session_state()

# =================================================================================================
# --- INTERFACE GRÁFICA (UI) ---
# =================================================================================================

with st.sidebar:
    if os.path.exists("logo.png"): st.image("logo.png", width=100)
    st.title("AutoEDA Agent")

    if st.session_state.authenticated:
        st.success(f"Logado como:\n**{st.session_state.user_email}**")
        if st.button("Sair"):
            init_session_state(); st.session_state.authenticated = False; st.rerun()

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
                    st.warning("Conectado, mas nenhum modelo foi encontrado. Use `ollama pull <modelo>`.")
        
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
    st.header("Bem-vindo ao Agente de Análise Exploratória de Dados!"); st.info("Faça seu login ou crie uma conta na barra lateral para começar.")
else:
    st.title("Painel de Análise Interativa")
    
    if not st.session_state.analysis_complete:
        if st.session_state.uploaded_file:
            st.success(f"Arquivo **{st.session_state.uploaded_file.name}** carregado.")
            if st.button("🚀 Iniciar Análise Exploratória Inicial", type="primary", use_container_width=True):
                provider = st.session_state.llm_provider
                model_selected = (provider == "Ollama" and st.session_state.get("ollama_model_selected")) or \
                                 (provider == "Gemini" and st.session_state.get("gemini_model_selected"))
                if not model_selected:
                    st.error("Configuração de LLM incompleta. Conecte e selecione um modelo na barra lateral.")
                else:
                    uploads_dir = Path("uploads"); uploads_dir.mkdir(exist_ok=True)
                    file_path = uploads_dir / st.session_state.uploaded_file.name
                    with open(file_path, "wb") as f: f.write(st.session_state.uploaded_file.getbuffer())
                    initial_state = {
                        "session_id": st.session_state.analysis_id,
                        "file_path": str(file_path), "llm_choice": provider.lower(),
                        "gemini_model": st.session_state.get("gemini_model_selected"),
                        "ollama_model": st.session_state.get("ollama_model_selected"),
                        "ollama_host": st.session_state.ollama_host,
                    }
                    with st.status("Análise inicial em progresso...", expanded=True) as status:
                        try:
                            clear_output_files(st.session_state.analysis_id)
                            graph = get_graph()
                            config = {"configurable": {"thread_id": st.session_state.session_id}}
                            final_results = None
                            for event in graph.stream(initial_state, config=config):
                                node_name = list(event.keys())[0]
                                status.write(f"Agente **{node_name.replace('_', ' ').title()}** está trabalhando...")
                                final_results = list(event.values())[0]
                            if final_results:
                                st.session_state.analysis_complete = True
                                summary = final_results.get("final_output", "")
                                image_paths = sorted([str(p) for p in Path("outputs").glob(f"grafico_{st.session_state.analysis_id}_*.png")])
                                st.session_state.chat_history.append({"role": "assistant", "text": summary, "images": image_paths})
                                status.update(label="Análise Concluída!", state="complete"); time.sleep(1); st.rerun()
                        except Exception as e:
                            status.update(label="Erro na Análise!", state="error", expanded=True); st.exception(e)
        else:
            st.info("Aguardando o upload do seu arquivo .CSV na barra lateral.")
    else: # Análise completa, modo de chat
        if st.session_state.chat_history:
            pdf_buffer = create_pdf_report(st.session_state.chat_history)
            st.download_button(
                label="📥 Baixar Relatório em PDF",
                data=pdf_buffer,
                file_name=f"relatorio_{st.session_state.analysis_id}.pdf",
                mime="application/pdf"
            )
        for i, message in enumerate(st.session_state.chat_history):
            with st.chat_message(message["role"]):
                if message["role"] == "user":
                    st.markdown(message.get("content", ""))
                elif message["role"] == "assistant":
                    st.markdown(message.get("text", ""))
                    for img_path in message.get("images", []):
                        st.image(img_path)
                    pdf_buffer_part = create_pdf_report([message])
                    st.download_button(
                        label="Baixar esta análise 📜", data=pdf_buffer_part,
                        file_name=f"analise_{st.session_state.analysis_id}_{i}.pdf",
                        mime="application/pdf", key=f"part_download_{i}"
                    )

        if prompt := st.chat_input("Faça uma pergunta sobre seus dados..."):
            st.session_state.chat_history.append({"role": "user", "content": prompt}); st.rerun()

    if st.session_state.analysis_complete and st.session_state.chat_history and st.session_state.chat_history[-1]["role"] == "user":
        last_question = st.session_state.chat_history[-1]["content"]
        with st.chat_message("assistant"):
            with st.spinner("O agente está pensando..."):
                qna_state = {
                    "session_id": st.session_state.analysis_id,
                    "file_path": str(Path("uploads") / st.session_state.uploaded_file.name),
                    "plan": f"O usuário fez a pergunta: '{last_question}'. Gere um código Python para responder.",
                    "data_profile": "O perfil inicial já foi analisado. Foque na pergunta.",
                    "llm_choice": st.session_state.llm_provider.lower(),
                    "gemini_model": st.session_state.get("gemini_model_selected"),
                    "ollama_model": st.session_state.get("ollama_model_selected"),
                    "ollama_host": st.session_state.ollama_host,
                }
                # CORREÇÃO CRÍTICA: A linha abaixo, que apagava os gráficos antigos, foi removida.
                # clear_output_files(st.session_state.analysis_id)
                
                code_state = code_generation_agent(qna_state)
                if not code_state.get("error"):
                    result_state = execute_code_agent(code_state)
                    summary = result_state.get("final_output", "Não foi possível gerar uma resposta.")
                    new_images = sorted([str(p) for p in Path("outputs").glob(f"grafico_{st.session_state.analysis_id}_*.png")])
                    st.session_state.chat_history.append({"role": "assistant", "text": summary, "images": new_images})
                else:
                    st.session_state.chat_history.append({"role": "assistant", "text": "Desculpe, não consegui gerar o código para sua pergunta.", "images": []})
        st.rerun()