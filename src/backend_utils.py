# Arquivo: src/backend_utils.py

import streamlit as st
import os
import uuid
from pathlib import Path
import ollama
import google.generativeai as genai
import requests
import httpx

def init_session_state():
    """Define todos os valores iniciais para o estado da sessão."""
    defaults = {
        "session_id": str(uuid.uuid4()), "analysis_id": str(uuid.uuid4())[:8],
        "authenticated": False, "user_email": "", "user_db": {"usuario@exemplo.com": "1234"},
        "analysis_started": False, "chat_history": [],
        "ollama_connected": False, "ollama_models": [], "ollama_error": "", "ollama_host": None,
        "gemini_api_key_valid": False, "gemini_models": [], "gemini_error": "", "gemini_api_key": None
    }
    for key, value in defaults.items():
        if key not in st.session_state: st.session_state[key] = value

def handle_login_register(email, password):
    """Lógica unificada de login e registro."""
    if email in st.session_state.user_db:
        if st.session_state.user_db[email] == password: return "login_success", "Login bem-sucedido!"
        else: return "login_fail", "Senha incorreta."
    else:
        st.session_state.user_db[email] = password
        return "register_success", "Bem-vindo! Sua conta foi criada com sucesso."

def connect_and_fetch_ollama_models():
    """Conecta e busca modelos Ollama usando 'requests' para maior robustez."""
    st.session_state.ollama_connected = False; st.session_state.ollama_error = ""
    st.session_state.ollama_models = []
    
    candidates = [os.getenv("OLLAMA_HOST"), "http://127.0.0.1:11434", "http://localhost:11434"]
    
    with st.spinner("Conectando ao Ollama..."):
        for host in filter(None, candidates):
            try:
                url = f"{host}/api/tags"
                response = requests.get(url, timeout=5)
                response.raise_for_status()
                
                data = response.json()
                models_list = [m.get('name') for m in data.get('models', []) if m.get('name')]
                
                st.session_state.ollama_host = host
                st.session_state.ollama_models = models_list
                st.session_state.ollama_connected = True
                return
            
            except (requests.exceptions.RequestException, httpx.ReadTimeout) as e:
                st.session_state.ollama_error = f"Falha na conexão com {host}. Verifique se o Ollama está em execução e não há bloqueios."
        
    if not st.session_state.ollama_connected:
        st.session_state.ollama_error = "Servidor Ollama não foi encontrado nos endereços padrão."

def verify_and_fetch_gemini_models(api_key):
    """Verifica a chave da API do Gemini e busca os modelos."""
    st.session_state.gemini_api_key_valid = False; st.session_state.gemini_error = ""
    if not api_key:
        st.session_state.gemini_error = "A chave de API não pode estar vazia."; return
    with st.spinner("Verificando a chave e buscando modelos Gemini..."):
        try:
            genai.configure(api_key=api_key)
            models = [m.name.replace("models/", "") for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
            st.session_state.gemini_models = models
            st.session_state.gemini_api_key_valid = True
            st.session_state.gemini_api_key = api_key
        except Exception as e:
            st.session_state.gemini_error = f"Falha ao validar a chave. Erro: {e}"; st.session_state.gemini_models = []

def clear_output_files(analysis_id):
    """Limpa os arquivos .png da sessão de análise especificada."""
    output_dir = Path("outputs"); output_dir.mkdir(exist_ok=True)
    for f in output_dir.glob(f"grafico_{analysis_id}_*.png"): f.unlink()