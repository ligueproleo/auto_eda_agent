# Arquivo: src/agents/executor_agent.py

import subprocess
import sys
import os
from src.state import AgentState

def execute_code_agent(state: AgentState) -> AgentState:
    """
    Agente que executa o código Python, agora com tratamento de encoding explícito.
    """
    print("---EXECUTANDO O AGENTE EXECUTOR DE CÓDIGO---")
    code = state.get('code')

    if not code:
        return {"error": True, "execution_log": "Nenhum código para executar."}

    temp_script_path = "temp_execution_script.py"

    try:
        # Garante que o diretório outputs existe
        os.makedirs("outputs", exist_ok=True)
        
        # Garante que o script é escrito em UTF-8
        with open(temp_script_path, "w", encoding="utf-8") as f:
            f.write(code)

        # CORREÇÃO DEFINITIVA: Executa o processo capturando a saída como bytes (text=False)
        # para que possamos controlar a decodificação.
        process = subprocess.run(
            [sys.executable, temp_script_path],
            capture_output=True,
            timeout=300
        )

        # Decodifica a saída (stdout e stderr) manualmente com UTF-8,
        # substituindo quaisquer caracteres problemáticos.
        stdout_str = process.stdout.decode('utf-8', errors='replace')
        stderr_str = process.stderr.decode('utf-8', errors='replace')

        if process.returncode != 0:
            error_output = stderr_str if stderr_str else stdout_str
            print(f"---ERRO NA EXECUÇÃO DO CÓDIGO---\n{error_output}")
            
            # Tratamento específico para erros de módulos ausentes
            if "ModuleNotFoundError" in error_output:
                if "sklearn" in error_output:
                    error_output = "Erro: Módulo scikit-learn não encontrado. Para análise de clusters, use métodos mais simples como análise de correlação ou agrupamento por percentis."
                elif "scipy" in error_output:
                    error_output = "Erro: Módulo scipy não encontrado. Use métodos básicos do pandas e numpy para análise."
                else:
                    error_output = f"Erro de módulo ausente: {error_output}"
            
            return {"error": True, "execution_log": error_output, "final_output": ""}
        else:
            print("---CÓDIGO EXECUTADO COM SUCESSO---")
            return {"error": False, "execution_log": stdout_str, "final_output": stdout_str}

    except Exception as e:
        print(f"---ERRO INESPERADO NO EXECUTOR---\n{e}")
        return {"error": True, "execution_log": f"Um erro inesperado ocorreu: {e}"}
    finally:
        if os.path.exists(temp_script_path):
            os.remove(temp_script_path)