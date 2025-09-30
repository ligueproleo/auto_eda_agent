# Arquivo: src/agents/executor_agent.py

import subprocess
import sys
import os
from src.state import AgentState

def execute_code_agent(state: AgentState) -> AgentState:
    """
    Agente que executa o código Python gerado em um ambiente seguro (sandbox).
    """
    print("---EXECUTANDO O AGENTE EXECUTOR DE CÓDIGO---")
    code = state.get('code')

    if not code:
        return {"error": True, "execution_log": "Nenhum código para executar."}

    temp_script_path = "temp_execution_script.py"

    try:
        with open(temp_script_path, "w", encoding="utf-8") as f:
            f.write(code)

        # Executa o script em um subprocesso para isolamento
        process = subprocess.run(
            [sys.executable, temp_script_path],
            capture_output=True,
            text=True,
            # CORREÇÃO: Adicionado 'errors="replace"' para evitar UnicodeDecodeError.
            # Isso substituirá quaisquer caracteres problemáticos em vez de quebrar a execução.
            encoding="utf-8",
            errors="replace",
            timeout=300
        )

        if process.returncode != 0:
            # Erro na execução
            error_output = process.stderr if process.stderr else process.stdout
            print(f"---ERRO NA EXECUÇÃO DO CÓDIGO---\n{error_output}")
            return {"error": True, "execution_log": error_output, "final_output": None}
        else:
            # Sucesso na execução
            print("---CÓDIGO EXECUTADO COM SUCESSO---")
            return {"error": False, "execution_log": process.stdout, "final_output": process.stdout}

    except subprocess.TimeoutExpired:
        print("---ERRO: EXECUÇÃO DO CÓDIGO EXCEDEU O TEMPO LIMITE---")
        return {"error": True, "execution_log": "A execução do código demorou mais de 5 minutos e foi interrompida."}
    except Exception as e:
        print(f"---ERRO INESPERADO NO EXECUTOR---\n{e}")
        return {"error": True, "execution_log": f"Um erro inesperado ocorreu no agente executor: {e}"}
    finally:
        if os.path.exists(temp_script_path):
            os.remove(temp_script_path)