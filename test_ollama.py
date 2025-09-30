# Arquivo: test_ollama.py
# Este script realiza um teste de conexão direto com o servidor Ollama
# para diagnosticar problemas de comunicação no ambiente Python.

import requests
import json

# O endereço que sabemos que funciona com o curl
url = "http://localhost:11434/api/tags"
print(f"--- INICIANDO TESTE DE CONEXÃO DIRETA COM O OLLAMA ---")
print(f"Alvo: {url}\n")

try:
    # Faz a requisição com um timeout de 10 segundos
    response = requests.get(url, timeout=10)
    
    # Imprime os resultados detalhados
    print(f"Status Code: {response.status_code}")
    print("\n--- Cabeçalhos da Resposta (Headers) ---")
    for key, value in response.headers.items():
        print(f"{key}: {value}")
    
    print("\n--- Texto da Resposta (Raw) ---")
    print(response.text)
    
    print("\n--- Tentativa de Análise JSON ---")
    try:
        parsed_json = response.json()
        print("JSON Válido! Conteúdo:")
        print(json.dumps(parsed_json, indent=2))
        
        models = parsed_json.get("models", [])
        if models:
            print(f"\n[SUCESSO] {len(models)} modelo(s) encontrado(s) na resposta JSON.")
        else:
            print("\n[AVISO] A conexão foi bem-sucedida, mas a lista de modelos na resposta JSON está vazia.")

    except json.JSONDecodeError:
        print("\n[ERRO] A resposta não é um JSON válido.")

except requests.exceptions.Timeout:
    print("\n[FALHA] A requisição excedeu o tempo limite (timeout). O servidor está lento ou sobrecarregado.")
except requests.exceptions.ConnectionError:
    print("\n[FALHA] Erro de conexão. O servidor não está acessível neste endereço a partir do Python. Verifique Firewall, CORS ou se o endereço está correto.")
except Exception as e:
    print(f"\n[FALHA] Ocorreu um erro inesperado: {e}")

print("\n--- TESTE FINALIZADO ---")
