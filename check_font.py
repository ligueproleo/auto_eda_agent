# Arquivo: check_font.py
from pathlib import Path

FONT_DIR = Path(__file__).parent / "fonts"
FONT_PATH = FONT_DIR / "DejaVuSans.ttf"

print("--- Verificando a presença da fonte para o PDF ---")
print(f"Procurando pelo arquivo em: {FONT_PATH.resolve()}")

if FONT_PATH.exists():
    print("\n[SUCESSO] O arquivo da fonte foi encontrado com sucesso!")
    print("A geração de PDF de alta qualidade está pronta para funcionar.")
else:
    print("\n[FALHA] O arquivo da fonte NÃO foi encontrado neste local.")
    print("Por favor, garanta que você criou uma pasta 'fonts' na raiz do projeto e copiou o arquivo 'DejaVuSans.ttf' para dentro dela.")

print("--- Teste finalizado ---")