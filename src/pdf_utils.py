# Arquivo: src/pdf_utils.py - Versão Final à Prova de Falhas

from fpdf import FPDF
from datetime import datetime
from pathlib import Path

# Usa um caminho absoluto para a pasta de fontes, eliminando erros de caminho relativo.
FONT_DIR = Path(__file__).parent.parent / "fonts"
FONT_PATH_REGULAR = FONT_DIR / "DejaVuSans.ttf"

class PDFReport(FPDF):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.font_path_exists = FONT_PATH_REGULAR.exists()
        self.font_family = 'Arial' # Padrão seguro
        
        if self.font_path_exists:
            # Envolve o registro da fonte em um try-except para nunca quebrar.
            # Se add_font falhar, o fallback para Arial é garantido.
            try:
                self.add_font('DejaVu', '', FONT_PATH_REGULAR, uni=True)
                self.add_font('DejaVu', 'B', FONT_PATH_REGULAR, uni=True)
                self.add_font('DejaVu', 'I', FONT_PATH_REGULAR, uni=True)
                self.font_family = 'DejaVu'
            except Exception as e:
                print(f"AVISO: Falha ao registrar a fonte DejaVu, usando Arial como fallback. Erro: {e}")
        
    def set_safe_font(self, style='', size=11):
        """Define a fonte de forma segura, usando Arial como fallback."""
        self.set_font(self.font_family, style, size)

    def write_safe_text(self, text, is_multi=False):
        """Escreve texto, aplicando encoding de fallback se a fonte for Arial."""
        safe_text = str(text or '')
        if self.font_family == 'Arial':
            safe_text = safe_text.encode('latin-1', 'replace').decode('latin-1')
        
        if is_multi:
            self.multi_cell(0, 5, safe_text)
        else:
            self.cell(0, 10, safe_text) # Removido ln=1 e align='L' para mais controle

    def header(self):
        self.set_safe_font(style='B', size=12)
        self.cell(0, 10, 'Relatório de Análise de Dados com Agente de IA', 0, 1, 'C')
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_safe_font(style='I', size=8)
        self.cell(0, 10, f'Página {self.page_no()}', 0, 0, 'C')

    def add_title(self, title):
        self.set_safe_font(style='B', size=16)
        self.write_safe_text(title)
        self.ln(5)

    def add_section_title(self, title):
        self.set_safe_font(style='B', size=12)
        self.cell(0, 10, title, "B", 1, 'L')
        self.ln(2)
        
    def add_body_text(self, text):
        self.set_safe_font(size=11)
        self.write_safe_text(text, is_multi=True)
        self.ln()

    def add_image_from_path(self, image_path, width=170):
        if not Path(image_path).exists():
            self.set_text_color(255, 0, 0)
            self.add_body_text(f"[Erro: Imagem não encontrada em '{image_path}']")
            self.set_text_color(0, 0, 0)
            return
        try:
            self.image(image_path, w=width)
            self.ln(5)
        except Exception as e:
            self.set_text_color(255, 0, 0)
            self.add_body_text(f"[Erro ao adicionar imagem: {e}]")
            self.set_text_color(0, 0, 0)

def create_pdf_report(chat_history):
    """Gera um relatório em PDF a partir de um histórico de chat estruturado."""
    pdf = PDFReport()
    pdf.add_page()
    
    # Se a fonte não foi encontrada, a primeira página terá um aviso explícito.
    if not pdf.font_path_exists:
        pdf.set_font('Arial', 'B', 12)
        pdf.set_text_color(255, 0, 0)
        pdf.multi_cell(0, 10, f"AVISO CRÍTICO: Arquivo da fonte de alta qualidade ('DejaVuSans.ttf') não foi encontrado na pasta 'fonts'. O PDF foi renderizado com fontes padrão e PODE apresentar problemas de caracteres.")
        pdf.set_text_color(0, 0, 0)
        pdf.ln(10)

    pdf.add_title(f"Relatório Gerado em: {datetime.now().strftime('%d/%m/%Y %H:%M')}")

    for message in chat_history:
        role = message.get("role")
        if role == "user":
            pdf.add_section_title("Sua Pergunta:")
            pdf.add_body_text(message.get("content", ""))
        elif role == "assistant":
            pdf.add_section_title("Análise do Agente:")
            pdf.add_body_text(message.get("text", ""))
            for img_path in message.get("images", []):
                pdf.add_image_from_path(img_path)

    return bytes(pdf.output())