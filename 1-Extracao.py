"""Etapa 1 do pipeline: extração híbrida de texto (nativo + OCR) dos PDFs do CENIPA.

Para cada relatório em PDF encontrado em ``PASTA_PDFS``, o script tenta primeiro
extrair a camada de texto nativa via PyMuPDF. Quando uma página contém poucos
caracteres (indicando PDF escaneado ou imagem), aplica OCR em português com
EasyOCR (usando GPU CUDA se disponível) e grava o texto consolidado em cache.
"""

from pathlib import Path

import easyocr
import numpy as np
import pymupdf
import torch

# --- CONFIGURAÇÕES ---
PASTA_PDFS = Path(r"C:\Users\Carlos Ribas\Documents\Projeto Final\extracoes\pdfs")
PASTA_CACHE_TXT = Path("./cache_txt")  # Cache em disco para evitar reprocessar OCR
PASTA_CACHE_TXT.mkdir(exist_ok=True)

LIMIAR_TEXTO_NATIVO = 80  # Mínimo de caracteres por página para dispensar OCR
DPI_OCR = 200  # Resolução de rasterização das páginas enviadas ao EasyOCR


def main():
    """Percorre todos os PDFs da pasta configurada e salva o texto extraído em cache."""
    pdfs = sorted(PASTA_PDFS.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"Nenhum PDF encontrado em {PASTA_PDFS.resolve()}")

    # Inicializa o leitor EasyOCR uma única vez (reaproveitado em todos os documentos)
    usa_gpu = torch.cuda.is_available()
    print(f"Inicializando EasyOCR (pt) | GPU CUDA ativa: {usa_gpu}")
    reader = easyocr.Reader(["pt"], gpu=usa_gpu)

    for i, pdf_path in enumerate(pdfs, 1):
        txt_saida = PASTA_CACHE_TXT / f"{pdf_path.stem}.txt"

        # Pula documentos já extraídos com conteúdo mínimo válido em cache
        if txt_saida.exists() and txt_saida.stat().st_size > 200:
            print(f"[{i}/{len(pdfs)}] {pdf_path.name} | cache")
            continue

        paginas_texto = []
        n_nativas = 0  # Contador de páginas extraídas diretamente do texto do PDF
        n_ocr = 0      # Contador de páginas que exigiram reconhecimento óptico (OCR)

        try:
            with pymupdf.open(pdf_path) as doc:
                for page in doc:
                    texto = page.get_text("text").strip()
                    if len(texto) >= LIMIAR_TEXTO_NATIVO:
                        paginas_texto.append(texto)
                        n_nativas += 1
                    else:
                        # Renderiza a página como imagem RGB (array NumPy HxWx3) para o EasyOCR
                        pix = page.get_pixmap(dpi=DPI_OCR, colorspace=pymupdf.csRGB)
                        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                            pix.height, pix.width, 3
                        )
                        # detail=0 sem paragraph=True preserva quebras após títulos (1.1, 2. Análise)
                        linhas = reader.readtext(img, detail=0, paragraph=False)
                        paginas_texto.append("\n".join(linhas).strip())
                        n_ocr += 1

            # Separa páginas com linha em branco para preservar fronteiras de seção
            txt_saida.write_text("\n\n".join(paginas_texto), encoding="utf-8")
            print(f"[{i}/{len(pdfs)}] {pdf_path.name} | nativas: {n_nativas} | OCR: {n_ocr} | ok")
        except Exception as e:
            print(f"[{i}/{len(pdfs)}] {pdf_path.name} | erro: {e}")


if __name__ == "__main__":
    main()
