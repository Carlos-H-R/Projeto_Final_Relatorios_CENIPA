from pathlib import Path

import easyocr
import pymupdf
import numpy as np
import torch

PASTA_PDFS = Path(r"C:\Users\Carlos Ribas\Documents\Projeto Final\extracoes\pdfs")
PASTA_CACHE_TXT = Path("./cache_txt")
PASTA_CACHE_TXT.mkdir(exist_ok=True)

LIMIAR_TEXTO_NATIVO = 80  # Mínimo de caracteres por página para dispensar OCR
DPI_OCR = 200


def main():
    pdfs = sorted(PASTA_PDFS.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"Nenhum PDF encontrado em {PASTA_PDFS.resolve()}")

    usa_gpu = torch.cuda.is_available()
    print(f"Inicializando EasyOCR (pt) | GPU CUDA ativa: {usa_gpu}")
    reader = easyocr.Reader(["pt"], gpu=usa_gpu)

    for i, pdf_path in enumerate(pdfs, 1):
        txt_saida = PASTA_CACHE_TXT / f"{pdf_path.stem}.txt"
        if txt_saida.exists() and txt_saida.stat().st_size > 200:
            print(f"[{i}/{len(pdfs)}] {pdf_path.name} | cache")
            continue

        paginas_texto = []
        n_nativas = 0
        n_ocr = 0

        try:
            with pymupdf.open(pdf_path) as doc:
                for page in doc:
                    texto = page.get_text("text").strip()
                    if len(texto) >= LIMIAR_TEXTO_NATIVO:
                        paginas_texto.append(texto)
                        n_nativas += 1
                    else:
                        pix = page.get_pixmap(dpi=DPI_OCR, colorspace=pymupdf.csRGB)
                        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                            pix.height, pix.width, 3
                        )
                        # detail=0 sem paragraph=True preserva quebras após títulos (1.1, 2. Análise)
                        linhas = reader.readtext(img, detail=0, paragraph=False)
                        paginas_texto.append("\n".join(linhas).strip())
                        n_ocr += 1

            txt_saida.write_text("\n\n".join(paginas_texto), encoding="utf-8")
            print(f"[{i}/{len(pdfs)}] {pdf_path.name} | nativas: {n_nativas} | OCR: {n_ocr} | ok")
        except Exception as e:
            print(f"[{i}/{len(pdfs)}] {pdf_path.name} | erro: {e}")


if __name__ == "__main__":
    main()