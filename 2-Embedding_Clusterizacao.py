"""Etapa 2 do pipeline (Estágio 1): recorte narrativo, embeddings BERTimbau e clusterização.

Lê os textos em cache gerados por ``1-Extracao.py``, extrai as seções
"1.1. Histórico do voo" e "2. Análise", gera embeddings densos por documento
com o modelo BERTimbau (usando janelas deslizantes + mean pooling) e agrupa os
relatórios via K-Means com seleção de K pelo Silhouette Score (cosseno).
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize
from transformers import AutoModel, AutoTokenizer

# --- CONFIGURAÇÕES ---
PASTA_CACHE_TXT = Path("./cache_txt")  # Entrada gerada por 1-Extracao.py
MODELO_BERT = "neuralmind/bert-base-portuguese-cased"  # BERTimbau (português)
CHUNK_SIZE = 400   # Tokens úteis por janela (abaixo do limite de 512 do BERT)
OVERLAP = 50       # Sobreposição entre janelas consecutivas para manter contexto
K_ESCOLHIDO = None  # Defina um inteiro (ex: 5) ou deixe None para escolher pelo melhor Silhouette
SEED = 42          # Semente fixa para reprodutibilidade do K-Means

# Lista enxuta de stopwords em português usada apenas na extração de termos TF-IDF dos clusters
STOPWORDS_PT = [
    "a", "à", "ao", "aos", "as", "às", "com", "como", "da", "das", "de", "do",
    "dos", "e", "em", "entre", "era", "foi", "foram", "há", "isso", "mais",
    "mas", "na", "nas", "no", "nos", "não", "o", "os", "ou", "para", "pela",
    "pelas", "pelo", "pelos", "por", "qual", "quando", "que", "se", "sem",
    "ser", "seu", "seus", "sua", "suas", "são", "também", "ter", "tinha",
    "um", "uma", "uns", "umas", "durante", "após", "antes", "sobre", "até",
    "ainda", "assim", "bem", "cada", "caso", "dia", "dois", "duas", "ele",
    "ela", "eles", "elas", "então", "essa", "esse", "esta", "este", "estava",
    "fato", "forma", "havia", "meio", "mesmo", "muito", "nem", "outra",
    "outro", "parte", "pois", "ponto", "possui", "pode", "poderia", "qualquer",
    "relacao", "relação", "sendo", "sido", "somente", "tanto", "tempo",
    "toda", "todo", "todos", "vez", "aeronave", "voo", "piloto", "relatorio",
    "relatório", "cenipa", "fl", "figura", "acidente", "ocorrência", "ocorrencia",
]

# --- EXPRESSÕES REGULARES PARA RECORTE DAS SEÇÕES NARRATIVAS ---
# Captura "1.1. Histórico do voo" até a próxima subseção (1.2..1.9 em relatórios completos)
# ou diretamente até "2. ANÁLISE" (em Relatórios Finais Simplificados).
REGEX_HISTORICO = re.compile(
    r"(?im)^\s*1[.,]1[.,]?\s*hist[oó]rico\s+do\s+voo[.,]?[ \t]*\r?\n(.*?)"
    r"(?=^\s*(?:1[.,][2-9]\b|2[.,]?\s*(?:an[aá]lise|\S+\s*\(\s*coment[aá]rios\s*/\s*pesquisas\s*\))))",
    re.DOTALL,
)

# Captura "2. ANÁLISE" (incluindo "(Comentários / Pesquisas)" e pequenas falhas de OCR)
# até o início da seção "3. CONCLUSÕES".
REGEX_ANALISE = re.compile(
    r"(?im)^\s*2[.,]?\s*(?:an[aá]lise[.,]?(?:\s*\(\s*coment[aá]rios\s*/\s*pesquisas\s*\))?"
    r"|\S+\s*\(\s*coment[aá]rios\s*/\s*pesquisas\s*\))[ \t]*\r?\n(.*?)"
    r"(?=^\s*3[.,]?\s*conclus[aãõoó])",
    re.DOTALL,
)


def limpar_texto_conservador(texto: str) -> str:
    """Remove cabeçalhos repetitivos e quebras espúrias preservando siglas e acentos."""
    # Remove linhas típicas de cabeçalho de página do CENIPA (ex: "A-018/CENIPA/2016") e numeração ("12 de 34")
    texto = re.sub(r"(?im)^\s*C?[AIG]-\d{1,4}/CENIPA/\d{4}\b.*$", "", texto)
    texto = re.sub(r"(?m)^\s*\d+(\s+de\s+\d+)?[ \t./]*$", "", texto)
    # Junta palavras quebradas por hífen no fim da linha
    texto = re.sub(r"-\s*\n\s*", "", texto)
    # Converte quebras de linha simples dentro de parágrafos em espaços
    texto = re.sub(r"(?<!\n)\n(?!\n)", " ", texto)
    texto = re.sub(r"[ \t]+", " ", texto)
    texto = re.sub(r"\n{2,}", "\n", texto)
    return texto.strip()


def _extrair_melhor_secao(padrao: re.Pattern, texto_bruto: str) -> str:
    """Seleciona a maior ocorrência da seção para ignorar entradas curtas do Sumário."""
    ocorrencias = [m.group(1) for m in padrao.finditer(texto_bruto)]
    if not ocorrencias:
        return ""
    return limpar_texto_conservador(max(ocorrencias, key=len))


def extrair_narrativa_txt(txt_path: Path) -> dict:
    """Lê um relatório em texto e retorna o Histórico, a Análise e o texto combinado."""
    texto_bruto = txt_path.read_text(encoding="utf-8", errors="ignore")

    hist = _extrair_melhor_secao(REGEX_HISTORICO, texto_bruto)
    analise = _extrair_melhor_secao(REGEX_ANALISE, texto_bruto)
    texto_final = f"{hist}\n{analise}".strip()

    return {
        "arquivo": f"{txt_path.stem}.pdf",  # Mantém o nome do PDF original como identificador
        "historico": hist,
        "analise": analise,
        "texto_combinado": texto_final,
        "chars": len(texto_final),
    }


def gerar_embedding_documento(
    texto: str, tokenizer, model, device: str, chunk_size: int = 400, overlap: int = 50
) -> np.ndarray:
    """Segmenta em janelas deslizantes e aplica mean pooling nos embeddings do BERTimbau.

    Como relatórios do CENIPA ultrapassam o limite de 512 tokens do BERT, o documento
    é dividido em janelas sobrepostas; cada janela gera um vetor médio dos tokens e
    o vetor final do documento é a média de todas as janelas.
    """
    token_ids = tokenizer.encode(texto, add_special_tokens=False)
    if not token_ids:
        return np.zeros(model.config.hidden_size, dtype=np.float32)

    # Cria janelas deslizantes de tamanho `chunk_size` avançando de `step` em `step`
    step = chunk_size - overlap
    chunks = [
        token_ids[i : i + chunk_size]
        for i in range(0, len(token_ids), step)
    ]

    vetores_chunks = []
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id

    with torch.no_grad():
        for chunk in chunks:
            # Adiciona tokens especiais [CLS] e [SEP] exigidos pela arquitetura BERT
            ids = torch.tensor([[cls_id] + chunk + [sep_id]], device=device)
            mask = torch.ones_like(ids, device=device)
            outputs = model(input_ids=ids, attention_mask=mask)
            # Mean pooling sobre todos os tokens do chunk
            emb = outputs.last_hidden_state.mean(dim=1).squeeze(0).cpu().numpy()
            vetores_chunks.append(emb)

    return np.mean(vetores_chunks, axis=0)


def main():
    """Executa o Estágio 1: extração de seções, vetorização BERTimbau, K-Means e TF-IDF."""
    # 1. Extração do Corpus (a partir do cache gerado por 1-Extracao.py)
    txts = sorted(PASTA_CACHE_TXT.glob("*.txt"))
    if not txts:
        raise FileNotFoundError(
            f"Nenhum arquivo .txt encontrado em {PASTA_CACHE_TXT.resolve()}. "
            "Execute 1-Extracao.py primeiro."
        )

    registros = [extrair_narrativa_txt(p) for p in txts]
    df = pd.DataFrame(registros)

    # Filtra relatórios válidos (com narrativa extraída suficiente para análise semântica)
    df_validos = df[df["chars"] >= 300].reset_index(drop=True)
    print(f"Relatórios encontrados: {len(df)} | Válidos para o pipeline: {len(df_validos)}")
    if len(df_validos) < 6:
        raise ValueError("Amostra válida insuficiente para clusterização (mínimo recomendado: >= 6).")

    # 2. Geração de Embeddings com BERTimbau
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Carregando {MODELO_BERT} em {device}...")
    tokenizer = AutoTokenizer.from_pretrained(MODELO_BERT)
    tokenizer.model_max_length = 1_000_000  # Evita aviso antes da segmentação manual em chunks de 400 tokens
    model = AutoModel.from_pretrained(MODELO_BERT).to(device)
    model.eval()

    embeddings = np.vstack([
        gerar_embedding_documento(txt, tokenizer, model, device, CHUNK_SIZE, OVERLAP)
        for txt in df_validos["texto_combinado"]
    ])

    # Normalização L2: torna a distância euclidiana no K-Means equivalente à distância do cosseno
    embeddings_norm = normalize(embeddings, norm="l2")

    # 3. Escolha de K por Silhouette Score (entre 3 e 7 clusters)
    max_k = min(7, len(df_validos) - 1)
    melhor_k, melhor_sil = 3, -1.0

    print("\nAvaliação de número de clusters (Silhouette Cosseno):")
    for k in range(3, max_k + 1):
        km = KMeans(n_clusters=k, random_state=SEED, n_init=20)
        labels = km.fit_predict(embeddings_norm)
        sil = silhouette_score(embeddings_norm, labels, metric="cosine")
        print(f"  K={k}: Silhouette = {sil:.4f}")
        if sil > melhor_sil:
            melhor_k, melhor_sil = k, sil

    # Usa K manual se configurado; caso contrário, adota o K de maior Silhouette
    k_final = K_ESCOLHIDO if K_ESCOLHIDO else melhor_k
    print(f"\nSelecionado K={k_final} (Silhouette={melhor_sil:.4f})")

    km_final = KMeans(n_clusters=k_final, random_state=SEED, n_init=20)
    df_validos["cluster"] = km_final.fit_predict(embeddings_norm)

    # 4. Termos mais representativos por cluster (via TF-IDF) para nomeação manual dos fatores
    vec = TfidfVectorizer(
        max_df=0.85,        # Ignora termos presentes em mais de 85% dos relatórios
        min_df=2,           # Exige ocorrência em pelo menos 2 documentos
        ngram_range=(1, 2), # Considera unigramas e bigramas
        stop_words=STOPWORDS_PT,
    )
    X_tfidf = vec.fit_transform(df_validos["texto_combinado"])
    termos = np.array(vec.get_feature_names_out())

    print("\n--- RESUMO DOS CLUSTERS PARA NOMEAÇÃO ---")
    for c in range(k_final):
        idx = df_validos.index[df_validos["cluster"] == c].tolist()
        media_tfidf = np.asarray(X_tfidf[idx].mean(axis=0)).ravel()
        top_idx = media_tfidf.argsort()[::-1][:10]
        top_termos = ", ".join(termos[top_idx])
        pct = 100 * len(idx) / len(df_validos)
        print(f"Cluster C{c} | {len(idx)} docs ({pct:.1f}%) | Termos: {top_termos}")

    # 5. Salva artefatos consumidos pelo Estágio 2 (3-Classifcacao.py)
    df_validos.to_csv("corpus_clusterizado.csv", index=False)
    np.save("embeddings_bertimbau.npy", embeddings_norm)
    print("\nArquivos salvos: corpus_clusterizado.csv e embeddings_bertimbau.npy")


if __name__ == "__main__":
    main()
