"""Etapa 2 do pipeline (Estágio 1): recorte narrativo, embeddings BERTimbau, PCA e clusterização.

Lê os textos em cache gerados por ``1-Extracao.py``, extrai as seções
"1.1. Histórico do voo" e "2. Análise", gera (ou reutiliza em cache) embeddings
densos 768d por documento com o modelo BERTimbau (janelas deslizantes + mean
pooling), aplica redução de dimensionalidade via PCA apenas para o agrupamento
K-Means (selecionando K por Silhouette Cosseno com critério de equilíbrio) e
identifica os termos TF-IDF mais discriminativos de cada cluster.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize
from transformers import AutoModel, AutoTokenizer

# --- CONFIGURAÇÕES ---
PASTA_CACHE_TXT = Path("./cache_txt")                  # Entrada gerada por 1-Extracao.py
ARQ_EMBEDDINGS = Path("./embeddings_bertimbau.npy")    # Cache de vetores 768d L2-normalizados (também usado no Estágio 2)
ARQ_CACHE_TEXTOS = Path("./corpus_clusterizado.csv")   # CSV final com narrativa extraída e cluster atribuído

MODELO_BERT = "neuralmind/bert-base-portuguese-cased"  # BERTimbau (português)
CHUNK_SIZE = 400                                       # Tokens úteis por janela (abaixo do limite de 512 do BERT)
OVERLAP = 50                                           # Sobreposição entre janelas consecutivas para manter contexto

PCA_COMPONENTES = 15       # Dimensões mantidas pelo PCA antes do K-Means (mitiga a maldição da dimensionalidade em 768d)
K_ESCOLHIDO = None         # Defina um inteiro (ex: 5) ou deixe None para escolher automaticamente pelo melhor Silhouette
MIN_DOCS_POR_CLUSTER = 20  # Mínimo de relatórios por cluster para priorizar partições equilibradas na seleção de K
SEED = 42                  # Semente fixa para reprodutibilidade do PCA e do K-Means

# Lista de stopwords em português e termos genéricos do domínio aeronáutico
# usada apenas na extração de termos TF-IDF discriminativos dos clusters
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
# Captura "1.1. Histórico do voo" (tolerando variações de OCR como 1.l, 0/o) até a próxima
# subseção (1.2..1.9 em relatórios completos) ou diretamente até "2. ANÁLISE" (em RFS).
REGEX_HISTORICO = re.compile(
    r"(?im)^\s*1[.,]\s*[1lI][.,]?\s*hist[oó0]rico\s+do\s+v[oô0]{1,2}o?[.,]?[ \t]*\r?\n(.*?)"
    r"(?=^\s*(?:1[.,]\s*[2-9]\b|2[.,]?\s*(?:an[aáàâ]lise|\S+\s*\(\s*coment[aá]rios\s*/\s*pesquisas\s*\))))",
    re.DOTALL,
)

# Captura "2. ANÁLISE" (incluindo "(Comentários / Pesquisas)" e pequenas falhas de OCR)
# até o início da seção "3. CONCLUSÕES" (ou "3. Fatos").
REGEX_ANALISE = re.compile(
    r"(?im)^\s*2[.,]?\s*(?:an[aáàâ]lise[.,]?(?:\s*\(\s*coment[aá]rios\s*/\s*pesquisas\s*\))?"
    r"|\S+\s*\(\s*coment[aá]rios\s*/\s*pesquisas\s*\))[ \t]*\r?\n(.*?)"
    r"(?=^\s*3[.,]?\s*(?:conclus[aãáõoó]|fatos))",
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


def extrair_secoes_ocr(texto_bruto: str) -> dict:
    """Extrai Histórico do voo e Análise de um texto (nativo ou OCR) e retorna métricas de diagnóstico."""
    hist = _extrair_melhor_secao(REGEX_HISTORICO, texto_bruto)
    analise = _extrair_melhor_secao(REGEX_ANALISE, texto_bruto)
    combinado = f"{hist}\n{analise}".strip()

    return {
        "chars_total": len(texto_bruto.strip()),
        "chars_historico": len(hist),
        "chars_analise": len(analise),
        "historico": hist,
        "analise": analise,
        "texto_combinado": combinado,
        "chars_combinado": len(combinado),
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


def carregar_ou_gerar_embeddings(df_validos: pd.DataFrame) -> np.ndarray:
    """Reutiliza embeddings 768d em cache quando o conjunto e a ordem dos arquivos não mudaram.

    Evita recomputar o BERTimbau ao ajustar apenas parâmetros de PCA ou clusterização.
    Caso o cache não exista ou o corpus tenha sido alterado, gera e salva os vetores 768d
    normalizados em L2 em ``ARQ_EMBEDDINGS``.
    """
    if ARQ_EMBEDDINGS.exists() and ARQ_CACHE_TEXTOS.exists():
        df_antigo = pd.read_csv(ARQ_CACHE_TEXTOS)
        # Garante correspondência exata linha a linha entre os embeddings salvos e o DataFrame atual
        if "arquivo" in df_antigo.columns and list(df_antigo["arquivo"]) == list(df_validos["arquivo"]):
            X = np.load(ARQ_EMBEDDINGS)
            if X.shape[0] == len(df_validos):
                print(f"Reutilizando embeddings em cache: {ARQ_EMBEDDINGS} {X.shape}")
                return X

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nCarregando {MODELO_BERT} em {device}...")
    tokenizer = AutoTokenizer.from_pretrained(MODELO_BERT)
    tokenizer.model_max_length = 1_000_000  # Evita aviso antes da segmentação manual em chunks de 400 tokens
    model = AutoModel.from_pretrained(MODELO_BERT).to(device)
    model.eval()

    embeddings = []
    for i, txt in enumerate(df_validos["texto_combinado"], 1):
        embeddings.append(
            gerar_embedding_documento(txt, tokenizer, model, device, CHUNK_SIZE, OVERLAP)
        )
        if i % 25 == 0 or i == len(df_validos):
            print(f"  Embeddings gerados: {i}/{len(df_validos)}")

    # Normalização L2 para que a distância euclidiana equivalha à distância do cosseno
    X_norm = normalize(np.vstack(embeddings), norm="l2")
    np.save(ARQ_EMBEDDINGS, X_norm)
    print(f"Embeddings 768d salvos em {ARQ_EMBEDDINGS} {X_norm.shape}")
    return X_norm


def aplicar_pca_para_clusterizacao(X_768: np.ndarray, n_componentes: int, seed: int) -> np.ndarray:
    """Projeta os embeddings 768d em um subespaço compacto via PCA e renormaliza em L2.

    A redução para ``n_componentes`` dimensões reduz ruído e colinearidade antes do K-Means,
    melhorando a separação geométrica dos clusters sem descartar os embeddings 768d originais
    (que permanecem intactos para os classificadores supervisionados do Estágio 2).
    """
    # Limita n_componentes ao máximo matematicamente válido para o tamanho do corpus
    n_comp = min(n_componentes, X_768.shape[0] - 1, X_768.shape[1])
    pca = PCA(n_components=n_comp, random_state=seed)
    X_pca = pca.fit_transform(X_768)

    # Renormaliza em L2 após a projeção para manter a métrica angular (cosseno) no K-Means
    X_pca_norm = normalize(X_pca, norm="l2")
    var_acum = 100 * pca.explained_variance_ratio_.sum()
    print(f"\nPCA({n_comp}) retém {var_acum:.1f}% da variância dos embeddings.")
    return X_pca_norm


def main():
    """Executa o Estágio 1: recorte narrativo, embeddings BERTimbau, PCA, K-Means e TF-IDF."""
    # 1. Leitura dos arquivos .txt gerados na Etapa 1 e diagnóstico do recorte das seções
    arquivos = sorted(PASTA_CACHE_TXT.glob("*.txt"))
    if not arquivos:
        raise FileNotFoundError(
            f"Nenhum .txt encontrado em {PASTA_CACHE_TXT.resolve()}. "
            "Execute 1-Extracao.py primeiro."
        )

    registros = []
    for txt_path in arquivos:
        conteudo = txt_path.read_text(encoding="utf-8", errors="ignore")
        info = extrair_secoes_ocr(conteudo)
        info["arquivo"] = f"{txt_path.stem}.pdf"  # Mantém o nome do PDF original como identificador
        registros.append(info)

    df = pd.DataFrame(registros)

    # Exporta relatório de auditoria da extração (sem os textos longos) para inspecionar eventuais falhas
    colunas_diag = ["arquivo", "chars_total", "chars_historico", "chars_analise", "chars_combinado"]
    df[colunas_diag].to_csv("diagnostico_secoes.csv", index=False)

    df_validos = df[df["chars_combinado"] >= 300].reset_index(drop=True)
    falhas = df[df["chars_combinado"] < 300]

    taxa = 100 * len(df_validos) / len(df)
    print(f"Arquivos .txt lidos: {len(df)} | Válidos (>=300 chars): {len(df_validos)} ({taxa:.1f}%)")
    print(
        f"  Capturou 1.1 Histórico: {(df['chars_historico'] > 0).sum()} | "
        f"Capturou 2. Análise: {(df['chars_analise'] > 0).sum()} | "
        f"Falhas (<300 chars): {len(falhas)}"
    )

    if len(df_validos) < 20:
        raise RuntimeError("Poucos documentos válidos. Verifique diagnostico_secoes.csv.")

    # 2. Embeddings originais (768d L2) -> preservados em disco para o Estágio 2 (3-Classifcacao.py)
    X_768 = carregar_ou_gerar_embeddings(df_validos)

    # 3. Redução PCA aplicada exclusivamente ao espaço de clusterização do Estágio 1
    X_pca = aplicar_pca_para_clusterizacao(X_768, PCA_COMPONENTES, SEED)

    # 4. Avaliação de K (3 a 7) usando Silhouette Cosseno sobre os embeddings reduzidos por PCA
    ks_avaliar = sorted(set(range(3, 8)) | ({K_ESCOLHIDO} if K_ESCOLHIDO is not None else set()))
    candidatos = []
    print("\nAvaliação de K (Silhouette Cosseno após PCA):")
    for k in ks_avaliar:
        labels = KMeans(n_clusters=k, random_state=SEED, n_init=30).fit_predict(X_pca)
        sil = silhouette_score(X_pca, labels, metric="cosine")
        contagens = pd.Series(labels).value_counts().sort_index().to_dict()
        min_c = min(contagens.values())
        candidatos.append((k, sil, min_c, labels))
        aviso = "" if min_c >= MIN_DOCS_POR_CLUSTER else f"  [< {MIN_DOCS_POR_CLUSTER} docs]"
        print(f"  K={k}: Silhouette = {sil:.4f} | Tamanhos = {contagens}{aviso}")

    # Prioriza partições equilibradas (>= MIN_DOCS_POR_CLUSTER em todos os grupos), salvo se K_ESCOLHIDO for fixado
    if K_ESCOLHIDO is not None:
        escolhido = next(c for c in candidatos if c[0] == K_ESCOLHIDO)
    else:
        equilibrados = [c for c in candidatos if c[2] >= MIN_DOCS_POR_CLUSTER]
        escolhido = max(equilibrados or candidatos, key=lambda c: c[1])

    k_final, sil_final, _, labels_final = escolhido
    df_validos["cluster"] = labels_final
    print(f"\nSelecionado K={k_final} (Silhouette Cosseno = {sil_final:.4f})")

    # 5. Termos discriminativos por cluster (média TF-IDF do cluster menos média global do corpus)
    # Subtrair a média global destaca termos realmente exclusivos de cada grupo, em vez de palavras comuns a todos
    vec = TfidfVectorizer(
        max_df=0.80,
        min_df=3,
        ngram_range=(1, 2),
        stop_words=STOPWORDS_PT,
    )
    X_tfidf = vec.fit_transform(df_validos["texto_combinado"])
    termos = np.array(vec.get_feature_names_out())
    media_global = np.asarray(X_tfidf.mean(axis=0)).ravel()

    print("\n--- RESUMO DOS CLUSTERS (TERMOS DISCRIMINATIVOS) ---")
    for c in range(k_final):
        idx = df_validos.index[df_validos["cluster"] == c].tolist()
        diff = np.asarray(X_tfidf[idx].mean(axis=0)).ravel() - media_global
        top_termos = ", ".join(termos[diff.argsort()[::-1][:10]])
        pct = 100 * len(idx) / len(df_validos)
        print(f"C{c} | {len(idx):3d} docs ({pct:4.1f}%) | {top_termos}")

    # 6. Salva o corpus clusterizado para o Estágio 2 (3-Classifcacao.py)
    df_validos.to_csv(ARQ_CACHE_TEXTOS, index=False)
    print(f"\nSalvos: {ARQ_CACHE_TEXTOS}, {ARQ_EMBEDDINGS} e diagnostico_secoes.csv")


if __name__ == "__main__":
    main()
