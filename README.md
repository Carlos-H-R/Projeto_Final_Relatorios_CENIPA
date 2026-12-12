# Projeto Final — Análise de Risco em Relatórios do CENIPA com PLN

Repositório do Projeto Final do curso de Ciência da Computação. O objetivo é aplicar técnicas de **Processamento de Linguagem Natural (PLN)**, **Aprendizado Não Supervisionado** e **Aprendizado Supervisionado** para extrair, agrupar e classificar fatores de risco a partir das narrativas dos relatórios finais de ocorrências aeronáuticas do **CENIPA**.

---

## Arquitetura do Pipeline

O projeto é estruturado em um pipeline sequencial de 3 etapas:

```mermaid
flowchart TD
    A["PDFs do CENIPA<br/>(Relatórios Completos e Simplificados)"] --> B["1-Extracao.py<br/>PyMuPDF + EasyOCR (GPU/CPU)"]
    B --> C["cache_txt/*.txt<br/>(Texto extraído em cache)"]
    C --> D["2-Embedding_Clusterizacao.py<br/>Regex (Histórico + Análise) + Limpeza<br/>BERTimbau (Chunking + Mean Pooling)<br/>K-Means (Silhouette Cosseno) + TF-IDF"]
    D --> E["corpus_clusterizado.csv<br/>embeddings_bertimbau.npy"]
    E --> F["3-Classifcacao.py<br/>Benchmark 30 execuções + GridSearchCV<br/>(KNN, RF, Extra Trees, XGBoost, SVM)"]
    F --> G["resultados_benchmark.csv<br/>tabela_benchmark_latex.txt<br/>erros_analise_qualitativa.csv<br/>figuras/*.png"]
```

---

## Etapas do Pipeline

### 1. Extração de Texto e OCR — `1-Extracao.py`
Converte os relatórios finais do CENIPA em PDF para texto plano, lidando tanto com documentos digitais quanto com relatórios escaneados:
- **Extração híbrida por página:** utiliza `pymupdf` para extrair texto nativo; páginas com menos de `80` caracteres (`LIMIAR_TEXTO_NATIVO`) são renderizadas a `200 DPI` e processadas com **EasyOCR** (idioma `pt`, com aceleração CUDA quando disponível).
- **Cache incremental:** salva cada relatório em `./cache_txt/<nome>.txt` e ignora arquivos já extraídos (`> 200` bytes), evitando reprocessamento.

### 2. Estágio 1: Embeddings e Clusterização — `2-Embedding_Clusterizacao.py`
Transforma os textos extraídos em representações vetoriais densas e descobre agrupamentos temáticos de risco:
- **Recorte narrativo:** extrai automaticamente as seções **1.1. Histórico do voo** e **2. Análise** a partir de `./cache_txt/`, contemplando Relatórios Finais Completos, Relatórios Finais Simplificados (RFS) e variações de OCR, descartando entradas curtas do Sumário.
- **Limpeza conservadora:** remove cabeçalhos repetitivos do CENIPA (`A-XXX/CENIPA/AAAA`), numeração de páginas e hifenização de fim de linha, preservando siglas aeronáuticas e acentuação.
- **Embeddings com BERTimbau:** utiliza `neuralmind/bert-base-portuguese-cased` com janela deslizante (`CHUNK_SIZE = 400`, `OVERLAP = 50`), *mean pooling* por chunk, média vetorial por documento e normalização L2.
- **Clusterização e interpretação:** executa **K-Means** avaliando `K` entre 3 e 7 via **Silhouette Score (distância do cosseno)** e extrai os 10 termos **TF-IDF** (uni e bigramas) mais representativos por cluster para nomeação manual.
- **Saídas:** `corpus_clusterizado.csv` e `embeddings_bertimbau.npy`.

### 3. Estágio 2: Classificação Supervisionada e Análise de Erros — `3-Classifcacao.py`
Avalia a capacidade de classificadores supervisionados reproduzirem os fatores de risco identificados no Estágio 1 a partir dos embeddings do BERTimbau:
- **Mapeamento semântico dos clusters (`MAPA_CLUSTERS`):**
  - `Cluster 0`: *Operação em Voo e Terreno* (80 relatórios)
  - `Cluster 1`: *Sistemas, Motor e Manutenção* (80 relatórios)
  - `Cluster 2`: *Conformidade Regulatória (RBAC 91)* (9 relatórios)
- **Protocolo experimental:** `30` execuções independentes com divisão estratificada treino/teste (`75% / 25%`) e otimização de hiperparâmetros via `GridSearchCV` com validação cruzada estratificada (`scoring="f1_macro"`).
- **Modelos avaliados:** KNN, Random Forest, Extra Trees, XGBoost e SVM (Baseline).
- **Saídas:**
  - `resultados_benchmark.csv` — métricas consolidadas (média e desvio-padrão).
  - `tabela_benchmark_latex.txt` — linhas formatadas em LaTeX (padrão decimal em português).
  - `erros_analise_qualitativa.csv` — taxa de erro por relatório no melhor modelo para inspeção qualitativa.
  - `figuras/distribuicao_fatores.png` — distribuição de frequência dos fatores extraídos.
  - `figuras/projecao_clusters_pca.png` — projeção 2D (PCA) dos embeddings por cluster.
  - `figuras/matriz_confusao_melhor_modelo.png` — matriz de confusão normalizada agregada nas 30 execuções.

---

## Estrutura do Repositório

```text
Projeto_Final_Relatorios_CENIPA/
├── 1-Extracao.py                  # Etapa 1: Extração PDF -> TXT (PyMuPDF + EasyOCR)
├── 2-Embedding_Clusterizacao.py   # Etapa 2 (Estágio 1): BERTimbau + K-Means + TF-IDF
├── 3-Classifcacao.py              # Etapa 3 (Estágio 2): Benchmark de classificadores e gráficos
├── requirements.txt               # Dependências do ambiente Python
├── README.md                      # Documentação do projeto
├── cache_txt/                     # Textos extraídos dos PDFs (gerado pela Etapa 1)
├── corpus_clusterizado.csv        # Corpus filtrado com clusters (gerado pela Etapa 2)
├── embeddings_bertimbau.npy       # Matriz de embeddings L2-normalizados (gerado pela Etapa 2)
├── resultados_benchmark.csv       # Métricas do benchmark (gerado pela Etapa 3)
├── tabela_benchmark_latex.txt     # Tabela pronta para LaTeX (gerado pela Etapa 3)
├── erros_analise_qualitativa.csv  # Relatórios com maior taxa de erro (gerado pela Etapa 3)
└── figuras/                       # Gráficos em 300 DPI (gerado pela Etapa 3)
    ├── distribuicao_fatores.png
    ├── projecao_clusters_pca.png
    └── matriz_confusao_melhor_modelo.png
```

---

## Resultados Obtidos (Corpus de 169 Relatórios — 30 Execuções)

| Modelo | Acurácia | Precisão (Macro) | Recall (Macro) | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| KNN | 0,879 ± 0,055 | 0,910 ± 0,069 | 0,875 ± 0,089 | 0,884 ± 0,079 |
| Random Forest | 0,938 ± 0,033 | 0,937 ± 0,091 | 0,891 ± 0,103 | 0,905 ± 0,095 |
| Extra Trees | 0,943 ± 0,031 | 0,929 ± 0,114 | 0,885 ± 0,116 | 0,897 ± 0,112 |
| XGBoost | 0,868 ± 0,056 | 0,868 ± 0,117 | 0,828 ± 0,117 | 0,839 ± 0,113 |
| **SVM (Baseline)** | **0,964 ± 0,030** | **0,976 ± 0,020** | **0,949 ± 0,070** | **0,957 ± 0,053** |

---

## Como Executar

### Pré-requisitos
- **Python 3.12** (recomendado para compatibilidade com PyTorch CUDA e EasyOCR).
- Ambiente virtual configurado (`.venv`) com as dependências instaladas (`pymupdf`, `easyocr`, `torch`, `transformers`, `scikit-learn`, `xgboost`, `pandas`, `numpy`, `matplotlib`, `seaborn`).

### Execução do Pipeline

1. Ajuste o caminho `PASTA_PDFS` em `1-Extracao.py` para o diretório contendo os PDFs do CENIPA.
2. Execute os scripts em ordem utilizando o Python do ambiente virtual:

```powershell
# Etapa 1: Extração de texto e OCR para ./cache_txt
.\.venv\Scripts\python.exe .\1-Extracao.py

# Etapa 2 (Estágio 1): Recorte narrativo, embeddings BERTimbau e K-Means
.\.venv\Scripts\python.exe .\2-Embedding_Clusterizacao.py

# Etapa 3 (Estágio 2): Benchmark supervisionado, figuras e tabelas
.\.venv\Scripts\python.exe .\3-Classifcacao.py
```

> **Observação:** caso altere o número de clusters ou o corpus no Estágio 1, revise os termos TF-IDF impressos no terminal e atualize o dicionário `MAPA_CLUSTERS` em `3-Classifcacao.py` antes de executar o Estágio 2.
