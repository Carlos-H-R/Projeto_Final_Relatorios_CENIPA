"""Etapa 3 do pipeline (Estágio 2): benchmark supervisionado, figuras, tabela LaTeX e análise de erros.

Carrega o corpus clusterizado e os embeddings 768d gerados no Estágio 1, produz
gráficos exploratórios em ``img/`` (distribuição dos fatores e projeção PCA 2D),
avalia 5 classificadores (KNN, Random Forest, Extra Trees, XGBoost e SVM) ao longo
de 30 execuções estratificadas com validação cruzada 5-fold (GridSearchCV) e
exporta a tabela LaTeX completa em ``tbl/tabela_benchmark_latex.txt``, além da
matriz de confusão normalizada e do diagnóstico de erros para análise qualitativa.
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# --- CONFIGURAÇÕES ---
ARQUIVO_CORPUS = Path("corpus_clusterizado.csv")
ARQUIVO_EMBEDDINGS = Path("embeddings_bertimbau.npy")
PASTA_FIGURAS = Path("img")  # Diretório de saída para figuras (compatível com o LaTeX do TCC)
PASTA_TABELAS = Path("tbl")  # Diretório de saída para tabelas LaTeX (\input{tbl/...})
PASTA_FIGURAS.mkdir(exist_ok=True)
PASTA_TABELAS.mkdir(exist_ok=True)

N_RUNS = 30       # Número de execuções independentes para estimar média e desvio-padrão
TEST_SIZE = 0.25  # Proporção reservada para teste em cada split estratificado (75% treino / 25% teste)

# Mapeamento semântico dos 4 clusters descobertos no Estágio 1 (K=4 após PCA)
MAPA_CLUSTERS = {
    0: "Falhas de Motor e Combustível",
    1: "Conformidade Regulatória",
    2: "Pouso, Decolagem e Pista",
    3: "Julgamento e Cenário Operacional",
}


def formatar_pt(media: float, desvio: float) -> str:
    """Formata média ± desvio-padrão com vírgula decimal para tabela LaTeX em português."""
    return f"{media:.3f}".replace(".", ",") + r" $\pm$ " + f"{desvio:.3f}".replace(".", ",")


def criar_modelos_e_grades(n_classes: int, max_k_vizinhos: int, seed: int) -> dict:
    """Define os 5 classificadores do benchmark e suas grades de hiperparâmetros para GridSearchCV."""
    # Garante que n_neighbors nunca exceda o tamanho do menor fold de treino no KNN
    ks_validos = [k for k in [3, 5, 7, 9, 11] if k < max_k_vizinhos] or [1]
    eval_metric = "mlogloss" if n_classes > 2 else "logloss"

    return {
        "KNN": (
            KNeighborsClassifier(),
            {"n_neighbors": ks_validos, "weights": ["uniform", "distance"], "metric": ["cosine", "euclidean"]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=seed, n_jobs=1),
            {"n_estimators": [100, 200], "max_depth": [None, 10, 20], "class_weight": [None, "balanced"]},
        ),
        "Extra Trees": (
            ExtraTreesClassifier(random_state=seed, n_jobs=1),
            {"n_estimators": [100, 200], "max_depth": [None, 10, 20], "class_weight": [None, "balanced"]},
        ),
        "XGBoost": (
            XGBClassifier(
                random_state=seed,
                n_jobs=1,
                eval_metric=eval_metric,
                tree_method="hist",
            ),
            {"n_estimators": [100, 200], "max_depth": [3, 6], "learning_rate": [0.05, 0.1]},
        ),
        "SVM (Baseline)": (
            SVC(random_state=seed),
            {"C": [0.5, 1.0, 5.0, 10.0], "kernel": ["linear", "rbf"], "class_weight": [None, "balanced"]},
        ),
    }


def gerar_figuras_estagio1(df: pd.DataFrame, X: np.ndarray, nomes_classes: list[str]):
    """Gera e salva os gráficos exploratórios do Estágio 1 (frequência dos fatores e PCA 2D)."""
    sns.set_theme(style="whitegrid", font_scale=1.05)

    # 1. Distribuição de frequência dos fatores extraídos
    contagem = df["fator_nome"].value_counts().reindex(nomes_classes)
    plt.figure(figsize=(8.5, 4.4))
    ax = sns.barplot(
        x=contagem.values,
        y=contagem.index,
        hue=contagem.index,
        palette="Blues_d",
        legend=False,
    )
    for i, v in enumerate(contagem.values):
        ax.text(v + 1.5, i, f"{v} ({100*v/len(df):.1f}%)".replace(".", ","), va="center", fontsize=9.5)
    plt.xlabel("Número de Relatórios")
    plt.ylabel("")
    plt.title(f"Distribuição dos Fatores de Risco Extraídos (N = {len(df)})")
    plt.xlim(0, contagem.max() * 1.24)
    plt.tight_layout()
    plt.savefig(PASTA_FIGURAS / "distribuicao_fatores.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Projeção 2D (PCA) dos embeddings do BERTimbau para visualização da separabilidade
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    var_exp = pca.explained_variance_ratio_ * 100

    plt.figure(figsize=(8.0, 5.5))
    sns.scatterplot(
        x=coords[:, 0],
        y=coords[:, 1],
        hue=df["fator_nome"],
        hue_order=nomes_classes,
        palette="tab10",
        s=55,
        alpha=0.82,
    )
    plt.xlabel(f"Componente Principal 1 ({var_exp[0]:.1f}%)".replace(".", ","))
    plt.ylabel(f"Componente Principal 2 ({var_exp[1]:.1f}%)".replace(".", ","))
    plt.title("Projeção PCA dos Embeddings BERTimbau por Cluster")
    plt.legend(title="Fator Associado", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(PASTA_FIGURAS / "projecao_clusters_pca.png", dpi=300, bbox_inches="tight")
    plt.close()


def main():
    """Executa o Estágio 2: gera figuras, roda o benchmark em 30 splits e exporta artefatos."""
    # 1. Carregamento dos artefatos do Estágio 1
    df = pd.read_csv(ARQUIVO_CORPUS)
    X = np.load(ARQUIVO_EMBEDDINGS)
    y_raw = df["cluster"].values

    # Reindexa rótulos para 0..K-1 garantindo compatibilidade com XGBoost
    classes_unicas = sorted(np.unique(y_raw))
    mapa_idx = {c: i for i, c in enumerate(classes_unicas)}
    y = np.array([mapa_idx[c] for c in y_raw])
    nomes_classes = [MAPA_CLUSTERS.get(int(c), f"Cluster C{c}") for c in classes_unicas]
    df["fator_nome"] = [nomes_classes[idx] for idx in y]

    contagens = pd.Series(y).value_counts()
    print(f"Dataset carregado: {len(df)} documentos | {len(classes_unicas)} classes | menor classe: {contagens.min()} docs")

    # 2. Gráficos exploratórios dos clusters do Estágio 1
    gerar_figuras_estagio1(df, X, nomes_classes)

    # Estruturas acumuladoras de métricas, matrizes de confusão e erros por documento
    nomes_modelos = ["KNN", "Random Forest", "Extra Trees", "XGBoost", "SVM (Baseline)"]
    historico = {m: {"acc": [], "prec": [], "rec": [], "f1": []} for m in nomes_modelos}
    matrizes_acumuladas = {m: np.zeros((len(classes_unicas), len(classes_unicas)), dtype=int) for m in nomes_modelos}
    erros_por_doc = {m: np.zeros(len(df), dtype=int) for m in nomes_modelos}
    aparicoes_teste = np.zeros(len(df), dtype=int)

    indices = np.arange(len(df))

    # 3. Loop principal do benchmark (30 divisões estratificadas independentes + CV 5-fold)
    for run in range(N_RUNS):
        seed = 100 + run
        idx_tr, idx_te = train_test_split(
            indices, test_size=TEST_SIZE, stratify=y, random_state=seed
        )
        X_tr, X_te = X[idx_tr], X[idx_te]
        y_tr, y_te = y[idx_tr], y[idx_te]
        aparicoes_teste[idx_te] += 1

        # Validação cruzada estratificada 5-fold (reduz automaticamente se alguma classe tiver < 5 amostras no treino)
        min_tr = int(pd.Series(y_tr).value_counts().min())
        cv_splits = max(2, min(5, min_tr))
        cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
        modelos = criar_modelos_e_grades(len(classes_unicas), int(len(y_tr) * (1 - 1 / cv_splits)), seed)

        for nome, (estimador, grade) in modelos.items():
            # Busca de hiperparâmetros otimizando Macro-F1 (adequada a cenários multiclasse)
            gs = GridSearchCV(
                estimador,
                grade,
                scoring="f1_macro",
                cv=cv,
                n_jobs=-1,
                refit=True,
            )
            gs.fit(X_tr, y_tr)
            y_pred = gs.predict(X_te)

            # Registra métricas da execução atual
            historico[nome]["acc"].append(accuracy_score(y_te, y_pred))
            historico[nome]["prec"].append(precision_score(y_te, y_pred, average="macro", zero_division=0))
            historico[nome]["rec"].append(recall_score(y_te, y_pred, average="macro", zero_division=0))
            historico[nome]["f1"].append(f1_score(y_te, y_pred, average="macro", zero_division=0))

            # Acumula matriz de confusão e contagem de erros por documento para análise posterior
            matrizes_acumuladas[nome] += confusion_matrix(y_te, y_pred, labels=range(len(classes_unicas)))
            erros_por_doc[nome][idx_te[y_pred != y_te]] += 1

        if (run + 1) % 5 == 0 or run == 0:
            print(f"Execução {run + 1:2d}/{N_RUNS} concluída.")

    # 4. Consolidação das métricas (média ± desvio-padrão) e seleção do melhor modelo por Macro-F1
    linhas_csv = []
    linhas_latex = []
    melhor_modelo = None
    melhor_f1 = -1.0

    print("\n--- BENCHMARK FINAL (30 EXECUÇÕES) ---")
    for nome in nomes_modelos:
        acc_m, acc_s = np.mean(historico[nome]["acc"]), np.std(historico[nome]["acc"])
        pre_m, pre_s = np.mean(historico[nome]["prec"]), np.std(historico[nome]["prec"])
        rec_m, rec_s = np.mean(historico[nome]["rec"]), np.std(historico[nome]["rec"])
        f1_m, f1_s = np.mean(historico[nome]["f1"]), np.std(historico[nome]["f1"])

        print(f"{nome:15s} | Acc: {acc_m:.3f}±{acc_s:.3f} | Prec: {pre_m:.3f}±{pre_s:.3f} | Rec: {rec_m:.3f}±{rec_s:.3f} | Macro-F1: {f1_m:.3f}±{f1_s:.3f}")

        linhas_csv.append({
            "modelo": nome,
            "acc_media": acc_m, "acc_std": acc_s,
            "prec_media": pre_m, "prec_std": pre_s,
            "rec_media": rec_m, "rec_std": rec_s,
            "macro_f1_media": f1_m, "macro_f1_std": f1_s,
        })
        linhas_latex.append(
            f"{nome:15s} & {formatar_pt(acc_m, acc_s)} & {formatar_pt(pre_m, pre_s)} & "
            f"{formatar_pt(rec_m, rec_s)} & {formatar_pt(f1_m, f1_s)} \\\\"
        )

        if f1_m > melhor_f1:
            melhor_f1 = f1_m
            melhor_modelo = nome

    pd.DataFrame(linhas_csv).to_csv("resultados_benchmark.csv", index=False)

    # Exporta o bloco tabular completo (booktabs) pronto para \input{tbl/tabela_benchmark_latex.txt}
    tabela_completa = "\n".join([
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Modelo} & \textbf{Acurácia} & \textbf{Precisão} & \textbf{Revocação} & \textbf{Macro-F1} \\",
        r"\midrule",
        *linhas_latex,
        r"\bottomrule",
        r"\end{tabular}",
    ])
    (PASTA_TABELAS / "tabela_benchmark_latex.txt").write_text(tabela_completa, encoding="utf-8")

    # 5. Matriz de confusão normalizada por linha (recall por classe) do melhor modelo
    cm = matrizes_acumuladas[melhor_modelo]
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    plt.figure(figsize=(7.2, 6.0))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=nomes_classes,
        yticklabels=nomes_classes,
        vmin=0.0,
        vmax=1.0,
    )
    plt.xlabel("Fator Predito")
    plt.ylabel("Fator Real (Estágio 1)")
    plt.title(f"Matriz de Confusão Normalizada — {melhor_modelo} (30 execuções)")
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(PASTA_FIGURAS / "matriz_confusao_melhor_modelo.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 6. Diagnóstico rápido das confusões no terminal para subsidiar a discussão qualitativa (Seção 4.3)
    print(f"\nMelhor modelo: {melhor_modelo} (Macro-F1 = {melhor_f1:.3f})")
    print("Taxa de acerto por classe (diagonal da matriz):")
    for i, nome_c in enumerate(nomes_classes):
        print(f"  {nome_c}: {100*cm_norm[i, i]:.1f}%")

    pares_erro = []
    for i in range(len(nomes_classes)):
        for j in range(len(nomes_classes)):
            if i != j and cm[i, j] > 0:
                pares_erro.append((cm_norm[i, j], cm[i, j], nomes_classes[i], nomes_classes[j]))
    pares_erro.sort(reverse=True)
    print("Maiores confusões (Real -> Predito):")
    for taxa, qtd, real_c, pred_c in pares_erro[:4]:
        print(f"  {real_c} -> {pred_c}: {100*taxa:.1f}% ({qtd} ocorrências nas 30 execuções)")

    # 7. Exporta relatórios ordenados pela taxa de erro para análise qualitativa no TCC
    taxa_erro = np.divide(erros_por_doc[melhor_modelo], np.maximum(aparicoes_teste, 1))
    df_erros = pd.DataFrame({
        "arquivo": df["arquivo"],
        "fator_atribuido": df["fator_nome"],
        "vezes_no_teste": aparicoes_teste,
        "erros_melhor_modelo": erros_por_doc[melhor_modelo],
        "taxa_erro": np.round(taxa_erro, 3),
    }).sort_values(by=["taxa_erro", "erros_melhor_modelo"], ascending=False)
    df_erros.to_csv("erros_analise_qualitativa.csv", index=False)

    print("\nArtefatos prontos em: img/*.png, tbl/tabela_benchmark_latex.txt, resultados_benchmark.csv e erros_analise_qualitativa.csv")


if __name__ == "__main__":
    main()
