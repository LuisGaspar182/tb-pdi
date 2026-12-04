# =============================================================================
# Trabalho Prático de PDI - ECOI24 (UNIFEI)
# Pipeline de classificação de imagens - base Four Shapes
# Aluno: Luís <sobrenome>
#
# BIBLIOTECAS NECESSÁRIAS (Python 3.12):
#   pip install opencv-python numpy scikit-learn scikit-image matplotlib joblib
#   (o pacote opencv-contrib-python também serve; nenhum módulo extra é usado)
#
# BASE DE DADOS:
#   Four Shapes - https://www.kaggle.com/datasets/smeschke/four-shapes
#   Baixe e descompacte de forma que exista, ao lado deste arquivo, a pasta
#       shapes/circle  shapes/square  shapes/star  shapes/triangle
#
# COMO EXECUTAR (a partir da pasta deste arquivo):
#   python tp_pdi.py
#   As figuras e tabelas são gravadas na pasta "resultados", o modelo treinado
#   em "modelo_tp_pdi.joblib" e quatro imagens de exemplo na pasta "exemplos".
#
# CLASSIFICAR UMA IMAGEM NOVA (depois de executar o programa uma vez):
#   python -c "import tp_pdi; print(tp_pdi.classificar_imagem('exemplos/star.png'))"
# =============================================================================

import glob
import os

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")                       # figuras só em arquivo, sem janelas
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ----------------------------- parâmetros gerais -----------------------------
PASTA_BASE = "shapes"                       # pasta com uma subpasta por classe
PASTA_RESULTADOS = "resultados"             # onde ficam figuras e tabelas
PASTA_EXEMPLOS = "exemplos"                 # imagens da base fora da amostra usada
ARQUIVO_MODELO = "modelo_tp_pdi.joblib"     # classificador treinado
CLASSES = ["circle", "square", "star", "triangle"]
IMAGENS_POR_CLASSE = 100
TAMANHO = (200, 200)                        # (largura, altura) das imagens
SEMENTE = 42                                # semente única do trabalho
SIGMA_RUIDO = 20.0                          # desvio-padrão do ruído gaussiano

# parâmetros dos filtros (ponto de partida: valores usados na Aula 20)
JANELA_MEDIA = (3, 3)                       # filtro da média
NLM_H = 15                                  # NLM: força da filtragem
NLM_PATCH = 7                               # NLM: lado do bloco comparado
NLM_BUSCA = 21                              # NLM: lado da janela de busca
DIFUSAO_LAMBDA = 0.2                        # difusão: passo (<= 0,25 com 4 vizinhos)
DIFUSAO_KAPPA = 25.0                        # difusão: limiar de gradiente das bordas
DIFUSAO_ITERACOES = 20                      # difusão: número de iterações

# parâmetro da segmentação
TAMANHO_ELEMENTO = 5                        # lado do elemento estruturante (disco)

# parâmetros do HOG: janela 64x64, bloco 16x16, passo 8, célula 8x8, 9 direções
HOG_JANELA = (64, 64)
HOG = cv2.HOGDescriptor(HOG_JANELA, (16, 16), (8, 8), (8, 8), 9)

# parâmetros da classificação
FRACAO_TESTE = 0.3                          # 70% treino, 30% teste
SVM_C = 10                                  # penalidade do SVM (kernel RBF)


# ------------------------------ Etapa 1: base --------------------------------
def carregar_base():
    """Lê IMAGENS_POR_CLASSE imagens de cada classe, em tons de cinza.

    Retorna:
        imagens  - array uint8 de formato (N, 200, 200)
        rotulos  - array de inteiros (N,), índice da classe em CLASSES
        caminhos - lista com o arquivo de origem de cada imagem
    """
    imagens, rotulos, caminhos = [], [], []

    for indice_classe, nome_classe in enumerate(CLASSES):
        # lista ordenada: a mesma seleção se repete em qualquer execução
        arquivos = sorted(glob.glob(os.path.join(PASTA_BASE, nome_classe, "*.png")))
        if len(arquivos) < IMAGENS_POR_CLASSE:
            raise FileNotFoundError(
                f"Classe '{nome_classe}': {len(arquivos)} imagens em "
                f"{os.path.join(PASTA_BASE, nome_classe)} (mínimo: {IMAGENS_POR_CLASSE})")

        # amostragem com passo fixo: a base vem de quadros de vídeo, e quadros
        # vizinhos são quase iguais; o passo espalha a escolha pela pasta toda
        passo = len(arquivos) // IMAGENS_POR_CLASSE
        escolhidos = arquivos[::passo][:IMAGENS_POR_CLASSE]

        for caminho in escolhidos:
            imagem = cv2.imread(caminho, cv2.IMREAD_GRAYSCALE)
            if imagem is None:
                raise FileNotFoundError(f"Não foi possível ler: {caminho}")
            if (imagem.shape[1], imagem.shape[0]) != TAMANHO:
                imagem = cv2.resize(imagem, TAMANHO)   # garante 200x200
            imagens.append(imagem)
            rotulos.append(indice_classe)
            caminhos.append(caminho)

        print(f"  {nome_classe:<9} {len(arquivos):5d} disponíveis, "
              f"passo {passo:3d}, {len(escolhidos)} usadas")

    return np.array(imagens), np.array(rotulos), caminhos


def salvar_exemplos_base(imagens, rotulos):
    """Grava uma figura com a primeira imagem de cada classe, lado a lado."""
    os.makedirs(PASTA_RESULTADOS, exist_ok=True)
    primeiras = [imagens[rotulos == c][0] for c in range(len(CLASSES))]
    cv2.imwrite(os.path.join(PASTA_RESULTADOS, "01_exemplos_base.png"),
                np.hstack(primeiras))


# ------------------------------ Etapa 2: ruído -------------------------------
def aplicar_ruido(imagens):
    """Soma ruído gaussiano de média 0 e desvio SIGMA_RUIDO a todas as imagens.

    O gerador é criado aqui, com a semente fixa, e as imagens são percorridas
    sempre na mesma ordem; assim o ruído de cada imagem se repete a cada execução.
    Retorna um array uint8 com o mesmo formato da entrada.
    """
    gerador = np.random.default_rng(SEMENTE)
    ruidosas = []
    for imagem in imagens:
        ruido = gerador.normal(0.0, SIGMA_RUIDO, imagem.shape)
        # a soma é feita em ponto flutuante; o clip devolve à faixa 0..255
        soma = imagem.astype(np.float64) + ruido
        ruidosas.append(np.uint8(np.clip(soma, 0, 255)))
    return np.array(ruidosas)


def salvar_exemplos_ruido(imagens, ruidosas, rotulos):
    """Figura com uma imagem por classe: originais em cima, com ruído embaixo."""
    os.makedirs(PASTA_RESULTADOS, exist_ok=True)
    indices = [np.where(rotulos == c)[0][0] for c in range(len(CLASSES))]
    linha_original = np.hstack([imagens[i] for i in indices])
    linha_ruidosa = np.hstack([ruidosas[i] for i in indices])
    cv2.imwrite(os.path.join(PASTA_RESULTADOS, "02_exemplos_ruido.png"),
                np.vstack([linha_original, linha_ruidosa]))


# ---------------------------- Etapa 3: filtragem -----------------------------
def filtro_media(imagem):
    """Média aritmética dos vizinhos em uma janela JANELA_MEDIA."""
    return cv2.blur(imagem, JANELA_MEDIA)


def filtro_nlm(imagem):
    """Non-Local Means: média ponderada de pixels cujos blocos são parecidos."""
    return cv2.fastNlMeansDenoising(imagem, None, h=NLM_H,
                                    templateWindowSize=NLM_PATCH,
                                    searchWindowSize=NLM_BUSCA)


def filtro_difusao(imagem):
    """Difusão anisotrópica de Perona-Malik, implementada com NumPy.

    A cada iteração, cada pixel recebe uma parcela da diferença para os seus
    4 vizinhos. A parcela é ponderada pela condução c(d) = exp(-(d/kappa)^2):
    perto de 1 onde a diferença é pequena (região plana, o ruído se espalha)
    e perto de 0 onde é grande (borda, a difusão é bloqueada).
    """
    atual = imagem.astype(np.float64)
    for _ in range(DIFUSAO_ITERACOES):
        # borda replicada: o vizinho "de fora" repete o pixel, diferença zero
        borda = np.pad(atual, 1, mode="edge")
        diferencas = [borda[:-2, 1:-1] - atual,     # vizinho de cima
                      borda[2:, 1:-1] - atual,      # vizinho de baixo
                      borda[1:-1, :-2] - atual,     # vizinho da esquerda
                      borda[1:-1, 2:] - atual]      # vizinho da direita
        fluxo = np.zeros_like(atual)
        for d in diferencas:
            conducao = np.exp(-(d / DIFUSAO_KAPPA) ** 2)
            fluxo += conducao * d
        atual = atual + DIFUSAO_LAMBDA * fluxo
    return np.uint8(np.clip(atual, 0, 255))


# nome que aparece na tabela -> função que filtra UMA imagem uint8
FILTROS = {
    "Média 3x3": filtro_media,
    "Non-Local Means": filtro_nlm,
    "Difusão anisotrópica": filtro_difusao,
}


def aplicar_filtros(ruidosas):
    """Aplica os três filtros a todas as imagens com ruído.

    Retorna um dicionário {nome do filtro: array uint8 (N, 200, 200)}.
    """
    filtradas = {}
    for nome, funcao in FILTROS.items():
        filtradas[nome] = np.array([funcao(imagem) for imagem in ruidosas])
    return filtradas


def calcular_mse(original, estimada):
    """Erro quadrático médio entre duas imagens (0 = idênticas)."""
    diferenca = original.astype(np.float64) - estimada.astype(np.float64)
    return np.mean(diferenca ** 2)


def calcular_psnr(original, estimada):
    """Relação sinal-ruído de pico, em dB, para imagens de 8 bits."""
    erro = calcular_mse(original, estimada)
    if erro == 0:
        return float("inf")
    return 10 * np.log10(255.0 ** 2 / erro)


def calcular_ssim(original, estimada):
    """SSIM com janela gaussiana (sigma 1,5), como em Wang et al. (2004)."""
    return structural_similarity(original.astype(np.float64),
                                 estimada.astype(np.float64),
                                 data_range=255, gaussian_weights=True,
                                 sigma=1.5, use_sample_covariance=False)


def calcular_metricas(originais, versoes):
    """Mede MSE, PSNR e SSIM de cada versão contra as imagens originais.

    versoes: dicionário {nome: array de imagens}. As métricas são calculadas
    imagem a imagem; a tabela guarda a média e o desvio-padrão de cada uma.
    Retorna {nome: {"mse": (média, desvio), "psnr": (...), "ssim": (...)}}.
    """
    tabela = {}
    for nome, imagens in versoes.items():
        mse = [calcular_mse(f, g) for f, g in zip(originais, imagens)]
        psnr = [calcular_psnr(f, g) for f, g in zip(originais, imagens)]
        ssim = [calcular_ssim(f, g) for f, g in zip(originais, imagens)]
        tabela[nome] = {"mse": (np.mean(mse), np.std(mse)),
                        "psnr": (np.mean(psnr), np.std(psnr)),
                        "ssim": (np.mean(ssim), np.std(ssim))}
    return tabela


def escolher_filtro(tabela):
    """Devolve o nome do filtro de maior SSIM médio (critério do enunciado)."""
    return max(FILTROS, key=lambda nome: tabela[nome]["ssim"][0])


def salvar_tabela_filtros(tabela):
    """Mostra a tabela (média ± desvio) e grava uma cópia em arquivo texto."""
    linhas = [f"{'Versão':<22}{'MSE':>18}{'PSNR (dB)':>18}{'SSIM':>20}"]
    for nome, m in tabela.items():
        linhas.append(f"{nome:<22}"
                      f"{m['mse'][0]:>10.2f} ± {m['mse'][1]:<6.2f}"
                      f"{m['psnr'][0]:>9.2f} ± {m['psnr'][1]:<6.2f}"
                      f"{m['ssim'][0]:>10.4f} ± {m['ssim'][1]:<6.4f}")
    texto = "\n".join(linhas)
    print(texto)
    os.makedirs(PASTA_RESULTADOS, exist_ok=True)
    with open(os.path.join(PASTA_RESULTADOS, "03_tabela_filtros.txt"), "w",
              encoding="utf-8") as arquivo:
        arquivo.write(texto + "\n")


def salvar_exemplos_filtros(imagens, ruidosas, filtradas, rotulos):
    """Uma linha por classe: original, com ruído e o resultado de cada filtro."""
    indices = [np.where(rotulos == c)[0][0] for c in range(len(CLASSES))]
    linhas = []
    for i in indices:
        colunas = [imagens[i], ruidosas[i]] + [filtradas[nome][i] for nome in FILTROS]
        linhas.append(np.hstack(colunas))
    cv2.imwrite(os.path.join(PASTA_RESULTADOS, "03_exemplos_filtros.png"),
                np.vstack(linhas))


# --------------------------- Etapa 4: segmentação ----------------------------
def limiarizar_otsu(imagem):
    """Limiar de Otsu, invertido: a forma (escura) fica 255 e o fundo, 0."""
    _, binaria = cv2.threshold(imagem, 0, 255,
                               cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binaria


def segmentar_imagem(imagem):
    """Devolve a máscara (0 ou 255) do objeto de UMA imagem em tons de cinza.

    1) Otsu separa forma e fundo;
    2) abertura remove pontos brancos isolados e fechamento tapa furos pequenos;
    3) só o maior contorno externo é mantido e desenhado preenchido.
    """
    binaria = limiarizar_otsu(imagem)
    elemento = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                         (TAMANHO_ELEMENTO, TAMANHO_ELEMENTO))
    limpa = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, elemento)
    limpa = cv2.morphologyEx(limpa, cv2.MORPH_CLOSE, elemento)

    contornos, _ = cv2.findContours(limpa, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    mascara = np.zeros_like(limpa)
    if len(contornos) > 0:                      # imagem sem objeto: máscara vazia
        maior = max(contornos, key=cv2.contourArea)
        cv2.drawContours(mascara, [maior], -1, 255, -1)   # espessura -1 = preenchido
    return mascara


def segmentar(imagens):
    """Segmenta todas as imagens; retorna um array uint8 de máscaras."""
    return np.array([segmentar_imagem(imagem) for imagem in imagens])


def salvar_exemplos_mascaras(imagens, mascaras, rotulos):
    """Uma linha por classe: imagem de entrada, Otsu puro e máscara final."""
    indices = [np.where(rotulos == c)[0][0] for c in range(len(CLASSES))]
    linhas = [np.hstack([imagens[i], limiarizar_otsu(imagens[i]), mascaras[i]])
              for i in indices]
    cv2.imwrite(os.path.join(PASTA_RESULTADOS, "04_exemplos_mascaras.png"),
                np.vstack(linhas))


# --------------------------- Etapa 5: descritores ----------------------------
def descritor_hu(mascara):
    """7 momentos invariantes de Hu da máscara, em escala logarítmica.

    Os momentos têm ordens de grandeza muito diferentes (de 1e-1 a 1e-20);
    a transformação -sinal(h) * log10(|h|) coloca todos em faixas parecidas.
    """
    momentos = cv2.moments(mascara, binaryImage=True)
    h = cv2.HuMoments(momentos).ravel()
    return -np.sign(h) * np.log10(np.abs(h) + 1e-30)    # 1e-30 evita log(0)


def descritor_hog(imagem):
    """HOG da imagem em tons de cinza, redimensionada para HOG_JANELA."""
    reduzida = cv2.resize(imagem, HOG_JANELA)
    return HOG.compute(reduzida).ravel()


def extrair_descritores(imagens, mascaras):
    """Calcula os dois descritores de cada imagem.

    Hu usa a máscara (forma do objeto); HOG usa a imagem em tons de cinza.
    Retorna {"Hu": matriz (N, 7), "HOG": matriz (N, 1764)}.
    """
    return {"Hu": np.array([descritor_hu(m) for m in mascaras]),
            "HOG": np.array([descritor_hog(i) for i in imagens])}


# -------------------------- Etapa 6: classificação ---------------------------
def dividir_treino_teste(rotulos):
    """Sorteia UMA vez os índices de treino e de teste (70/30 estratificado).

    A divisão é feita sobre os índices das imagens, e não sobre os vetores,
    para que a mesma separação valha para qualquer descritor e para as três
    versões da base usadas na seção 5 do enunciado.
    """
    return train_test_split(np.arange(len(rotulos)), test_size=FRACAO_TESTE,
                            stratify=rotulos, random_state=SEMENTE)


def criar_classificadores():
    """Classificadores novos (ainda não treinados), cada um com o seu normalizador.

    Dentro do make_pipeline, o StandardScaler é ajustado só com os dados
    passados ao fit (o treino) e depois apenas aplicado nos dados de teste.
    """
    return {"SVM": make_pipeline(StandardScaler(), SVC(C=SVM_C)),
            "Naive Bayes": make_pipeline(StandardScaler(), GaussianNB())}


def treinar_e_avaliar(modelo, X, rotulos, indices_treino, indices_teste):
    """Treina o modelo no treino e mede o desempenho no teste.

    Retorna um dicionário com o modelo treinado, as classes previstas no
    teste, a acurácia, o relatório por classe e as médias (macro) de
    precisão, revocação e F1.
    """
    modelo.fit(X[indices_treino], rotulos[indices_treino])
    previsto = modelo.predict(X[indices_teste])
    real = rotulos[indices_teste]
    relatorio = classification_report(real, previsto, target_names=CLASSES,
                                      digits=3, zero_division=0)
    medias = classification_report(real, previsto, target_names=CLASSES,
                                   zero_division=0, output_dict=True)["macro avg"]
    return {"modelo": modelo, "previsto": previsto, "real": real,
            "acuracia": accuracy_score(real, previsto),
            "precisao": medias["precision"], "revocacao": medias["recall"],
            "f1": medias["f1-score"], "relatorio": relatorio}


def treinar_classificadores(descritores, rotulos, indices_treino, indices_teste):
    """Treina e avalia as combinações de descritor e classificador.

    Retorna {(descritor, classificador): resultado de treinar_e_avaliar}.
    """
    resultados = {}
    for nome_descritor, X in descritores.items():
        for nome_classificador, modelo in criar_classificadores().items():
            resultados[(nome_descritor, nome_classificador)] = treinar_e_avaliar(
                modelo, X, rotulos, indices_treino, indices_teste)
    return resultados


def escolher_combinacao(resultados):
    """Combinação de maior acurácia no teste; no empate, a de maior F1 e,
    persistindo o empate, a primeira na ordem em que foram treinadas."""
    return max(resultados, key=lambda c: (resultados[c]["acuracia"], resultados[c]["f1"]))


def salvar_resultados_classificacao(resultados):
    """Mostra o resumo, grava o relatório por classe e as matrizes de confusão."""
    os.makedirs(PASTA_RESULTADOS, exist_ok=True)
    linhas = [f"{'Combinação':<22}{'Acurácia':>10}{'Precisão':>10}{'Revocação':>11}{'F1':>8}"]
    detalhes = []
    for (descritor, classificador), r in resultados.items():
        nome = f"{descritor} + {classificador}"
        linhas.append(f"{nome:<22}{r['acuracia']:>10.4f}{r['precisao']:>10.4f}"
                      f"{r['revocacao']:>11.4f}{r['f1']:>8.4f}")
        detalhes.append(f"\n===== {nome} =====\n{r['relatorio']}")
    resumo = "\n".join(linhas)
    print(resumo)
    with open(os.path.join(PASTA_RESULTADOS, "06_metricas_classificacao.txt"), "w",
              encoding="utf-8") as arquivo:
        arquivo.write(resumo + "\n" + "".join(detalhes))

    # uma matriz de confusão por combinação, todas na mesma figura
    figura, eixos = plt.subplots(2, 2, figsize=(9, 8))
    for eixo, ((descritor, classificador), r) in zip(eixos.ravel(), resultados.items()):
        matriz = ConfusionMatrixDisplay.from_predictions(
            r["real"], r["previsto"], display_labels=CLASSES, cmap="Blues",
            colorbar=False, ax=eixo)
        eixo.set_title(f"{descritor} + {classificador} "
                       f"(acurácia {100 * r['acuracia']:.1f}%)")
        eixo.set_xlabel("Classe prevista")
        eixo.set_ylabel("Classe real")
        print(f"  matriz de confusão, {descritor} + {classificador} "
              f"(linhas = real, colunas = previsto):")
        for linha in matriz.confusion_matrix:
            print("    " + " ".join(f"{valor:4d}" for valor in linha))
    figura.tight_layout()
    plt.savefig(os.path.join(PASTA_RESULTADOS, "06_matrizes_confusao.png"),
                dpi=150, bbox_inches="tight")
    plt.close(figura)


# ----------------------------- Etapa 7: gráfico ------------------------------
def grafico_acuracia(resultados, nome_arquivo="07_acuracia_combinacoes.png",
                     titulo="Acurácia no teste por combinação de descritor e classificador"):
    """Gráfico de barras da acurácia (%) de cada combinação, com o valor na barra."""
    nomes = [f"{descritor} +\n{classificador}" for descritor, classificador in resultados]
    acuracias = [100 * r["acuracia"] for r in resultados.values()]

    plt.figure(figsize=(7, 4.5))
    barras = plt.bar(nomes, acuracias, color="#2F6DB5")
    plt.bar_label(barras, fmt="%.1f%%")
    plt.ylim(0, 110)
    plt.xlabel("Descritor + classificador")
    plt.ylabel("Acurácia no teste (%)")
    plt.title(titulo)
    os.makedirs(PASTA_RESULTADOS, exist_ok=True)
    plt.savefig(os.path.join(PASTA_RESULTADOS, nome_arquivo),
                dpi=150, bbox_inches="tight")
    plt.close()


# ------------------------ Etapa 8: modelo e imagem nova ----------------------
def avaliar_sem_ruido(resultados, imagens, rotulos, indices_teste, filtro):
    """Mede os modelos já treinados nas imagens de teste SEM ruído.

    Uma imagem nova chega sem o ruído artificial do experimento. Aqui as
    imagens de teste originais passam só pelo filtro, pela segmentação e
    pelos descritores, e são classificadas pelos mesmos modelos da etapa 6
    (nada é treinado). Retorna {(descritor, classificador): acurácia}.
    """
    originais = imagens[indices_teste]
    filtradas = np.array([FILTROS[filtro](imagem) for imagem in originais])
    descritores = extrair_descritores(filtradas, segmentar(filtradas))
    real = rotulos[indices_teste]
    return {(descritor, classificador):
            accuracy_score(real, r["modelo"].predict(descritores[descritor]))
            for (descritor, classificador), r in resultados.items()}


def escolher_combinacao_final(resultados, acuracia_sem_ruido):
    """Combinação entregue: a de maior acurácia no PIOR dos dois casos
    (teste com ruído + filtro e teste sem ruído + filtro). No empate, a de
    maior F1 e, persistindo, a primeira na ordem em que foram treinadas."""
    return max(resultados,
               key=lambda c: (min(resultados[c]["acuracia"], acuracia_sem_ruido[c]),
                              resultados[c]["f1"]))


def salvar_tabela_robustez(resultados, acuracia_sem_ruido):
    """Mostra e grava a acurácia de cada combinação nas duas condições."""
    linhas = [f"{'Combinação':<22}{'Com ruído + filtro':>20}{'Sem ruído + filtro':>20}"]
    for combinacao, r in resultados.items():
        linhas.append(f"{combinacao[0] + ' + ' + combinacao[1]:<22}"
                      f"{100 * r['acuracia']:>19.1f}%"
                      f"{100 * acuracia_sem_ruido[combinacao]:>19.1f}%")
    texto = "\n".join(linhas)
    print(texto)
    with open(os.path.join(PASTA_RESULTADOS, "08_tabela_robustez.txt"), "w",
              encoding="utf-8") as arquivo:
        arquivo.write(texto + "\n")


def salvar_modelo(resultados, descritor, classificador, filtro):
    """Grava em disco o classificador escolhido e o que foi decidido no treino.

    O "modelo" é o pipeline completo (normalizador já ajustado + classificador
    já treinado). Os nomes do filtro e do descritor vão junto para que a
    imagem nova passe exatamente pelas mesmas etapas.
    """
    pacote = {"modelo": resultados[(descritor, classificador)]["modelo"],
              "descritor": descritor,
              "classificador": classificador,
              "filtro": filtro,
              "classes": CLASSES,
              "tamanho": TAMANHO}
    joblib.dump(pacote, ARQUIVO_MODELO)


def classificar_imagem(caminho):
    """Devolve o nome da classe prevista para a imagem do arquivo indicado.

    Nada é treinado aqui: o modelo é lido do arquivo .joblib. A imagem passa
    pelas mesmas etapas do treino, com os mesmos parâmetros: leitura em tons
    de cinza, tamanho 200x200, filtro escolhido, segmentação, descritor e
    normalização (esta última dentro do pipeline salvo).
    """
    pacote = joblib.load(ARQUIVO_MODELO)

    imagem = cv2.imread(caminho, cv2.IMREAD_GRAYSCALE)
    if imagem is None:
        raise FileNotFoundError(f"Não foi possível ler: {caminho}")
    if (imagem.shape[1], imagem.shape[0]) != pacote["tamanho"]:
        imagem = cv2.resize(imagem, pacote["tamanho"])

    filtrada = FILTROS[pacote["filtro"]](imagem)
    if pacote["descritor"] == "Hu":
        vetor = descritor_hu(segmentar_imagem(filtrada))
    else:
        vetor = descritor_hog(filtrada)

    indice = pacote["modelo"].predict(vetor.reshape(1, -1))[0]
    return pacote["classes"][indice]


def separar_imagens_novas(caminhos_usados):
    """Copia para PASTA_EXEMPLOS uma imagem por classe que ficou FORA da
    amostra de 400 imagens (logo, fora do treino e do teste).

    Retorna a lista de (caminho da cópia, classe verdadeira).
    """
    os.makedirs(PASTA_EXEMPLOS, exist_ok=True)
    novas = []
    for nome_classe in CLASSES:
        arquivos = sorted(glob.glob(os.path.join(PASTA_BASE, nome_classe, "*.png")))
        passo = len(arquivos) // IMAGENS_POR_CLASSE
        candidato = arquivos[passo // 2]        # entre duas imagens amostradas
        if candidato in caminhos_usados:
            raise ValueError(f"{candidato} faz parte da amostra usada no treino/teste")
        destino = os.path.join(PASTA_EXEMPLOS, f"{nome_classe}.png")
        cv2.imwrite(destino, cv2.imread(candidato, cv2.IMREAD_GRAYSCALE))
        novas.append((destino, nome_classe))
    return novas


def avaliar_imagens_novas(caminhos_usados):
    """Classifica, com classificar_imagem, 100 imagens por classe que ficaram
    fora da amostra (mesma regra de separar_imagens_novas, repetida a cada
    passo). Retorna a lista de acertos por classe.
    """
    acertos = []
    for nome_classe in CLASSES:
        arquivos = sorted(glob.glob(os.path.join(PASTA_BASE, nome_classe, "*.png")))
        passo = len(arquivos) // IMAGENS_POR_CLASSE
        novas = [a for a in arquivos[passo // 2::passo][:IMAGENS_POR_CLASSE]
                 if a not in caminhos_usados]
        acertos.append(sum(classificar_imagem(a) == nome_classe for a in novas))
    return acertos


def salvar_figura_imagens_novas(previsoes):
    """Figura com cada imagem nova e as classes verdadeira e prevista."""
    figura, eixos = plt.subplots(1, len(previsoes), figsize=(3 * len(previsoes), 3.4))
    for eixo, (caminho, verdadeira, prevista) in zip(eixos, previsoes):
        eixo.imshow(cv2.imread(caminho, cv2.IMREAD_GRAYSCALE), cmap="gray")
        eixo.set_title(f"real: {verdadeira}\nprevista: {prevista}", fontsize=10)
        eixo.axis("off")
    figura.tight_layout()
    plt.savefig(os.path.join(PASTA_RESULTADOS, "08_imagens_novas.png"),
                dpi=150, bbox_inches="tight")
    plt.close(figura)


# ----------------- Etapa 9: impacto do ruído e da filtragem ------------------
def analisar_impacto(versoes, rotulos, indices_treino, indices_teste,
                     descritor, classificador):
    """Repete segmentação, descritores, treino e teste em cada versão da base.

    versoes: dicionário {nome da versão: array de imagens}. A divisão
    treino/teste é a mesma da etapa 6; a cada versão um modelo novo é
    treinado só com as imagens de treino daquela versão.
    Retorna {nome da versão: resultado de treinar_e_avaliar}.
    """
    resultados = {}
    for nome, imagens in versoes.items():
        X = extrair_descritores(imagens, segmentar(imagens))[descritor]
        modelo = criar_classificadores()[classificador]
        resultados[nome] = treinar_e_avaliar(modelo, X, rotulos,
                                             indices_treino, indices_teste)
    return resultados


def salvar_tabela_impacto(resultados, ssim_medio):
    """Mostra e grava a tabela da seção 5: SSIM da versão e métricas no teste."""
    linhas = [f"{'Versão da base':<34}{'SSIM':>8}{'Acurácia':>10}{'Precisão':>10}"
              f"{'Revocação':>11}{'F1':>8}{'Erros':>7}"]
    for nome, r in resultados.items():
        erros = int((r["previsto"] != r["real"]).sum())
        linhas.append(f"{nome:<34}{ssim_medio[nome]:>8.4f}{r['acuracia']:>10.4f}"
                      f"{r['precisao']:>10.4f}{r['revocacao']:>11.4f}{r['f1']:>8.4f}"
                      f"{erros:>7d}")
    texto = "\n".join(linhas)
    print(texto)
    with open(os.path.join(PASTA_RESULTADOS, "09_tabela_impacto.txt"), "w",
              encoding="utf-8") as arquivo:
        arquivo.write(texto + "\n")


# --------------------------------- main --------------------------------------
def main():
    print("Etapa 1 - carregando a base")
    imagens, rotulos, caminhos = carregar_base()
    print(f"  total: {imagens.shape[0]} imagens, formato {imagens.shape[1:]}, "
          f"tipo {imagens.dtype}, níveis de {imagens.min()} a {imagens.max()}")
    salvar_exemplos_base(imagens, rotulos)

    print(f"Etapa 2 - ruído gaussiano (média 0, sigma {SIGMA_RUIDO:.0f})")
    ruidosas = aplicar_ruido(imagens)
    diferenca = ruidosas.astype(np.float64) - imagens.astype(np.float64)
    print(f"  formato {ruidosas.shape}, tipo {ruidosas.dtype}, "
          f"desvio medido após o clip: {diferenca.std():.2f}")
    salvar_exemplos_ruido(imagens, ruidosas, rotulos)

    print("Etapa 3 - filtragem e métricas (referência: imagens originais)")
    filtradas = aplicar_filtros(ruidosas)
    # a linha "Sem filtro" serve só de referência; não concorre na escolha
    tabela = calcular_metricas(imagens, {"Sem filtro (ruidosa)": ruidosas, **filtradas})
    salvar_tabela_filtros(tabela)
    melhor_filtro = escolher_filtro(tabela)
    print(f"  filtro escolhido (maior SSIM médio): {melhor_filtro}")
    salvar_exemplos_filtros(imagens, ruidosas, filtradas, rotulos)
    imagens_filtradas = filtradas[melhor_filtro]     # segue para a etapa 4

    print("Etapa 4 - segmentação (Otsu + abertura/fechamento + maior contorno)")
    mascaras = segmentar(imagens_filtradas)
    for c, nome_classe in enumerate(CLASSES):
        areas = (mascaras[rotulos == c] > 0).mean(axis=(1, 2)) * 100
        print(f"  {nome_classe:<9} área do objeto: {areas.mean():5.1f}% da imagem "
              f"(mín {areas.min():.1f}%, máx {areas.max():.1f}%)")
    print(f"  máscaras vazias: {int((mascaras.max(axis=(1, 2)) == 0).sum())}")
    salvar_exemplos_mascaras(imagens_filtradas, mascaras, rotulos)

    print("Etapa 5 - descritores")
    descritores = extrair_descritores(imagens_filtradas, mascaras)
    for nome, matriz in descritores.items():
        print(f"  {nome:<4} vetor com {matriz.shape[1]} valores por imagem "
              f"(matriz {matriz.shape})")
    print("  média dos 7 momentos de Hu (escala log) por classe:")
    for c, nome_classe in enumerate(CLASSES):
        medias = descritores["Hu"][rotulos == c].mean(axis=0)
        print(f"    {nome_classe:<9}" + " ".join(f"{v:7.2f}" for v in medias))

    print("Etapa 6 - classificação (métricas no conjunto de teste, médias macro)")
    indices_treino, indices_teste = dividir_treino_teste(rotulos)
    print(f"  treino: {len(indices_treino)} imagens, teste: {len(indices_teste)} imagens, "
          f"teste por classe: {np.bincount(rotulos[indices_teste]).tolist()}")
    resultados = treinar_classificadores(descritores, rotulos,
                                         indices_treino, indices_teste)
    salvar_resultados_classificacao(resultados)
    melhor_descritor, melhor_classificador = escolher_combinacao(resultados)
    print(f"  maior acurácia no teste: {melhor_descritor} + {melhor_classificador}")

    print("Etapa 7 - gráfico de barras da acurácia")
    grafico_acuracia(resultados)
    print(f"  gravado em {os.path.join(PASTA_RESULTADOS, '07_acuracia_combinacoes.png')}")

    print("Etapa 8 - modelo salvo e classificação de imagens novas")
    print("  acurácia no teste, com e sem o ruído artificial (modelos da etapa 6):")
    acuracia_sem_ruido = avaliar_sem_ruido(resultados, imagens, rotulos,
                                           indices_teste, melhor_filtro)
    salvar_tabela_robustez(resultados, acuracia_sem_ruido)
    descritor_final, classificador_final = escolher_combinacao_final(
        resultados, acuracia_sem_ruido)
    print(f"  combinação entregue (melhor no pior caso): "
          f"{descritor_final} + {classificador_final}")
    salvar_modelo(resultados, descritor_final, classificador_final, melhor_filtro)
    print(f"  modelo gravado em {ARQUIVO_MODELO} "
          f"({melhor_filtro} -> {descritor_final} -> {classificador_final})")
    previsoes = []
    for caminho, verdadeira in separar_imagens_novas(caminhos):
        prevista = classificar_imagem(caminho)
        previsoes.append((caminho, verdadeira, prevista))
        print(f"  {caminho:<24} real: {verdadeira:<9} prevista: {prevista}")
    salvar_figura_imagens_novas(previsoes)
    acertos = avaliar_imagens_novas(caminhos)
    print(f"  {IMAGENS_POR_CLASSE} imagens novas por classe, acertos em {CLASSES}: "
          f"{acertos} (total {sum(acertos)} de {IMAGENS_POR_CLASSE * len(CLASSES)})")

    print(f"Etapa 9 - impacto do ruído e da filtragem "
          f"({descritor_final} + {classificador_final}, mesma divisão treino/teste)")
    versoes = {"(a) Original, sem ruído": imagens,
               "(b) Com ruído, sem filtragem": ruidosas,
               f"(c) Ruído + {melhor_filtro}": filtradas[melhor_filtro]}
    ssim_medio = {"(a) Original, sem ruído": 1.0,
                  "(b) Com ruído, sem filtragem": tabela["Sem filtro (ruidosa)"]["ssim"][0],
                  f"(c) Ruído + {melhor_filtro}": tabela[melhor_filtro]["ssim"][0]}
    # os outros filtros entram para responder se o maior SSIM dá a melhor classificação
    for nome in FILTROS:
        if nome != melhor_filtro:
            versoes[f"    Ruído + {nome}"] = filtradas[nome]
            ssim_medio[f"    Ruído + {nome}"] = tabela[nome]["ssim"][0]
    impacto = analisar_impacto(versoes, rotulos, indices_treino, indices_teste,
                               descritor_final, classificador_final)
    salvar_tabela_impacto(impacto, ssim_medio)


if __name__ == "__main__":
    main()