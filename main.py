from deap import base, creator, tools

import sys
import re
import numpy as np
import matplotlib
import random
import pandas as pd
import cv2 as cv
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import os
import zipfile
import functions_pi as fpi
from roifile import ImagejRoi
from cgp import CGP, Imagem, ImagemBinaria
from cgpExecutor import CGPExecutor
from cgpEvolve import CGPEvolve



operadores = {
    1: {"funcao": fpi.clahe, "entrada": [[Imagem]], "saida": Imagem, "aridade": 1},
    2: {"funcao": fpi.otsu, "entrada": [[Imagem]], "saida": ImagemBinaria, "aridade": 1},
    3: {"funcao": fpi.multiotsu, "entrada": [[Imagem, ImagemBinaria]], "saida": Imagem, "aridade": 1},
    4: {"funcao": fpi.nick, "entrada": [[Imagem]], "saida": ImagemBinaria, "aridade": 1},
    5: {"funcao": fpi.sauvola, "entrada": [[Imagem]], "saida": ImagemBinaria, "aridade": 1},
    6: {"funcao": fpi.open_morphology, "entrada": [[Imagem,ImagemBinaria]],"saida": "idem", "aridade": 1},
    7: {"funcao": fpi.close_morphology, "entrada": [[Imagem,ImagemBinaria]], "saida": "idem", "aridade": 1},
    8: {"funcao": fpi.square_root, "entrada": [[Imagem]], "saida": Imagem, "aridade": 1},
    9: {"funcao": fpi.square, "entrada": [[Imagem]], "saida": Imagem, "aridade": 1},
    10: {"funcao": fpi.f_exp, "entrada": [[Imagem]], "saida": Imagem, "aridade": 1},
    11: {"funcao": fpi.f_log, "entrada": [[Imagem]], "saida": Imagem, "aridade": 1},
    12: {"funcao": fpi.median_blur, "entrada": [[Imagem]], "saida": Imagem, "aridade": 1},
    13: {"funcao": fpi.gaussian_blur, "entrada": [[Imagem]], "saida": Imagem, "aridade": 1},
    14: {"funcao": fpi.laplacian, "entrada": [[Imagem]], "saida": Imagem, "aridade": 1},
    15: {"funcao": fpi.sobel, "entrada": [[Imagem]], "saida": Imagem, "aridade": 1},
    16: {"funcao": fpi.erode, "entrada": [[Imagem,ImagemBinaria]], "saida": "idem", "aridade": 1},
    17: {"funcao": fpi.dilate, "entrada": [[Imagem, ImagemBinaria]], "saida": "idem", "aridade": 1},
    18: {"funcao": fpi.normalize, "entrada": [[Imagem]], "saida": Imagem, "aridade": 1},
    19: {"funcao": fpi.f_invert, "entrada": [[Imagem, ImagemBinaria]], "saida": "idem", "aridade": 1},
    20: {"funcao": fpi.bilateral_filter, "entrada": [[Imagem]], "saida": Imagem, "aridade": 1},
    21: {"funcao": fpi.morph_gradient, "entrada": [[Imagem, ImagemBinaria]], "saida": "idem", "aridade": 1},
    22: {"funcao": fpi.f_sharpen, "entrada": [[Imagem]], "saida": Imagem, "aridade": 1},
    23: {"funcao": fpi.TSMO, "entrada": [[Imagem]], "saida": ImagemBinaria, "aridade": 1},
    24: {"funcao": fpi.const_add, "entrada": [[Imagem]], "saida": Imagem, "aridade": 1},
    25: {"funcao": fpi.const_sub, "entrada": [[Imagem]], "saida": Imagem, "aridade": 1},
    26: {"funcao": fpi.const_mul, "entrada": [[Imagem]], "saida": Imagem, "aridade": 1},
    27: {"funcao": fpi.const_div, "entrada": [[Imagem]], "saida": Imagem, "aridade": 1},
    28: {"funcao": fpi.increment, "entrada": [[Imagem]], "saida": Imagem, "aridade": 1},
    29: {"funcao": fpi.decrement, "entrada": [[Imagem]], "saida": Imagem, "aridade": 1},
    30: {"funcao": fpi.add_img, "entrada": [[Imagem, ImagemBinaria], [Imagem, ImagemBinaria]], "saida": "idem", "aridade": 2},
    31: {"funcao": fpi.sub_img, "entrada": [[Imagem, ImagemBinaria], [Imagem, ImagemBinaria]], "saida": "idem", "aridade": 2},
    32: {"funcao": fpi.mul_img, "entrada": [[Imagem, ImagemBinaria], [Imagem, ImagemBinaria]], "saida": "idem", "aridade": 2},
    33: {"funcao": fpi.div_img, "entrada": [[Imagem, ImagemBinaria], [Imagem, ImagemBinaria]], "saida": "idem", "aridade": 2},
    34: {"funcao": fpi.abs_diff_img, "entrada": [[Imagem, ImagemBinaria], [Imagem, ImagemBinaria]], "saida": "idem", "aridade": 2},
    35: {"funcao": fpi.mean_img, "entrada": [[Imagem, ImagemBinaria], [Imagem, ImagemBinaria]], "saida": "idem", "aridade": 2},
    36: {"funcao": fpi.min_img, "entrada": [[Imagem, ImagemBinaria], [Imagem, ImagemBinaria]], "saida": "idem", "aridade": 2},
    37: {"funcao": fpi.max_img, "entrada": [[Imagem, ImagemBinaria], [Imagem, ImagemBinaria]], "saida": "idem", "aridade": 2},
    38: {"funcao": fpi.f_bitwise_or, "entrada": [[Imagem, ImagemBinaria], [Imagem, ImagemBinaria]], "saida":"idem", "aridade": 2},
    39: {"funcao": fpi.f_bitwise_and, "entrada": [[Imagem, ImagemBinaria], [Imagem, ImagemBinaria]], "saida":"idem", "aridade": 2},
    40: {"funcao": fpi.f_bitwise_and_mask, "entrada": [[Imagem, ImagemBinaria], [Imagem, ImagemBinaria]], "saida":"idem", "aridade": 2},
    41: {"funcao": fpi.f_bitwise_xor, "entrada": [[Imagem, ImagemBinaria], [Imagem, ImagemBinaria]], "saida":"idem", "aridade": 2},
    42: {"funcao": fpi.f_sobel, "entrada": [[Imagem, ImagemBinaria]], "saida":"idem", "aridade": 1}
} 

def avaliar_imagem(imgs, gts, n_geracoes, n_lambda, nos, levels_back, nos_por_camada, n_saidas, tag):
    cgp = CGP(6, operadores, nos, n_saidas, levels_back, nos_por_camada)
    executor = CGPExecutor(cgp)
    evolve = CGPEvolve(cgp, executor, imgs, gts)
 
    if not hasattr(creator, "FitnessMax"):
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "Individuo"):
        creator.create("Individuo", list, fitness=creator.FitnessMax)
 
    toolbox = base.Toolbox()
    toolbox.register("individual", tools.initIterate, creator.Individuo, cgp.gera_genoma)
    toolbox.register("mutate", evolve.mutacao)
    toolbox.register("evaluate", evolve.fitness_medio) 

    pai = toolbox.individual()
    print(cgp.genoma)
    pai.fitness.values = toolbox.evaluate(pai)
 
    hist_pai, hist_lambda, hist_stats = [], [], []
 
    for geracao in range(1, n_geracoes + 1):
        filhos, melhores = [], []
 
        for _ in range(n_lambda):
            filho, = toolbox.mutate(pai)
            filho.fitness.values = toolbox.evaluate(filho)
            filhos.append(filho)
            if filho.fitness.values[0] > pai.fitness.values[0]:
                melhores.append(filho)
 
        neutros = [f for f in filhos if f.fitness.values[0] == pai.fitness.values[0]]
 
        if melhores:
            pai = random.choice(melhores)
        elif neutros:
            pai = random.choice(neutros)
 
        fitness_filhos = [float(f.fitness.values[0]) for f in filhos]
        hist_pai.append(float(pai.fitness.values[0]))
        hist_lambda.append(fitness_filhos)
        hist_stats.append({
            k: (v.item() if isinstance(v, np.generic) else v)
            for k, v in evolve.stats.items()
        })
 
        print(f"Geração {geracao}: pai={hist_pai[-1]},  filhos={tuple(fitness_filhos)}")
 
    psnr_por_imagem = evolve.avaliar(pai)
 
    cgp.genoma = pai
    cgp.exibir_grafo(cgp, cgp.genoma, f"{tag}_melhor_grafo.png")
    nos_ativos = sorted(
        no for no in executor.nos_ativos()
        if cgp.n_entradas <= no < cgp.n_entradas + cgp.n_nos
    )
    funcoes_ativas = [
        {"no": no, "operador_id": pai[no][0], "funcao": operadores[pai[no][0]]["funcao"].__name__}
        for no in nos_ativos
    ]
    genoma = [list(g) if isinstance(g, (list, tuple)) else g for g in pai]
 
    return float(pai.fitness.values[0]), psnr_por_imagem, genoma, nos_ativos, funcoes_ativas, hist_pai, hist_lambda, hist_stats

def main():
    if len(sys.argv) < 8:
        print(
            "Uso: python main.py <iteracoes> <geracoes> <lambda> "
            "<nos> <levels_back> <nos_por_camada> <dataset>"
        )
        sys.exit(1)

    args = sys.argv[1:]
    iteracoes = int(args[0])
    geracoes = int(args[1])
    arglambda = int(args[2])
    nos = int(args[3])
    levels_back = int(args[4])
    nos_por_camada = int(args[5])
    dataset_name = str(args[6])
    #imgs, gts, ids = listar_pares(args[6], args[7])
    imgs, masks, test, mtest, n_labels = load_dataset(dataset_name)
    if not imgs:
        print("Nenhum par de imagens correspondente foi encontrado.")
        sys.exit(1)
 
    #print(f"{len(imgs)} imagens na pipeline única: {ids}")
    arquivo_resultado = "pipeline_unica_result.txt"
    fitness_iteracoes = []
 
    for i in range(iteracoes):
        print(f"\nIteração {i + 1}/{iteracoes}")
        (f, ious, genoma, nos_ativos, funcoes, hp, hl, hs) = avaliar_imagem(
            imgs, masks, geracoes, arglambda, nos, levels_back, nos_por_camada, n_labels,
            tag=f"pipeline_unica_it{i + 1}"
        )
        fitness_iteracoes.append(f)
 
        with open(arquivo_resultado, "a", encoding="utf-8") as arq:
            arq.write(f"iteracao: {i + 1}\n")
            arq.write(f"geracoes: {geracoes}\nlambda: {arglambda}\nnos: {nos}\n")
            arq.write(f"masks: {masks!r}\n")
            #arq.write(f"imagens: {ids!r}\n")
            arq.write(f"fitness_final (media IOU/imagens): {f}\n")
            arq.write(f"iou_por_imagem: {ious!r}\n")
            arq.write(f"historico_pais: {hp!r}\n")
            arq.write(f"historico_lambda: {hl!r}\n")
            arq.write(f"historico_stats: {hs!r}\n")
            arq.write(f"genoma_melhor_pai: {genoma!r}\n")
            arq.write(f"nos_ativos_melhor_pai: {nos_ativos!r}\n")
            arq.write(f"funcoes_nos_ativos: {funcoes!r}\n\n")
        # corrigir o formato como salva, a partir das métricas interessantes para análise.
        print(f"Fitness (média IOU): {f}")
        #print(f"IOU por imagem: {dict(zip(ids, ious))}")
        print(f"Funções ativas: {funcoes}")
 
    with open(arquivo_resultado, "a", encoding="utf-8") as arq:
        arq.write(f"fitness_medio_iteracoes: {sum(fitness_iteracoes)/len(fitness_iteracoes)!r}\n")
        arq.write(f"fitness_por_iteracao: {fitness_iteracoes!r}\n\n")
 
def load_input(image, isTest=False):
    scale = 0.1 if isTest else 0.1
    in_original = cv.imread(image)
    i_o_size = in_original.shape
    in_original_hsv = cv.resize(cv.cvtColor(in_original, cv.COLOR_BGR2HSV), (0, 0), fx=scale, fy=scale)
    in_original = cv.resize(in_original, (0, 0), fx=scale, fy=scale)
    new_image_in = [in_original[:,:, i] for i in range(3)]
    new_image_in_hsv = [in_original_hsv[:,:, i] for i in range(3)]
    return new_image_in + new_image_in_hsv, i_o_size

def load_polygons_from_roi(roi):
    rois = ImagejRoi.fromfile(roi)
    if type(rois) == ImagejRoi:
        return [rois.coordinates()]
    else:
        return [roi.coordinates() for roi in rois]

def fill_polygons_as_labels(mask, polygons):
    for i, polygon in enumerate(polygons):
        cv.fillPoly(mask, pts=np.int32([polygon]), color=i + 1)
    return mask
   
def load_mask(roi, size, output_size=None, isTest=False):
    scale = 0.1 if isTest else 0.1

    altura, largura = size[:2]
    mask = np.zeros((altura, largura), dtype=np.uint8)

    if roi.endswith('.roi'):
        polygons = load_polygons_from_roi(roi)
        fill_polygons_as_labels(mask, polygons)

    elif roi.endswith('.zip'):
        with zipfile.ZipFile(roi) as arquivo_zip:
            pasta = roi[:-4]
            arquivo_zip.extractall(pasta)

        for f in os.listdir(pasta):
            if f.lower().endswith('.roi'):
                polygons = load_polygons_from_roi(
                    os.path.join(pasta, f)
                )
                fill_polygons_as_labels(mask, polygons)

    elif roi.endswith('.png'):
        mask = cv.imread(roi, cv.IMREAD_GRAYSCALE)

        if mask is None:
            raise ValueError(f"Não foi possível carregar a máscara: {roi}")

        if mask.shape != (altura, largura):
            mask = cv.resize(mask, (largura, altura),
                             interpolation=cv.INTER_NEAREST)

    else:
        raise ValueError(f"Formato de máscara não suportado: {roi}")

    if mask.max() <= 1:
        mask = mask * 255

    mask = mask.astype(np.uint8)

    altura_reduzida = max(1, int(altura * scale))
    largura_reduzida = max(1, int(largura * scale))

    if output_size is None:
        output_size = (altura_reduzida, largura_reduzida)

    mask = cv.resize(mask, (output_size[1], output_size[0]), interpolation=cv.INTER_NEAREST)

    return mask

def load_dataset(dataset, isTest=False):
    df = pd.read_csv(f"datasets/{dataset}/dataset.csv", sep=";")

    img_train = [load_input(f"datasets/{dataset}/{v}") for v in df[df.set=="training"].input.to_list()]
    sizes = [img[1] for img in img_train]
    imgs = [img[0] for img in img_train]
    labels = [c for c in df.columns if re.fullmatch(r'label\d*', c.strip(), re.IGNORECASE)]
    masks_train = [load_mask(f"datasets/{dataset}/{v}", sizes[i], output_size=imgs[i][0].shape) for i, v in enumerate(df[df.set=="training"]["label"].to_list())]

    img_test = [load_input(f"datasets/{dataset}/{v}") for v in df[df.set=="testing"].input.to_list()]
    sizes_test = [img[1] for img in img_test]
    imgs_test = [img[0] for img in img_test]
    masks_test = [load_mask(f"datasets/{dataset}/{v}", sizes_test[i], output_size=imgs_test[i][0].shape, isTest=True) for i, v in enumerate(df[df.set=="testing"]["label"].to_list())]
    return imgs, masks_train, imgs_test, masks_test, len(labels)

if __name__ == "__main__":
    main()
 

#leitura: para a mesma imagem, correspondencia de x labels
