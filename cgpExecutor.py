import cv2 as cv
import numpy as np


class CGPExecutor:
    def __init__(self, cgp):
        self.cgp = cgp

    def nos_ativos(self):
        nodes_enabled = set()

        to_verify = []
        for i in range(self.cgp.n_saidas):
            to_verify.append(self.cgp.genoma[-(i+1)][1])

        while to_verify:
            node_id = to_verify.pop()
            if node_id in nodes_enabled:
                continue

            nodes_enabled.add(node_id)
            if node_id < self.cgp.n_entradas:
                continue

            gene = self.cgp.genoma[node_id]
            conexoes = gene[1]
            to_verify.extend(conexoes)
        return nodes_enabled

    def view_structure(self, genoma):
        self.cgp.genoma = genoma
        nodes_enabled = self.nos_ativos()

        for i in range(self.cgp.n_entradas, self.cgp.n_entradas + self.cgp.n_nos):
            if i not in nodes_enabled:
                continue

            gene = genoma[i]
            operador_id = gene[0]
            conexoes = gene[1]

            print(f"Nó {i}: Operador {operador_id}, Conexões {conexoes}")
            print(f"Função: {self.cgp.funcoes[operador_id]['funcao'].__name__}")

        print(f"Saídas: {genoma[-self.cgp.n_saidas:]}")

    """def executar(self, arquivo): #grafo
        OUTPUTS = {}

        OUTPUTS[0] = cv.imread(arquivo, cv.IMREAD_GRAYSCALE).astype("uint8")
        nodes_ativos = self.nos_ativos()

        for no in range(self.cgp.n_entradas,self.cgp.n_entradas+self.cgp.n_nos):
            if (no < self.cgp.n_entradas) or (no not in nodes_ativos):
                continue

            gene = self.cgp.genoma[no]
            operador_id = gene[0]
            
            funcao = self.cgp.funcoes[operador_id]["funcao"]
            conexao = gene[1]
            entrada = OUTPUTS[conexao]
            OUTPUTS[no] = funcao(entrada)

        return OUTPUTS"""

        # regressão simbolica, RMSE, ACCURACIA, SSIM, es cma, evolutionary search, dataset de segmentação


    def visualizar_arrays(self, outputs):
        imagens = []

        # Entradas
        for i in range(1):
            img = outputs[i]
            img = cv.normalize(img, None, 0, 255, cv.NORM_MINMAX)
            img = img.astype("uint8")

            if len(img.shape) == 2:
                img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)

            cv.putText(
                img, f"Input[{i}]",
                (10, 25),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )

            imagens.append(img)

        # Outputs dos nós ativos e saídas finais
        indices = sorted(
            no for no in outputs
            if no >= self.cgp.n_entradas
        )

        for i in indices:
            img = outputs[i]

            if img.dtype != "uint8":
                img = cv.normalize(img, None, 0, 255, cv.NORM_MINMAX)
                img = img.astype("uint8")

            if len(img.shape) == 2:
                img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)

            img = img.copy()

            cv.putText(
                img, f"Output[{i}]",
                (10, 25),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 255), 2
            )

            imagens.append(img)

        if not imagens:
            return

        # Redimensionar para uma grade uniforme
        altura, largura = 120, 150

        miniaturas = [
            cv.resize(img, (largura, altura))
            for img in imagens
        ]

        colunas = 4
        linhas = (len(miniaturas) + colunas - 1) // colunas

        grade = []

        for linha in range(linhas):
            inicio = linha * colunas
            fim = inicio + colunas

            bloco = miniaturas[inicio:fim]

            while len(bloco) < colunas:
                bloco.append(
                    255 * np.ones((altura, largura, 3), dtype=np.uint8)
                )

            grade.append(cv.hconcat(bloco))

        painel = cv.vconcat(grade)

        cv.imshow("CGP - Entradas e Outputs", painel)
        cv.waitKey(5)
        
    def executar_array(self, imagem, nos_ativos=None):
        if nos_ativos is None:
            nos_ativos = self.nos_ativos()

        if len(imagem) != self.cgp.n_entradas:
            raise ValueError(f"Esperadas {self.cgp.n_entradas} entradas, "f"mas foram recebidas {len(imagem)}.")

        OUTPUTS = {i: imagem[i] for i in range(self.cgp.n_entradas)}
        #self.visualizar_arrays(OUTPUTS)

        for no in range(self.cgp.n_entradas, self.cgp.n_entradas + self.cgp.n_nos):
            if no not in nos_ativos:
                continue

            op, conexoes = self.cgp.genoma[no]
            funcao = self.cgp.funcoes[op]["funcao"]
            entradas = [OUTPUTS[conexao] for conexao in conexoes]

            OUTPUTS[no] = funcao(*entradas)
            #self.visualizar_arrays(OUTPUTS)

        return OUTPUTS