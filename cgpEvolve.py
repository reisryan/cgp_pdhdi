import numpy as np
import cv2 as cv
from cgp import CGP
from cgpExecutor import CGPExecutor


class CGPEvolve:
    def __init__(self, cgp, executor, inputs, outputs):
        self.cgp = cgp
        self.executor = executor
        self.stats = {"nos_ativos":0, "tentativas":0, "descartadas":0, "validas":0, "mut_no":0, "mut_aresta":0, "mut_saida":0, "mut_ativa":0, "mut_inativa":0}
        assert len(inputs) == len(outputs), "quantidade de imagens e saidas deve ser igual"

        self.pares = []
        for inp, outp in zip(inputs, outputs):
            img = cv.imread(inp, cv.IMREAD_GRAYSCALE)
            gt = cv.imread(outp, cv.IMREAD_GRAYSCALE)
            if img.shape != gt.shape:
                raise ValueError(f"Imagem de entrada {inp} e ground truth {outp} devem ter o mesmo tamanho")
            if img is None or gt is None:
                raise ValueError(f"Erro ao ler as imagens {inp} ou {outp}")
            self.pares.append((inp, img.astype(np.uint8), gt.astype(np.uint8)))
    
    def erro(self, target, resultado):
        if resultado.shape != target.shape:
            return 0.0
        value = np.mean((target.astype(np.float64) - resultado.astype(np.float64)) ** 2)  # MSE
        value = max(value, 1e-10)  
        return float(10 * np.log10((255**2) / value))  # PSNR

    def fitness_individuo(self,outputs,target,individuo):
        erros = []
        for n in range(self.cgp.n_entradas, self.cgp.n_saidas + 1):
            saida = individuo[-n][1]
            erros.append(self.erro(target,outputs[saida]))
        return erros[0] if len(erros) == 1 else np.mean(erros)

    def avaliar(self,individuo):
        self.cgp.genoma = individuo

        if not self.cgp.verificacao_tipos(individuo):
            return (-float("inf"),)

        nos_ativos = self.executor.nos_ativos()
        erros = []
        for _, img, gt in self.pares:
            OUTPUTS = self.executor.executar_array(img, nos_ativos)
            erros.append(self.fitness_individuo(OUTPUTS, gt, individuo))
        return erros
    
    def fitness_medio(self, individuo):
        erros = self.avaliar(individuo)
        fitness = np.mean(erros)
        return (fitness,)

    
    def mutacao(self, individuo):
        mutate_active_node = False
        filho = type(individuo)(
            [
                [gene[0], gene[1].copy()] if isinstance(gene[1], list)
                else gene.copy()
                for gene in individuo
            ]
        )
        cgp_filho = CGP(
            self.cgp.n_entradas,
            self.cgp.funcoes,
            self.cgp.n_nos,
            self.cgp.n_saidas,
            self.cgp.levels_back,
            self.cgp.nos_por_camada
        )

        cgp_filho.genoma = filho
        fe = CGPExecutor(cgp_filho)

        tentativas = 0
        max_tentativas = 1000

        while not mutate_active_node and tentativas < max_tentativas:
            tentativas += 1
            self.stats["tentativas"] += 1

            nos_ativos = fe.nos_ativos()
            self.stats["nos_ativos"] = len(nos_ativos)

            genoma_anterior = [
                [gene[0], gene[1].copy()] if isinstance(gene[1], list)
                else gene.copy()
                for gene in filho
            ]

            rnd = np.random.random()
            # =====================================================
            # 1. MUTAÇÃO DOS NÓS: ALTERAÇÃO DA FUNÇÃO
            # =====================================================
            if rnd < 1/3:
                self.stats["mut_no"] += 1

                no = np.random.randint(
                    cgp_filho.n_entradas,
                    cgp_filho.n_entradas + cgp_filho.n_nos
                )

                operador_atual = filho[no][0]
                conexoes_atuais = filho[no][1].copy()

                operadores_validos = []

                for operador_id in cgp_filho.funcoes:
                    if operador_id == operador_atual:
                        continue
                    aridade_nova = cgp_filho.funcoes[operador_id]["aridade"]
                    conexoes_validas = cgp_filho.conexoes_validas(filho, operador_id, no)
                    if not conexoes_validas or not all(conexoes_validas):
                        continue

                    quantidade_preservada = min(len(conexoes_atuais), aridade_nova)
                    compativeis = all(conexoes_atuais[i] in conexoes_validas[i]
                    for i in range(quantidade_preservada))

                    if not compativeis:
                        continue

                    novas_posicoes_validas = True
                    for i in range(len(conexoes_atuais), aridade_nova):
                        entradas_validas = [
                            n for n in conexoes_validas[i]
                            if n < cgp_filho.n_entradas
                        ]

                        if not entradas_validas:
                            novas_posicoes_validas = False
                            break

                    if novas_posicoes_validas:
                        operadores_validos.append(operador_id)

                if operadores_validos:
                    operador_novo = int(
                        np.random.choice(operadores_validos)
                    )
                    aridade_nova = cgp_filho.funcoes[operador_novo]["aridade"]
                    conexoes_validas = cgp_filho.conexoes_validas(
                        filho, operador_novo, no
                    )

                    # Preserva as conexões antigas
                    novas_conexoes = conexoes_atuais[:aridade_nova]

                    # Completa com nós de entrada, se necessário
                    while len(novas_conexoes) < aridade_nova:
                        i = len(novas_conexoes)
                        entradas_validas = [
                            n for n in conexoes_validas[i]
                            if n < cgp_filho.n_entradas
                        ]

                        conexao = int(np.random.choice(entradas_validas))
                        novas_conexoes.append(conexao)

                    filho[no] = [operador_novo, novas_conexoes]

                    mutate_active_node = no in nos_ativos

            # =====================================================
            # 2. MUTAÇÃO DAS ARESTAS: ALTERAÇÃO DE UMA CONEXÃO
            # =====================================================
            elif rnd < 2/3:
                self.stats["mut_aresta"] += 1
                no = np.random.randint(
                    cgp_filho.n_entradas,
                    cgp_filho.n_entradas + cgp_filho.n_nos
                )

                operador_id = filho[no][0]
                aridade = cgp_filho.funcoes[operador_id]["aridade"]
                conexoes_validas = cgp_filho.conexoes_validas(
                    filho, operador_id, no
                )

                i = np.random.randint(0, aridade)

                candidatos = conexoes_validas[i].copy()
                conexao_atual = filho[no][1][i]
                if conexao_atual in candidatos:
                    candidatos.remove(conexao_atual)

                if candidatos:
                    conexao_nova = int(np.random.choice(candidatos))
                    filho[no][1][i] = conexao_nova
                    mutate_active_node = no in nos_ativos

            # =====================================================
            # 3. MUTAÇÃO DAS SAÍDAS
            # =====================================================
            else:
                self.stats["mut_saida"] += 1

                indice = np.random.randint(
                    cgp_filho.n_entradas + cgp_filho.n_nos,
                    cgp_filho.n_entradas + cgp_filho.n_nos + cgp_filho.n_saidas
                )

                no_atual = filho[indice][1]
                candidatos = [
                    n for n in range(
                        cgp_filho.n_entradas,
                        cgp_filho.n_entradas + cgp_filho.n_nos
                    )
                    if n != no_atual
                ]

                if candidatos:
                    no_novo = int(np.random.choice(candidatos))
                    filho[indice][1] = no_novo
                    mutate_active_node = True

            # =====================================================
            # 4. VALIDAÇÃO
            # =====================================================
            if cgp_filho.verificacao_tipos(filho):
                self.stats["validas"] += 1

                if mutate_active_node:
                    self.stats["mut_ativa"] += 1
                    self.stats["nos_ativos"] = len(fe.nos_ativos())
                    return filho,

                else:
                    self.stats["mut_inativa"] += 1

            else:
                # Restaura o estado anterior à tentativa
                filho[:] = genoma_anterior
                self.stats["descartadas"] += 1
                mutate_active_node = False

        self.stats["nos_ativos"] = len(fe.nos_ativos())
        return filho,
