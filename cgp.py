import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import functions_pi as fpi
import math
from itertools import product
from cgpExecutor import CGPExecutor

class Imagem:
    pass

class ImagemBinaria:
    pass

class CGP:
    def __init__(self, n_entradas, funcoes, n_nos, n_saidas, levels_back=1, nos_por_camada=3):
        self.n_entradas = n_entradas
        self.funcoes = funcoes
        self.n_funcoes = len(funcoes)
        self.n_nos = n_nos
        self.n_saidas = n_saidas

        self.levels_back = levels_back
        self.nos_por_camada = nos_por_camada
        self.n_camadas = math.ceil((self.n_nos) / self.nos_por_camada)

        self.genoma = None
        self.tam_genoma = self.n_nos * 2 + self.n_saidas

    def camada_do_no(self, no):
        return (no - self.n_entradas) // self.nos_por_camada

    def tipo_saida_no(self, individuo, no):
        if no < self.n_entradas:
            return Imagem

        operador_id, conexoes = individuo[no]
        operador = self.funcoes[operador_id]

        tipos_entradas = [self.tipo_saida_no(individuo, conexao) for conexao in conexoes]
        tipo_saida = operador["saida"]

        if tipo_saida != "idem":
            return tipo_saida
        if not tipos_entradas:
            return None
        if all(tipo == tipos_entradas[0] for tipo in tipos_entradas):
            return tipos_entradas[0]

        return None

    def verificacao_tipos(self, individuo):
        for no in range(self.n_entradas, self.n_entradas + self.n_nos):
            operador_id, conexoes = individuo[no]
            operador = self.funcoes[operador_id]
            aridade = operador["aridade"]

            if len(conexoes) != aridade:
                return False
            
            tipos_aceitos = operador["entrada"]
            if len(tipos_aceitos) != aridade:
                return False
            
            tipos_reais = []
            for i, conexao in enumerate(conexoes):
                if conexao >= no or conexao < 0:
                    return False

                tipo_origem = self.tipo_saida_no(individuo, conexao)

                if tipo_origem not in tipos_aceitos[i]:
                    return False

                tipos_reais.append(tipo_origem)

            # Verifica se a regra de saída é válida.
            tipo_saida = operador["saida"]

            if tipo_saida == "idem":
                if not all(tipo == tipos_reais[0] for tipo in tipos_reais):
                    return False

        return True

    def conexoes_validas(self, individuo, operador, no):
        definicao = self.funcoes[operador]
        entradas = definicao["entrada"]

        candidatos_por_entrada = []
        camada_atual = self.camada_do_no(no)
        primeira_camada = max(0, camada_atual - self.levels_back)
        ultima_camada = camada_atual - 1

        for tipos_aceitos in entradas:
            candidatos = []
            for i in range(self.n_entradas):
                tipo = self.tipo_saida_no(individuo, i)
                if tipo in tipos_aceitos:
                    candidatos.append(i)

            for i in range(self.n_entradas, no):
                camada_i = self.camada_do_no(i)

                if not (primeira_camada <= camada_i <= ultima_camada):
                    continue
                tipo = self.tipo_saida_no(individuo, i)
                if tipo in tipos_aceitos:
                    candidatos.append(i)
            if not candidatos:
                return []
            candidatos_por_entrada.append(candidatos)

        return candidatos_por_entrada

    def gera_genoma(self):
        individuo = []

        for i in range(self.n_entradas):
            individuo.append([i, i])

        for no in range(self.n_entradas, self.n_entradas + self.n_nos):
            operadores_validos = [
                op for op in self.funcoes
                if self.conexoes_validas(individuo, op, no)
            ]
            if not operadores_validos:
                raise ValueError(f"Nenhum operador válido para o nó {no}")

            operador = int(np.random.choice(operadores_validos))
            candidatos = self.conexoes_validas(individuo, operador, no)  # linha que faltava

            conexoes = []
            for opcoes in candidatos:
                if self.funcoes[operador]["saida"] == "idem" and conexoes:
                    tipo = self.tipo_saida_no(individuo, conexoes[0])
                    opcoes = [c for c in opcoes if self.tipo_saida_no(individuo, c) == tipo]
                conexoes.append(int(np.random.choice(opcoes)))

            individuo.append([operador, conexoes])

        for _ in range(self.n_saidas):
            saida = int(np.random.randint(self.n_entradas, self.n_entradas + self.n_nos))
            individuo.append(["out", saida])

        self.genoma = individuo
        return self.genoma


    def profundidades(self, individuo):
        prof = {i: 0 for i in range(self.n_entradas)}

        for no in range(self.n_entradas, self.n_entradas + self.n_nos):
            _, conexoes = individuo[no]

            prof[no] = max(prof[conexao] for conexao in conexoes) + 1

        return prof


    def construcao_grafo(self, individuo):
            grafo = nx.DiGraph()
            for i in range(self.n_entradas):
                grafo.add_node(i, operador="input", tipo=Imagem, categoria="input")
    
            for no in range(self.n_entradas, self.n_entradas + self.n_nos):
                operador_id, conexoes = individuo[no]
                grafo.add_node(no,operador=operador_id,tipo=self.tipo_saida_no(individuo, no),categoria="node_function")

                for conexao in conexoes:
                    grafo.add_edge(conexao, no)
    
            for j in range(self.n_entradas+self.n_nos, self.n_entradas+self.n_nos+self.n_saidas):
                _, conexao = individuo[j]
                
                grafo.add_node(j, operador="output", tipo=self.tipo_saida_no(individuo, conexao), categoria="output")
                grafo.add_edge(conexao, j)
    
            return grafo

    
    def exibir_grafo(self, cgp, individuo, salvar=None):
        grafo = self.construcao_grafo(individuo)

        cgp.genoma = individuo
        executor = CGPExecutor(cgp)
        nos_ativos = executor.nos_ativos()

        prof = self.profundidades(individuo)
        prof_max = max(prof.values())

        # --------------------------------------------------
        # ORGANIZAÇÃO DAS COLUNAS
        # --------------------------------------------------

        colunas = {}

        for no in grafo.nodes:
            categoria = grafo.nodes[no]["categoria"]

            if categoria == "input":
                colunas[no] = prof[no]

            elif categoria == "node_function":
                colunas[no] = prof[no]

            else:
                colunas[no] = prof_max + 1

        # --------------------------------------------------
        # POSICIONAMENTO DOS NÓS
        # --------------------------------------------------

        pos = {}
        ocupacao = {}
        proxima_linha = 0

        # Entradas
        for i in range(self.n_entradas):
            pos[i] = (0, 0)
            ocupacao.setdefault(0, set()).add(0)

        nos_funcao = list(
            range(
                self.n_entradas,
                self.n_entradas + self.n_nos
            )
        )

        # Nós funcionais ativos
        for no in nos_funcao:

            if no not in nos_ativos:
                continue

            coluna = colunas[no]
            predecessores = list(grafo.predecessors(no))

            if not predecessores:
                linha_desejada = proxima_linha

            else:
                linhas_predecessores = [
                    pos[pred][1]
                    for pred in predecessores
                    if pred in pos
                ]

                if linhas_predecessores:
                    linha_desejada = (
                        sum(linhas_predecessores)
                        / len(linhas_predecessores)
                    )
                else:
                    linha_desejada = proxima_linha

            linha = linha_desejada
            ocupacao.setdefault(coluna, set())

            while linha in ocupacao[coluna]:
                linha += 1

            pos[no] = (coluna, -linha)
            ocupacao[coluna].add(linha)

            proxima_linha = max(
                proxima_linha,
                linha + 1
            )

        # Nós de saída
        for no in grafo.nodes:

            if grafo.nodes[no]["categoria"] != "output":
                continue

            coluna = colunas[no]
            predecessores = list(grafo.predecessors(no))

            if predecessores:
                pred = predecessores[0]

                if pred in pos:
                    linha = pos[pred][1]
                else:
                    linha = 0

            else:
                linha = 0

            pos[no] = (coluna, linha)

        # --------------------------------------------------
        # NÓS INATIVOS
        # --------------------------------------------------

        linha_inativos = -(proxima_linha + 3)

        for no in nos_funcao:

            if no in nos_ativos:
                continue

            coluna = colunas[no]

            quantidade_inativos = sum(
                2.6
                for n in nos_funcao
                if n not in nos_ativos
                and colunas[n] == coluna
                and n < no
            )

            pos[no] = (
                coluna,
                linha_inativos - quantidade_inativos
            )

        # --------------------------------------------------
        # LABELS E CORES
        # --------------------------------------------------

        labels = {}
        cores = {}

        for no in grafo.nodes:

            categoria = grafo.nodes[no]["categoria"]

            if categoria == "input":

                labels[no] = f"N{no}"
                cores[no] = "lightblue"

            elif categoria == "node_function":

                operador_id = grafo.nodes[no]["operador"]

                nome = self.funcoes[
                    operador_id
                ]["funcao"].__name__

                labels[no] = f"N{no}\n({nome})"

                if no in nos_ativos:
                    cores[no] = "red"
                else:
                    cores[no] = "green"

            else:

                labels[no] = f"N{no}"
                cores[no] = "orange"

        # --------------------------------------------------
        # SEPARA ARESTAS ATIVAS E INATIVAS
        # --------------------------------------------------

        arestas_ativas = []
        arestas_inativas = []

        for origem, destino in grafo.edges:

            if (
                origem in nos_ativos
                and destino in nos_ativos
            ):
                arestas_ativas.append(
                    (origem, destino)
                )

            else:
                arestas_inativas.append(
                    (origem, destino)
                )

        # --------------------------------------------------
        # DESENHO
        # --------------------------------------------------

        plt.figure(figsize=(18, 12))

        # Arestas inativas primeiro
        nx.draw_networkx_edges(
            grafo,
            pos,
            edgelist=arestas_inativas,
            edge_color="gray",
            style="dashed",
            arrows=True,
            arrowsize=12,
            alpha=0.35
        )

        # Arestas ativas por cima
        nx.draw_networkx_edges(
            grafo,
            pos,
            edgelist=arestas_ativas,
            edge_color="black",
            width=2,
            arrows=True,
            arrowsize=15
        )

        # Nós
        nx.draw_networkx_nodes(
            grafo,
            pos,
            node_color=[
                cores[no]
                for no in grafo.nodes
            ],
            node_size=2000
        )

        # Labels
        nx.draw_networkx_labels(
            grafo,
            pos,
            labels=labels,
            font_size=8
        )

        # --------------------------------------------------
        # IDENTIFICAÇÃO DAS COLUNAS
        # --------------------------------------------------

        for coluna in range(1, prof_max + 1):

            plt.text(
                coluna,
                1.5,
                f"P{coluna}",
                ha="center",
                fontsize=12,
                fontweight="bold"
            )

        plt.text(
            0,
            1.5,
            "INPUT",
            ha="center",
            fontsize=12,
            fontweight="bold"
        )

        plt.text(
            prof_max + 1,
            1.5,
            "OUTPUT",
            ha="center",
            fontsize=12,
            fontweight="bold"
        )

        # --------------------------------------------------
        # CONFIGURAÇÃO
        # --------------------------------------------------

        plt.axis("off")
        plt.tight_layout()

        if salvar:
            plt.savefig(
                salvar,
                dpi=200,
                bbox_inches="tight"
            )

        plt.show()
        plt.close()

