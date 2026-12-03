import argparse
import json
import platform
from hashlib import sha256
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from agentes import (
    DQN,
    DQN_INICIO_ATUALIZACOES,
    DQN_TAMANHO_LOTE,
    EPSILON_FINAL,
    FRACAO_DECAIMENTO_EPSILON,
    CicloFixo,
    MaiorFila,
    QLearning,
)
from simulador import (
    CENARIOS,
    DURACAO_AMARELO,
    DURACAO_VERMELHO_GERAL,
    MAX_PASSOS_PADRAO,
    VERDE_MAX,
    VERDE_MIN,
    CruzamentoEnv,
)


SEMENTE_TREINO = 42
EPISODIOS_TREINO = 200
SEMENTES_AVALIACAO = tuple(range(1000, 1020))
SEMENTE_TRAJETORIA = 1000
DDOF_AVALIACAO = 0
NOMES_CENARIOS = {
    "equilibrado": "Equilibrado",
    "predominio_ns": "Predomínio norte–sul",
    "predominio_ew": "Predomínio leste–oeste",
}
AGENTES_TREINAVEIS = {"q_learning": (QLearning, ".json"), "dqn": (DQN, ".pt")}
METRICAS = (
    "espera_acumulada",
    "fila_media_ns",
    "fila_media_ew",
    "fila_final_ns",
    "fila_final_ew",
    "atendidos_ns",
    "atendidos_ew",
    "veiculos_atendidos",
    "chegadas_ns",
    "chegadas_ew",
    "trocas",
    "retorno",
)


def estado_trajetoria(obs, info):
    return {**info, "fila_ns": int(obs[0]), "fila_ew": int(obs[1])}


def executar_episodio(env, agente, *, treino=False, seed=None, chegadas=None, trajetoria=None):
    # Roda um episódio e devolve métricas de tráfego, treino e duração.
    inicio = perf_counter()
    obs, info = env.reset(seed=seed)
    fase_inicial = info["fase"]
    retorno = 0.0
    atualizacoes = 0
    primeira_atualizacao = None
    if trajetoria is not None:
        trajetoria["estado_inicial"] = estado_trajetoria(
            obs, {**info, "tempo_na_fase": 0, "espera_acumulada": 0}
        )
        trajetoria["passos"] = []

    while True:
        acao = agente.escolher_acao(obs, avaliar=not treino)
        prox_obs, recompensa, terminated, truncated, info = env.step(acao)
        retorno += recompensa
        if chegadas is not None:
            chegadas.extend((info["chegou_ns"], info["chegou_ew"]))
        if trajetoria is not None:
            trajetoria["passos"].append(estado_trajetoria(prox_obs, {**info, "acao": int(acao)}))

        if treino:
            erro = agente.atualizar(obs, acao, recompensa, prox_obs, terminated, truncated)
            if erro is not None:
                if not isfinite(erro):
                    nome = type(agente).__name__
                    raise RuntimeError(f"{nome} produziu erro ou perda não finita no passo {info['passo']}.")
                if primeira_atualizacao is None:
                    primeira_atualizacao = info["passo"]
                atualizacoes += 1

        if terminated or truncated:
            break
        obs = prox_obs

    resumo = env.resumo_episodio()
    if retorno != resumo["retorno"] or retorno != -resumo["espera_acumulada"]:
        raise RuntimeError("O retorno do episódio deve ser o negativo da espera acumulada.")

    return {
        **resumo,
        "fase_inicial": fase_inicial,
        "terminated": terminated,
        "truncated": truncated,
        "atualizacoes": atualizacoes,
        "primeira_atualizacao_no_episodio": primeira_atualizacao,
        "duracao_segundos": perf_counter() - inicio,
    }


def verificar_horizonte(episodio):
    if episodio["passos"] != MAX_PASSOS_PADRAO or not episodio["truncated"] or episodio["terminated"]:
        raise RuntimeError(f"O episódio deveria truncar aos {MAX_PASSOS_PADRAO} passos.")


def treinar_agente(env, agente, quantidade_episodios, seed):
    episodios = []
    for numero in range(1, quantidade_episodios + 1):
        episodio = executar_episodio(env, agente, treino=True, seed=seed if numero == 1 else None)
        verificar_horizonte(episodio)
        episodios.append({"episodio": numero, **episodio})
    return episodios


def executar_piloto():
    # Treina agentes novos nos dez primeiros episódios do protocolo principal.
    cenario = "equilibrado"
    seed = SEMENTE_TREINO
    quantidade_episodios = 10
    total_passos_treino = EPISODIOS_TREINO * MAX_PASSOS_PADRAO
    total_passos_piloto = quantidade_episodios * MAX_PASSOS_PADRAO
    agentes = {}

    for nome, classe, inicio_previsto in (("q_learning", QLearning, 1), ("dqn", DQN, DQN_INICIO_ATUALIZACOES)):
        inicio = perf_counter()
        env = CruzamentoEnv(cenario)
        agente = classe(total_passos_treino=total_passos_treino, seed=seed)
        episodios = treinar_agente(env, agente, quantidade_episodios, seed)

        total_atualizacoes = sum(episodio["atualizacoes"] for episodio in episodios)
        primeira_atualizacao = next((
            indice * MAX_PASSOS_PADRAO + episodio["primeira_atualizacao_no_episodio"]
            for indice, episodio in enumerate(episodios)
            if episodio["primeira_atualizacao_no_episodio"] is not None
        ), None)
        atualizacoes_previstas = total_passos_piloto - inicio_previsto + 1
        if agente.passos_treino != total_passos_piloto:
            raise RuntimeError(f"{nome} deveria coletar {total_passos_piloto} passos no piloto.")
        if primeira_atualizacao != inicio_previsto or total_atualizacoes != atualizacoes_previstas:
            raise RuntimeError(f"{nome} deveria atualizar do passo {inicio_previsto} ao {total_passos_piloto}.")

        agentes[nome] = {
            "passos_treino": agente.passos_treino,
            "primeira_atualizacao": primeira_atualizacao,
            "atualizacoes": total_atualizacoes,
            "epsilon_apos_piloto": agente.epsilon,
            "duracao_segundos": perf_counter() - inicio,
            "episodios": episodios,
        }

    for q_learning, dqn in zip(agentes["q_learning"]["episodios"], agentes["dqn"]["episodios"], strict=True):
        if any(q_learning[chave] != dqn[chave] for chave in ("fase_inicial", "chegadas_ns", "chegadas_ew")):
            raise RuntimeError(f"Os agentes receberam tráfego diferente no episódio {dqn['episodio']}.")

    return {
        "cenario": cenario,
        "seed": seed,
        "episodios_por_agente": quantidade_episodios,
        "passos_por_episodio": MAX_PASSOS_PADRAO,
        "horizonte_epsilon_passos": total_passos_treino,
        "dispositivo": "cpu",
        "sistema": platform.system(),
        "arquitetura": platform.machine(),
        "threads_pytorch": torch.get_num_threads(),
        "versoes": {
            "python": platform.python_version(),
            **{biblioteca: version(biblioteca) for biblioteca in ("gymnasium", "numpy", "torch")},
        },
        "agentes": agentes,
    }


def adicionar_total_atendido(episodio):
    episodio["veiculos_atendidos"] = episodio["atendidos_ns"] + episodio["atendidos_ew"]
    return episodio


def hiperparametros_agente(agente):
    parametros = {
        "gamma": agente.gamma,
        "epsilon_inicial": agente.epsilon,
        "epsilon_final": EPSILON_FINAL,
        "fracao_decaimento_epsilon": FRACAO_DECAIMENTO_EPSILON,
    }
    if isinstance(agente, QLearning):
        return {**parametros, "alpha": agente.alpha}
    return {
        **parametros,
        "camadas_lineares": [camada.out_features for camada in agente.rede_online if isinstance(camada, torch.nn.Linear)],
        "entradas": agente.rede_online[0].in_features,
        "ativacao_oculta": type(agente.rede_online[1]).__name__,
        "otimizador": type(agente.otimizador).__name__,
        "taxa_aprendizado": agente.otimizador.param_groups[0]["lr"],
        "perda": "MSE",
        "tau": agente.tau,
        "capacidade_memoria": agente.memoria.maxlen,
        "tamanho_lote": DQN_TAMANHO_LOTE,
        "primeiro_passo_atualizacao": DQN_INICIO_ATUALIZACOES,
    }


def treinar_modelos(destino):
    (destino / "modelos").mkdir()
    treino = {}
    modelos = {}
    hiperparametros = {}
    passos_por_treino = MAX_PASSOS_PADRAO * EPISODIOS_TREINO

    for cenario in CENARIOS:
        treino[cenario] = {}
        modelos[cenario] = {}
        for nome, (classe, extensao) in AGENTES_TREINAVEIS.items():
            print(f"Treinando {nome} em {cenario} ({EPISODIOS_TREINO} episódios).", flush=True)
            env = CruzamentoEnv(cenario)
            agente = classe(total_passos_treino=passos_por_treino, seed=SEMENTE_TREINO)
            hiperparametros[nome] = hiperparametros_agente(agente)
            episodios = treinar_agente(env, agente, EPISODIOS_TREINO, SEMENTE_TREINO)
            if agente.passos_treino != passos_por_treino:
                raise RuntimeError(f"{nome} deveria coletar {passos_por_treino} passos em {cenario}.")
            treino[cenario][nome] = [adicionar_total_atendido(episodio) for episodio in episodios]
            caminho = f"modelos/{cenario}_{nome}{extensao}"
            agente.salvar(destino / caminho)
            modelos[cenario][nome] = caminho

    return treino, modelos, hiperparametros


def avaliar_controladores(destino, modelos):
    avaliacao = {}
    trajetorias = {}
    for cenario, caminhos in modelos.items():
        print(f"Avaliando os quatro controladores em {cenario}.", flush=True)
        controladores = {
            "ciclo_fixo": CicloFixo(cenario),
            "maior_fila": MaiorFila(),
            **{nome: classe.carregar(destino / caminhos[nome]) for nome, (classe, _) in AGENTES_TREINAVEIS.items()},
        }
        env = CruzamentoEnv(cenario)
        avaliacao[cenario] = {nome: [] for nome in controladores}
        trajetorias[cenario] = {}

        for numero, semente in enumerate(SEMENTES_AVALIACAO, start=1):
            trafego_referencia = None
            for nome, controlador in controladores.items():
                chegadas = bytearray()
                trajetoria = {} if semente == SEMENTE_TRAJETORIA else None
                episodio = executar_episodio(
                    env, controlador, seed=semente, chegadas=chegadas, trajetoria=trajetoria
                )
                verificar_horizonte(episodio)
                trafego = (episodio["fase_inicial"], chegadas)
                if trafego_referencia is None:
                    trafego_referencia = trafego
                elif trafego != trafego_referencia:
                    raise RuntimeError(f"Tráfego diferente para {nome} em {cenario}, semente {semente}.")

                avaliacao[cenario][nome].append(adicionar_total_atendido({
                    "episodio": numero,
                    "semente": semente,
                    "sha256_chegadas": sha256(chegadas).hexdigest(),
                    **episodio,
                }))
                if trajetoria is not None:
                    trajetorias[cenario][nome] = trajetoria

    return avaliacao, trajetorias


def resumir_avaliacao(avaliacao):
    resumos = {}
    for cenario, controladores in avaliacao.items():
        resumos[cenario] = {}
        for nome, episodios in controladores.items():
            medias = {}
            for metrica in METRICAS:
                valores = np.array([episodio[metrica] for episodio in episodios], dtype=np.float64)
                medias[metrica] = {
                    "media": float(valores.mean()),
                    "desvio_padrao": float(valores.std(ddof=DDOF_AVALIACAO)),
                }
            resumos[cenario][nome] = medias
    return resumos


def gravar_json(destino, dados):
    with destino.open("w", encoding="utf-8") as arquivo:
        json.dump(dados, arquivo, indent=2, ensure_ascii=False, allow_nan=False)
        arquivo.write("\n")


def executar_principal(destino):
    from graficos import gerar_graficos

    destino.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".experimentos-", dir=destino) as pasta:
        temporario = Path(pasta)
        treino, modelos, hiperparametros = treinar_modelos(temporario)
        avaliacao, trajetorias = avaliar_controladores(temporario, modelos)
        resumos = resumir_avaliacao(avaliacao)
        configuracao = {
            "semente_treino": SEMENTE_TREINO,
            "episodios_treino": EPISODIOS_TREINO,
            "passos_por_episodio": MAX_PASSOS_PADRAO,
            "passos_treino_por_configuracao": EPISODIOS_TREINO * MAX_PASSOS_PADRAO,
            "passos_treino_total": sum(
                episodio["passos"]
                for agentes in treino.values()
                for episodios in agentes.values()
                for episodio in episodios
            ),
            "sementes_avaliacao": SEMENTES_AVALIACAO,
            "semente_trajetoria": SEMENTE_TRAJETORIA,
            "ddof_avaliacao": DDOF_AVALIACAO,
            "dispersao_avaliacao": "Variação do tráfego entre episódios sob uma política fixa.",
            "avaliacao_exploracao": False,
            "avaliacao_atualizacoes": False,
            "semente_aplicada_no_treino": "No primeiro reset de cada configuração e na inicialização do agente.",
            "direcao_inicial": "No treino, alterna a partir de norte–sul. Na avaliação, par abre norte–sul e ímpar abre leste–oeste.",
            "ambiente": {
                "segundos_por_passo": 1,
                "verde_minimo": VERDE_MIN,
                "verde_maximo": VERDE_MAX,
                "amarelo": DURACAO_AMARELO,
                "vermelho_geral": DURACAO_VERMELHO_GERAL,
                "fila_media": "Fila após o atendimento e antes das chegadas do passo.",
                "fila_final": "Fila após as chegadas do último passo.",
                "unidade_espera_acumulada": "veículo-segundo",
            },
            "cenarios": CENARIOS,
            "hiperparametros": hiperparametros,
            "dispositivo": "cpu",
            "sistema": platform.system(),
            "arquitetura": platform.machine(),
            "threads_pytorch": torch.get_num_threads(),
        }
        gravar_json(temporario / "resultados.json", {
            "configuracao": configuracao,
            "versoes": {
                "python": platform.python_version(),
                **{biblioteca: version(biblioteca) for biblioteca in ("gymnasium", "numpy", "torch", "matplotlib")},
            },
            "treino": treino,
            "avaliacao": avaliacao,
            "resumos": resumos,
            "modelos": modelos,
        })
        gravar_json(temporario / "trajetorias_1000.json", {"semente": SEMENTE_TRAJETORIA, "cenarios": trajetorias})
        gerar_graficos(temporario, NOMES_CENARIOS, treino, resumos)

        # Publica os artefatos depois de gerar o conjunto inteiro, com o registro por último.
        (destino / "modelos").mkdir(exist_ok=True)
        for caminhos in modelos.values():
            for caminho in caminhos.values():
                (temporario / caminho).replace(destino / caminho)
        for nome in ("curvas_treino.png", "espera_avaliacao.png", "trajetorias_1000.json", "resultados.json"):
            (temporario / nome).replace(destino / nome)
    print(f"Resultados salvos em {destino}.")


def main():
    parser = argparse.ArgumentParser(description="Executa experimentos do cruzamento semaforizado.")
    parser.add_argument("--piloto", action="store_true", help="Roda o piloto de Q-learning e DQN em CPU.")
    pasta_resultados = Path(__file__).resolve().parent / "resultados"
    if not parser.parse_args().piloto:
        executar_principal(pasta_resultados)
        return

    registro = json.dumps(executar_piloto(), indent=2, ensure_ascii=False, allow_nan=False)
    destino = pasta_resultados / "piloto.json"
    destino.parent.mkdir(exist_ok=True)

    # Substitui o registro anterior somente depois de escrever o novo por inteiro.
    with TemporaryDirectory(prefix=".piloto-", dir=destino.parent) as pasta:
        temporario = Path(pasta) / destino.name
        temporario.write_text(registro + "\n", encoding="utf-8")
        temporario.replace(destino)
    print(registro)


if __name__ == "__main__":
    main()
