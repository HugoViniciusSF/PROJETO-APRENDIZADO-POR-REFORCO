import argparse
import json
import platform
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from agentes import DQN, QLearning
from simulador import MAX_PASSOS_PADRAO, CruzamentoEnv


def executar_episodio(env, agente, *, treino=False, seed=None):
    # Roda um episódio e devolve métricas de tráfego, treino e duração.
    inicio = perf_counter()
    obs, info = env.reset(seed=seed)
    fase_inicial = info["fase"]
    retorno = 0.0
    atualizacoes = 0
    primeira_atualizacao = None

    while True:
        acao = agente.escolher_acao(obs, avaliar=not treino)
        prox_obs, recompensa, terminated, truncated, info = env.step(acao)
        retorno += recompensa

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


def executar_piloto():
    # Treina agentes novos nos dez primeiros episódios do protocolo principal.
    cenario = "equilibrado"
    seed = 42
    quantidade_episodios = 10
    total_passos_treino = 200 * MAX_PASSOS_PADRAO
    total_passos_piloto = quantidade_episodios * MAX_PASSOS_PADRAO
    agentes = {}

    for nome, classe, inicio_previsto in (("q_learning", QLearning, 1), ("dqn", DQN, 640)):
        inicio = perf_counter()
        env = CruzamentoEnv(cenario)
        agente = classe(total_passos_treino=total_passos_treino, seed=seed)
        episodios = []

        for numero in range(1, quantidade_episodios + 1):
            episodio = executar_episodio(env, agente, treino=True, seed=seed if numero == 1 else None)
            if episodio["passos"] != MAX_PASSOS_PADRAO or not episodio["truncated"] or episodio["terminated"]:
                raise RuntimeError(f"{nome} deveria truncar o episódio {numero} aos {MAX_PASSOS_PADRAO} passos.")
            episodios.append({"episodio": numero, **episodio})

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


def main():
    parser = argparse.ArgumentParser(description="Executa experimentos do cruzamento semaforizado.")
    parser.add_argument("--piloto", action="store_true", help="Roda o piloto de Q-learning e DQN em CPU.")
    if not parser.parse_args().piloto:
        parser.print_help()
        return

    registro = json.dumps(executar_piloto(), indent=2, ensure_ascii=False, allow_nan=False)
    destino = Path(__file__).resolve().parent / "resultados" / "piloto.json"
    destino.parent.mkdir(exist_ok=True)

    # Substitui o registro anterior somente depois de escrever o novo por inteiro.
    with TemporaryDirectory(prefix=".piloto-", dir=destino.parent) as pasta:
        temporario = Path(pasta) / destino.name
        temporario.write_text(registro + "\n", encoding="utf-8")
        temporario.replace(destino)
    print(registro)


if __name__ == "__main__":
    main()
