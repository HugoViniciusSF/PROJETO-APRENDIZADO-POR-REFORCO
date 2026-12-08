import json
from pathlib import Path
from tempfile import TemporaryDirectory


RAIZ = Path(__file__).resolve().parent
SEMENTE = 1000
MODELO_DQN = "dueling_double_dqn"
TOTAL_PASSOS = 600
CENARIOS = ("equilibrado", "predominio_ns", "predominio_ew")
CONTROLADORES = ("ciclo_fixo", "maior_fila", "q_learning", "dqn")
METRICAS = ("fila_ns", "fila_ew", "espera_acumulada")
SINAIS = ("verde_ns", "verde_ew", "amarelo_ns", "amarelo_ew", "vermelho_geral")


def normalizar_trajetoria(trajetoria, contexto):
    passos = trajetoria["passos"]
    if not isinstance(passos, list) or len(passos) != TOTAL_PASSOS:
        raise ValueError(f"{contexto} deve registrar {TOTAL_PASSOS} passos.")

    chegadas = [[0, 0]]
    estados = []
    for indice, passo in enumerate([trajetoria["estado_inicial"], *passos]):
        local = f"{contexto}, passo {indice}"
        if not isinstance(passo, dict) or type(passo.get("passo")) is not int or passo["passo"] != indice:
            raise ValueError(f"Passo ausente ou fora de ordem em {local}.")

        estado = {}
        for metrica in METRICAS:
            valor = passo.get(metrica)
            if type(valor) is not int or valor < 0:
                raise ValueError(f"Métrica {metrica} inválida em {local}.")
            estado[metrica] = valor
        sinal = passo.get("sinal")
        if sinal not in SINAIS:
            raise ValueError(f"Sinal inválido em {local}.")
        estado["sinal"] = sinal

        for chave in ("atendido_ns", "atendido_ew"):
            valor = passo.get(chave, 0) if indice == 0 else passo.get(chave)
            if type(valor) is not int or valor not in (0, 1) or (indice == 0 and valor != 0):
                raise ValueError(f"Atendimento {chave} inválido em {local}.")
            estado[chave] = valor
        estados.append(estado)

        if indice > 0:
            par = [passo.get("chegou_ns"), passo.get("chegou_ew")]
            if any(type(quantidade) is not int or quantidade not in (0, 1) for quantidade in par):
                raise ValueError(f"Chegadas inválidas em {local}.")
            chegadas.append(par)

    return chegadas, estados


def preparar_dados(registros):
    if not isinstance(registros, dict) or type(registros.get("semente")) is not int or registros["semente"] != SEMENTE:
        raise ValueError(f"O registro deve ter a semente {SEMENTE}.")
    if registros.get("modelo_dqn") != MODELO_DQN:
        raise ValueError("O registro deve conter a trajetória do Dueling Double DQN.")

    cenarios_registrados = registros["cenarios"]
    if not isinstance(cenarios_registrados, dict) or set(cenarios_registrados) != set(CENARIOS):
        raise ValueError("O registro deve conter os três cenários do experimento.")

    cenarios = {}
    for cenario in CENARIOS:
        trajetorias = cenarios_registrados[cenario]
        if not isinstance(trajetorias, dict) or set(trajetorias) != set(CONTROLADORES):
            raise ValueError(f"O cenário {cenario} deve conter os quatro controladores.")

        chegadas_comuns = None
        controladores = {}
        for controlador in CONTROLADORES:
            contexto = f"{cenario}/{controlador}"
            chegadas, estados = normalizar_trajetoria(trajetorias[controlador], contexto)
            if chegadas_comuns is None:
                chegadas_comuns = chegadas
            elif chegadas != chegadas_comuns:
                primeiro_passo = next(i for i, par in enumerate(chegadas) if par != chegadas_comuns[i])
                raise ValueError(f"Chegadas diferentes em {contexto}, passo {primeiro_passo}.")
            controladores[controlador] = estados

        cenarios[cenario] = {"chegadas": chegadas_comuns, "controladores": controladores}

    return {"semente": SEMENTE, "modelo_dqn": MODELO_DQN, "passos": TOTAL_PASSOS, "cenarios": cenarios}


def gerar_dados(origem, destino):
    registros = json.loads(origem.read_text(encoding="utf-8"))
    dados = preparar_dados(registros)
    conteudo = json.dumps(dados, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    script = "// Gerado por gerar_dados_painel.py.\n" + f"window.DADOS_PAINEL = {conteudo};\n"

    with TemporaryDirectory(prefix=".dados-painel-", dir=destino.parent) as pasta:
        temporario = Path(pasta) / destino.name
        temporario.write_text(script, encoding="utf-8")
        temporario.replace(destino)


def main():
    origem = RAIZ / "resultados" / f"trajetorias_{SEMENTE}.json"
    destino = RAIZ / "painel" / "dados.js"
    try:
        gerar_dados(origem, destino)
    except (KeyError, OSError, TypeError, ValueError) as erro:
        raise SystemExit(f"Não foi possível gerar painel/dados.js. {erro}") from erro
    print("Dados de reprodução gravados em painel/dados.js.")


if __name__ == "__main__":
    main()
