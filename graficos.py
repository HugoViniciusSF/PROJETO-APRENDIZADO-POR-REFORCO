from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


CONTROLADORES = {
    "ciclo_fixo": ("Ciclo fixo", "#536175"),
    "maior_fila": ("Maior fila", "#cf7829"),
    "q_learning": ("Q-learning", "#007a75"),
    "dqn_original": ("DQN original", "#9b6596"),
    "double_dqn": ("Double DQN", "#6156a6"),
    "dqn": ("Dueling Double DQN", "#453378"),
}
JANELA_MEDIA_MOVEL = 10


def _estilizar_eixo(eixo):
    eixo.spines[["top", "right"]].set_visible(False)
    eixo.spines[["left", "bottom"]].set_color("#9aa4af")
    eixo.set_axisbelow(True)
    eixo.grid(axis="y", color="#dfe4ea", linewidth=0.8)


def _curvas_treino(diretorio, cenarios, treino):
    figura = Figure(figsize=(12.5, 5.0))
    FigureCanvasAgg(figura)
    eixos = figura.subplots(1, len(cenarios), sharey=True, squeeze=False)[0]
    figura.subplots_adjust(left=0.10, right=0.98, bottom=0.20, top=0.77, wspace=0.10)
    janela = np.full(JANELA_MEDIA_MOVEL, 1 / JANELA_MEDIA_MOVEL)

    for eixo, (cenario, legenda) in zip(eixos, cenarios.items(), strict=True):
        for controlador, estilo in (("q_learning", "-"), ("dqn", "--")):
            nome, cor = CONTROLADORES[controlador]
            retornos = [episodio["retorno"] for episodio in treino[cenario][controlador]]
            episodios = np.arange(1, len(retornos) + 1)
            eixo.plot(episodios, retornos, color=cor, alpha=0.23, linewidth=0.9)
            media_movel = np.convolve(retornos, janela, mode="valid")
            eixo.plot(
                episodios[JANELA_MEDIA_MOVEL - 1 :], media_movel,
                color=cor, linestyle=estilo, linewidth=2, label=nome,
            )

        eixo.set_title(legenda, fontsize=11, fontweight="bold", pad=8)
        eixo.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        _estilizar_eixo(eixo)

    eixos[0].set_ylabel("Retorno por episódio")
    figura.supxlabel("Episódio de treino", y=0.105, fontsize=10)
    figura.suptitle("Retorno durante o treinamento", y=0.96, fontsize=16, fontweight="bold")
    linhas, nomes = eixos[0].get_legend_handles_labels()
    figura.legend(linhas, nomes, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=2, frameon=False)
    figura.text(
        0.5, 0.04, "Linhas finas mostram os valores por episódio. Linhas espessas mostram a "
        f"média móvel de {JANELA_MEDIA_MOVEL} episódios.", ha="center", fontsize=9, color="#46515e",
    )
    figura.savefig(diretorio / "curvas_treino.png", dpi=160)


def _espera_avaliacao(diretorio, cenarios, avaliacao, episodios):
    figura = Figure(figsize=(10.2, 5.3))
    FigureCanvasAgg(figura)
    eixo = figura.subplots()
    figura.subplots_adjust(left=0.13, right=0.97, bottom=0.15, top=0.81)
    posicoes = np.arange(len(cenarios))
    largura = 0.135

    for indice, (controlador, (nome, cor)) in enumerate(CONTROLADORES.items()):
        esperas = [avaliacao[cenario][controlador]["espera_acumulada"] for cenario in cenarios]
        deslocamento = (indice - (len(CONTROLADORES) - 1) / 2) * largura
        eixo.bar(
            posicoes + deslocamento, [espera["media"] for espera in esperas],
            width=largura * 0.9, label=nome, color=cor,
            yerr=[espera["desvio_padrao"] for espera in esperas], capsize=4,
            error_kw={"elinewidth": 1.2, "capthick": 1.2, "ecolor": "#222b35"},
        )

    eixo.set_xticks(posicoes, list(cenarios.values()))
    eixo.set_ylabel("Espera acumulada média (veículo-segundos)")
    _estilizar_eixo(eixo)
    figura.suptitle("Espera acumulada na avaliação", y=0.96, fontsize=16, fontweight="bold")
    linhas, nomes = eixo.get_legend_handles_labels()
    figura.legend(
        linhas, nomes, loc="upper center", bbox_to_anchor=(0.5, 0.91),
        ncol=len(CONTROLADORES), frameon=False, fontsize=9,
    )
    figura.text(
        0.5, 0.035, "Barras de erro mostram o desvio padrão populacional (ddof=0) entre os "
        f"{episodios} episódios de tráfego por cenário e controlador.", ha="center", fontsize=9, color="#46515e",
    )
    figura.savefig(diretorio / "espera_avaliacao.png", dpi=160)


def gerar_graficos(diretorio: Path, cenarios: dict, treino: dict, avaliacao: dict, episodios: int) -> None:
    _curvas_treino(diretorio, cenarios, treino)
    _espera_avaliacao(diretorio, cenarios, avaliacao, episodios)
