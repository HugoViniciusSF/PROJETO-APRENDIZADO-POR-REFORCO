import warnings

from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from simulador import (
    ACAO_MANTER,
    ACAO_TROCAR,
    CENARIOS,
    TRANSICAO_EW_PARA_NS,
    TRANSICAO_NS_PARA_EW,
    VERDE_EW,
    VERDE_NS,
    CruzamentoEnv,
)


def test_api_gymnasium_e_cenarios():
    env = CruzamentoEnv("equilibrado")
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        check_env(env, skip_render_check=True)
    assert avisos == []

    assert set(CENARIOS) == {"equilibrado", "predominio_ns", "predominio_ew"}
    assert (CENARIOS["equilibrado"]["verde_fixo_ns"], CENARIOS["equilibrado"]["verde_fixo_ew"]) == (15, 15)
    assert (CENARIOS["predominio_ns"]["verde_fixo_ns"], CENARIOS["predominio_ns"]["verde_fixo_ew"]) == (25, 10)
    assert (CENARIOS["predominio_ew"]["verde_fixo_ns"], CENARIOS["predominio_ew"]["verde_fixo_ew"]) == (10, 25)

    with pytest.raises(RuntimeError):
        CruzamentoEnv("equilibrado").step(ACAO_MANTER)

    env.reset(seed=7)
    with pytest.raises(ValueError):
        env.step(2)


def test_conservacao_sem_filas_negativas_ou_conflito():
    rng_acoes = np.random.default_rng(123)

    for nome_cenario in CENARIOS:
        env = CruzamentoEnv(nome_cenario)
        obs, _ = env.reset(seed=1000)
        assert list(obs[:2]) == [0, 0]

        for _ in range(600):
            obs, _, terminated, truncated, info = env.step(int(rng_acoes.integers(0, 2)))

            assert not terminated
            assert obs[0] >= 0 and obs[1] >= 0
            assert not (info["atendido_ns"] > 0 and info["atendido_ew"] > 0)

            if info["fase"] in (TRANSICAO_NS_PARA_EW, TRANSICAO_EW_PARA_NS):
                assert info["atendido_ns"] == 0 and info["atendido_ew"] == 0
            elif info["fase"] == VERDE_NS:
                assert info["atendido_ew"] == 0
            else:
                assert info["atendido_ns"] == 0

            assert env.q_ns == env.chegadas_ns - env.atendidos_ns
            assert env.q_ew == env.chegadas_ew - env.atendidos_ew

        assert truncated
        resumo = env.resumo_episodio()
        assert resumo["fila_final_ns"] == resumo["chegadas_ns"] - resumo["atendidos_ns"]
        assert resumo["fila_final_ew"] == resumo["chegadas_ew"] - resumo["atendidos_ew"]


def test_sem_corte_artificial_nas_filas():
    env = CruzamentoEnv(p_ns=1.0, p_ew=1.0, max_passos=80)
    env.reset(seed=10, options={"fase_inicial": VERDE_NS})

    for _ in range(80):
        env.step(ACAO_MANTER)

    resumo = env.resumo_episodio()
    assert resumo["chegadas_ns"] == 80 and resumo["chegadas_ew"] == 80
    assert resumo["fila_final_ns"] > 30 and resumo["fila_final_ew"] > 30
    assert resumo["fila_final_ns"] == resumo["chegadas_ns"] - resumo["atendidos_ns"]
    assert resumo["fila_final_ew"] == resumo["chegadas_ew"] - resumo["atendidos_ew"]


def test_verde_minimo_e_transicao_de_tres_intervalos():
    env = CruzamentoEnv(p_ns=1.0, p_ew=1.0, max_passos=30)
    obs, _ = env.reset(seed=5, options={"fase_inicial": VERDE_NS})
    assert tuple(obs) == (0, 0, VERDE_NS, 0)

    # Pedidos de troca antes de 5 s completos de verde devem ser ignorados.
    for passo in range(1, 6):
        _, _, _, _, info = env.step(ACAO_TROCAR)
        assert info["fase"] == VERDE_NS and info["tempo_na_fase"] == passo

    # A troca consome 3 intervalos sem atendimento (2 de amarelo e 1 de vermelho geral).
    transicao = [env.step(ACAO_TROCAR)[4] for _ in range(3)]
    assert [t["fase"] for t in transicao] == [TRANSICAO_NS_PARA_EW] * 3
    assert [t["sinal"] for t in transicao] == ["amarelo_ns", "amarelo_ns", "vermelho_geral"]
    assert all(t["atendido_ns"] == 0 and t["atendido_ew"] == 0 for t in transicao)

    # O verde oposto atende somente no 4º intervalo após iniciar a troca.
    _, _, _, _, abertura = env.step(ACAO_MANTER)
    assert abertura["fase"] == VERDE_EW and abertura["tempo_na_fase"] == 1
    assert abertura["atendido_ew"] == 1 and abertura["atendido_ns"] == 0


def test_transicao_inversa_ew_para_ns():
    env = CruzamentoEnv(p_ns=1.0, p_ew=1.0, max_passos=20)
    env.reset(seed=5, options={"fase_inicial": VERDE_EW})

    for _ in range(5):
        env.step(ACAO_MANTER)

    transicao = [env.step(ACAO_TROCAR if i == 0 else ACAO_MANTER)[4] for i in range(3)]
    assert [t["sinal"] for t in transicao] == ["amarelo_ew", "amarelo_ew", "vermelho_geral"]
    assert all(t["atendido_ns"] == 0 and t["atendido_ew"] == 0 for t in transicao)

    _, _, _, _, abertura = env.step(ACAO_MANTER)
    assert abertura["fase"] == VERDE_NS and abertura["atendido_ns"] == 1


def test_verde_maximo_forca_troca_aos_30_segundos():
    env = CruzamentoEnv(p_ns=1.0, p_ew=1.0, max_passos=40)
    env.reset(seed=1, options={"fase_inicial": VERDE_NS})

    for passo in range(1, 31):
        _, _, _, _, info = env.step(ACAO_MANTER)
        assert info["fase"] == VERDE_NS and info["tempo_na_fase"] == passo

    _, _, _, _, forcada = env.step(ACAO_MANTER)
    assert forcada["fase"] == TRANSICAO_NS_PARA_EW
    assert forcada["tempo_na_fase"] == 1
    assert forcada["atendido_ns"] == 0 and forcada["atendido_ew"] == 0


def test_recompensa_negativo_da_espera_e_truncamento():
    env = CruzamentoEnv("predominio_ns")
    env.reset(seed=1000)

    recompensas = []
    for passo in range(1, 601):
        acao = ACAO_TROCAR if passo % 10 == 0 else ACAO_MANTER
        _, recompensa, terminated, truncated, info = env.step(acao)
        recompensas.append(recompensa)

        assert recompensa == -float(info["espera_no_passo"])
        assert not terminated
        assert truncated == (passo == 600)

    resumo = env.resumo_episodio()
    assert sum(recompensas) == pytest.approx(-float(resumo["espera_acumulada"]))
    assert resumo["retorno"] == pytest.approx(-float(resumo["espera_acumulada"]))
    assert (resumo["espera_acumulada"] / 600.0) == pytest.approx(
        resumo["fila_media_ns"] + resumo["fila_media_ew"]
    )


def test_ordem_atendimento_antes_da_espera_e_chegadas():
    # Com p_ns=1.0 e p_ew=0.0 em verde NS, o veículo que chegou no passo anterior
    # sai antes da contagem de espera e da chegada do passo atual.
    env = CruzamentoEnv(p_ns=1.0, p_ew=0.0, max_passos=3)
    env.reset(seed=0, options={"fase_inicial": VERDE_NS})

    obs1, r1, _, _, info1 = env.step(ACAO_MANTER)
    assert r1 == 0.0 and info1["atendido_ns"] == 0 and info1["chegou_ns"] == 1 and obs1[0] == 1

    obs2, r2, _, _, info2 = env.step(ACAO_MANTER)
    assert r2 == 0.0 and info2["atendido_ns"] == 1 and info2["chegou_ns"] == 1 and obs2[0] == 1


def test_reproducao_por_semente_e_isolamento_do_trafego():
    env_a = CruzamentoEnv("equilibrado")
    env_b = CruzamentoEnv("equilibrado")
    env_c = CruzamentoEnv("equilibrado")

    obs_a, _ = env_a.reset(seed=1000)
    obs_b, _ = env_b.reset(seed=1000)
    obs_c, _ = env_c.reset(seed=1000)
    assert np.array_equal(obs_a, obs_b) and np.array_equal(obs_a, obs_c)

    chegadas_a, chegadas_b, chegadas_c = [], [], []
    for passo in range(600):
        acao_ab = ACAO_TROCAR if passo % 7 == 0 else ACAO_MANTER
        acao_c = ACAO_TROCAR if passo % 12 == 0 else ACAO_MANTER

        oa, ra, _, _, ia = env_a.step(acao_ab)
        ob, rb, _, _, ib = env_b.step(acao_ab)
        _, _, _, _, ic = env_c.step(acao_c)

        assert np.array_equal(oa, ob) and ra == rb
        chegadas_a.append((ia["chegou_ns"], ia["chegou_ew"]))
        chegadas_b.append((ib["chegou_ns"], ib["chegou_ew"]))
        chegadas_c.append((ic["chegou_ns"], ic["chegou_ew"]))

    assert chegadas_a == chegadas_b == chegadas_c


def test_alternancia_inicial_e_evolucao_entre_episodios():
    env = CruzamentoEnv("equilibrado")

    obs0, _ = env.reset(seed=42)
    chegadas_ep0 = [env.step(ACAO_MANTER)[4]["chegou_ns"] for _ in range(40)]

    obs1, _ = env.reset()
    chegadas_ep1 = [env.step(ACAO_MANTER)[4]["chegou_ns"] for _ in range(40)]

    obs2, _ = env.reset()
    assert (obs0[2], obs1[2], obs2[2]) == (VERDE_NS, VERDE_EW, VERDE_NS)
    assert chegadas_ep0 != chegadas_ep1

    o1000, _ = env.reset(seed=1000)
    o1001, _ = env.reset(seed=1001)
    assert (o1000[2], o1001[2]) == (VERDE_NS, VERDE_EW)
