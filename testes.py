import json
import warnings
from copy import deepcopy

from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest
import torch

from agentes import (
    DQN,
    DQN_INICIO_ATUALIZACOES,
    CicloFixo,
    ConfiguracaoDQN,
    MaiorFila,
    QLearning,
    calcular_epsilon_linear,
    chave_estado,
)
from experimentos import executar_episodio
from simulador import (
    ACAO_MANTER,
    ACAO_TROCAR,
    CENARIOS,
    TRANSICAO_EW_PARA_NS,
    TRANSICAO_NS_PARA_EW,
    VERDE_EW,
    VERDE_MAX,
    VERDE_MIN,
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

    with pytest.raises(ValueError):
        CruzamentoEnv("inexistente")

    with pytest.raises(RuntimeError):
        CruzamentoEnv("equilibrado").step(ACAO_MANTER)

    with pytest.raises(ValueError):
        env.reset(seed=7, options={"fase_inicial": 99})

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

    # A troca consome 3 intervalos sem atendimento: 2 de amarelo e 1 de vermelho geral.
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


def test_ciclo_fixo_respeita_tempos_por_cenario():
    assert (CicloFixo("equilibrado").verde_ns, CicloFixo("equilibrado").verde_ew) == (15, 15)
    assert (CicloFixo("predominio_ns").verde_ns, CicloFixo("predominio_ns").verde_ew) == (25, 10)
    assert (CicloFixo("predominio_ew").verde_ns, CicloFixo("predominio_ew").verde_ew) == (10, 25)

    with pytest.raises(ValueError):
        CicloFixo("inexistente")

    env = CruzamentoEnv("predominio_ns", max_passos=45)
    controlador = CicloFixo("predominio_ns")
    obs, _ = env.reset(seed=1000, options={"fase_inicial": VERDE_NS})

    fases = []
    for _ in range(45):
        obs, _, _, _, info = env.step(controlador.escolher_acao(obs))
        fases.append(info["fase"])

    # 25 s de verde NS + 3 s de transição + 10 s de verde EW + 3 s de transição + retorno a NS.
    esperado = (
        [VERDE_NS] * 25
        + [TRANSICAO_NS_PARA_EW] * 3
        + [VERDE_EW] * 10
        + [TRANSICAO_EW_PARA_NS] * 3
        + [VERDE_NS] * 4
    )
    assert fases == esperado


def test_maior_fila_regra_empate_e_transicao():
    controlador = MaiorFila()

    assert controlador.escolher_acao(np.array([2, 5, VERDE_NS, 10])) == ACAO_TROCAR
    assert controlador.escolher_acao(np.array([5, 5, VERDE_NS, 10])) == ACAO_MANTER
    assert controlador.escolher_acao(np.array([6, 2, VERDE_NS, 10])) == ACAO_MANTER

    assert controlador.escolher_acao(np.array([7, 3, VERDE_EW, 10])) == ACAO_TROCAR
    assert controlador.escolher_acao(np.array([3, 3, VERDE_EW, 10])) == ACAO_MANTER
    assert controlador.escolher_acao(np.array([1, 4, VERDE_EW, 10])) == ACAO_MANTER

    assert controlador.escolher_acao(np.array([10, 0, TRANSICAO_NS_PARA_EW, 1])) == ACAO_MANTER
    assert controlador.escolher_acao(np.array([0, 10, TRANSICAO_EW_PARA_NS, 2])) == ACAO_MANTER


def test_q_learning_atualizacao_truncamento_e_termino():
    agente = QLearning(alpha=0.1, gamma=0.99, total_passos_treino=1000, seed=42)
    obs = np.array([3, 2, VERDE_NS, 2], dtype=np.int64)
    prox_obs = np.array([2, 3, VERDE_NS, 3], dtype=np.int64)
    agente.tabela_q[chave_estado(prox_obs)] = [2.0, 5.0]

    # Mesmo em truncamento, preserva valor futuro.
    agente.atualizar(obs, ACAO_TROCAR, -4.0, prox_obs, terminated=False, truncated=True)
    alvo_truncado = -4.0 + 0.99 * 5.0
    assert agente.tabela_q[chave_estado(obs)][ACAO_TROCAR] == pytest.approx(0.1 * alvo_truncado)
    assert agente.tabela_q[chave_estado(obs)][ACAO_MANTER] == 0.0

    # Em término natural com terminated=True, o valor futuro é zerado.
    obs_terminal = np.array([1, 1, VERDE_EW, 10], dtype=np.int64)
    agente.atualizar(obs_terminal, ACAO_MANTER, -4.0, prox_obs, terminated=True, truncated=False)
    assert agente.tabela_q[chave_estado(obs_terminal)][ACAO_MANTER] == pytest.approx(-0.4)


def test_q_learning_epsilon_avaliacao_e_persistencia(tmp_path):
    assert calcular_epsilon_linear(0, 1000) == pytest.approx(1.0)
    assert calcular_epsilon_linear(400, 1000) == pytest.approx(0.55)
    assert calcular_epsilon_linear(800, 1000) == pytest.approx(0.1)
    assert calcular_epsilon_linear(1000, 1000) == pytest.approx(0.1)

    agente = QLearning(alpha=0.1, gamma=0.99, total_passos_treino=1000, seed=42)
    estado_empate = np.array([1, 1, VERDE_NS, 5], dtype=np.int64)
    estado_troca = np.array([1, 4, VERDE_NS, 8], dtype=np.int64)
    estado_inedito = np.array([9, 9, VERDE_EW, 12], dtype=np.int64)

    agente.tabela_q[chave_estado(estado_empate)] = [-1.5, -1.5]
    agente.tabela_q[chave_estado(estado_troca)] = [-3.0, -1.0]
    tamanho_antes = len(agente.tabela_q)

    # Em avaliação, desativa exploração, usa ação 0 em empate/inédito e não altera a tabela.
    assert agente.escolher_acao(estado_empate, avaliar=True) == ACAO_MANTER
    assert agente.escolher_acao(estado_troca, avaliar=True) == ACAO_TROCAR
    assert agente.escolher_acao(estado_inedito, avaliar=True) == ACAO_MANTER
    assert len(agente.tabela_q) == tamanho_antes
    assert chave_estado(estado_inedito) not in agente.tabela_q

    caminho = tmp_path / "q_learning.json"
    agente.salvar(caminho)
    carregado = QLearning.carregar(caminho)
    assert carregado.tabela_q == agente.tabela_q
    assert carregado.escolher_acao(estado_troca, avaliar=True) == ACAO_TROCAR


def test_q_learning_carrega_json_anterior_somente_para_avaliacao(tmp_path):
    obs = np.array([1, 4, VERDE_NS, 8], dtype=np.int64)
    caminho = tmp_path / "politica_anterior.json"
    dados = {
        "alpha": 0.1,
        "gamma": 0.99,
        "epsilon": 1.0,
        "epsilon_inicial": 1.0,
        "epsilon_final": 0.1,
        "total_passos_treino": 1000,
        "passos_treino": 12,
        "tabela_q": [[1, 4, VERDE_NS, 8, -3.0, -1.0]],
    }
    caminho.write_text(json.dumps(dados), encoding="utf-8")

    politica = QLearning.carregar(caminho, 42)
    estado_rng = politica.rng.bit_generator.state

    assert politica.escolher_acao(obs) == ACAO_TROCAR
    with pytest.raises(RuntimeError, match="somente para avaliação"):
        politica.atualizar(obs, ACAO_MANTER, -4.0, obs, terminated=False)

    assert politica.rng.bit_generator.state == estado_rng
    assert politica.tabela_q == {chave_estado(obs): [-3.0, -1.0]}
    assert politica.passos_treino == 12
    assert politica.epsilon == 1.0


def test_dqn_redes_iniciais_em_cpu():
    agente = DQN()
    for rede in (agente.rede_online, agente.rede_alvo):
        entrada, ativacao, saida = rede
        assert isinstance(entrada, torch.nn.Linear)
        assert (entrada.in_features, entrada.out_features) == (4, 64)
        assert isinstance(ativacao, torch.nn.ReLU)
        assert isinstance(saida, torch.nn.Linear)
        assert (saida.in_features, saida.out_features) == (64, 2)

    for online, alvo in zip(agente.rede_online.parameters(), agente.rede_alvo.parameters()):
        torch.testing.assert_close(online, alvo)
        assert online.device.type == alvo.device.type == "cpu"
        assert online.data_ptr() != alvo.data_ptr()


def test_dqn_replay_guarda_acao_solicitada_e_limita_capacidade():
    env = CruzamentoEnv(max_passos=1)
    obs, _ = env.reset(seed=1000)
    prox_obs, recompensa, terminated, truncated, _ = env.step(ACAO_TROCAR)
    assert prox_obs[2] == VERDE_NS
    assert truncated and not terminated

    agente = DQN()
    agente.atualizar(obs, ACAO_TROCAR, recompensa, prox_obs, terminated, truncated)
    transicao = agente.memoria[0]
    estado, acao, retorno, proximo_estado, fim, limite = transicao
    assert (acao, retorno, fim, limite) == (ACAO_TROCAR, recompensa, False, True)
    assert estado.dtype == proximo_estado.dtype == np.float32
    np.testing.assert_array_equal(estado, obs)
    np.testing.assert_array_equal(proximo_estado, prox_obs)
    assert not np.shares_memory(estado, obs)
    assert not np.shares_memory(proximo_estado, prox_obs)

    # Preenche a memória sem repetir milhares de passos de otimização.
    transicao_posterior = (estado, ACAO_MANTER, retorno, proximo_estado, fim, limite)
    agente.memoria.extend([transicao_posterior] * 9_999)
    agente.atualizar(obs, ACAO_MANTER, recompensa, prox_obs, terminated, truncated)
    assert len(agente.memoria) == 10_000
    assert agente.memoria[0] is transicao_posterior
    assert agente.memoria[-1][1] == ACAO_MANTER


@pytest.mark.parametrize(
    "terminated,truncated,alvo_esperado",
    [(False, True, 2.93), (True, False, -4.0)],
    ids=["truncamento", "terminacao"],
)
def test_dqn_primeira_otimizacao_alvo_e_atualizacao_suave(terminated, truncated, alvo_esperado):
    agente = DQN(total_passos_treino=800)
    assert isinstance(agente.otimizador, torch.optim.Adam)
    assert agente.otimizador.param_groups[0]["lr"] == 1e-4
    assert agente.epsilon == 1.0

    # A rede online prefere manter e a rede alvo prefere trocar.
    with torch.no_grad():
        agente.rede_online[-1].weight.zero_()
        agente.rede_online[-1].bias.copy_(torch.tensor([5.0, 1.0]))
        agente.rede_alvo[-1].weight.zero_()
        agente.rede_alvo[-1].bias.copy_(torch.tensor([2.0, 7.0]))

    obs = np.array([2, 1, VERDE_NS, 5], dtype=np.int64)
    prox_obs = np.array([1, 1, TRANSICAO_NS_PARA_EW, 1], dtype=np.int64)
    transicao = (obs, ACAO_TROCAR, -4.0, prox_obs, terminated, truncated)
    lotes = []
    with agente.rede_online.register_forward_pre_hook(lambda _, entradas: lotes.append(entradas[0].shape)):
        for _ in range(639):
            assert agente.atualizar(*transicao) is None
        assert agente.passos_treino == 639
        assert agente.epsilon > 0.1
        assert lotes == []

        alvo_antes = [parametro.detach().clone() for parametro in agente.rede_alvo.parameters()]
        perda = agente.atualizar(*transicao)
        assert perda == pytest.approx((1.0 - alvo_esperado) ** 2)
        assert agente.passos_treino == 640
        assert agente.epsilon == pytest.approx(0.1)
        assert lotes == [(64, 4)]
        assert agente.rede_online[-1].bias[ACAO_TROCAR].item() != 1.0

        pares = zip(alvo_antes, agente.rede_online.parameters(), agente.rede_alvo.parameters())
        for anterior, online, alvo in pares:
            torch.testing.assert_close(alvo, 0.99 * anterior + 0.01 * online.detach())
            assert alvo.grad is None

        assert agente.atualizar(*transicao) is not None
        assert agente.epsilon == pytest.approx(0.1)
        assert lotes == [(64, 4), (64, 4)]


def test_dqn_treina_no_simulador_e_recarrega_para_avaliacao(tmp_path):
    env = CruzamentoEnv("equilibrado")
    obs, _ = env.reset(seed=42)
    obs_inicial = obs.copy()
    agente = DQN(total_passos_treino=645)

    for _ in range(645):
        acao = agente.escolher_acao(obs)
        prox_obs, recompensa, terminated, truncated, _ = env.step(acao)
        perda = agente.atualizar(obs, acao, recompensa, prox_obs, terminated, truncated)
        obs = prox_obs
        if terminated or truncated:
            obs, _ = env.reset()

    assert np.isfinite(perda)
    assert agente.passos_treino == 645
    assert agente.memoria[599][-1]

    caminho = tmp_path / "dqn.pt"
    pesos = {nome: peso.clone() for nome, peso in agente.rede_online.state_dict().items()}
    agente.salvar(caminho)
    politica = DQN.carregar(caminho)
    estado_antes = (politica.passos_treino, politica.epsilon, politica.rng.bit_generator.state)

    assert not politica.rede_online.training
    for estado in (obs_inicial, obs, agente.memoria[599][3]):
        assert politica.escolher_acao(estado) == agente.escolher_acao(estado, avaliar=True)
    with pytest.raises(RuntimeError, match="somente para avaliação"):
        politica.atualizar(obs, ACAO_MANTER, -4.0, obs, terminated=False)

    assert (politica.passos_treino, politica.epsilon, politica.rng.bit_generator.state) == estado_antes
    assert not politica.memoria
    for nome, peso in politica.rede_online.state_dict().items():
        torch.testing.assert_close(peso, pesos[nome])


def test_dqn_ajustado_restringe_pedidos_equivalentes_e_codifica_as_filas():
    agente = DQN(configuracao=ConfiguracaoDQN(gamma=0.95, double=True))
    with torch.no_grad():
        agente.rede_online[-1].weight.zero_()
        agente.rede_online[-1].bias.copy_(torch.tensor([1.0, 5.0]))

    estados_sem_escolha = (
        (VERDE_NS, VERDE_MIN - 1),
        (VERDE_EW, VERDE_MAX),
        (TRANSICAO_NS_PARA_EW, 1),
        (TRANSICAO_EW_PARA_NS, 3),
    )
    for fase, tempo in estados_sem_escolha:
        estado = np.array([2, 7, fase, tempo], dtype=np.int64)
        assert agente.escolher_acao(estado, avaliar=True) == ACAO_MANTER
        for _ in range(8):
            assert agente.escolher_acao(estado, avaliar=False) == ACAO_MANTER

    env = CruzamentoEnv(max_passos=1)
    estado, _ = env.reset(seed=1000)
    sucessor, recompensa, terminou, truncou, _ = env.step(ACAO_TROCAR)
    agente.atualizar(estado, ACAO_TROCAR, recompensa, sucessor, terminou, truncou)
    assert agente.memoria[0][1] == ACAO_MANTER

    entradas = []
    with agente.rede_online.register_forward_pre_hook(
        lambda _, argumentos: entradas.append(argumentos[0].detach().flatten())
    ):
        for fase, tempo in ((VERDE_NS, VERDE_MIN), (VERDE_EW, VERDE_MAX - 1)):
            estado = np.array([2, 7, fase, tempo], dtype=np.int64)
            assert agente.escolher_acao(estado, avaliar=True) == ACAO_TROCAR

    torch.testing.assert_close(entradas[0], torch.tensor([0.2, 0.7, 0.0, VERDE_MIN / 30, 0.0]))
    torch.testing.assert_close(entradas[1], torch.tensor([0.7, 0.2, 0.0, (VERDE_MAX - 1) / 30, 1.0]))


@pytest.mark.parametrize(
    "fase_sucessora,tempo_sucessor,valor_futuro",
    [(VERDE_EW, VERDE_MIN, 2.0), (TRANSICAO_NS_PARA_EW, 1, 7.0)],
    ids=["selecao-online", "acao-canonica"],
)
def test_dqn_ajustado_seleciona_na_online_e_avalia_na_alvo(fase_sucessora, tempo_sucessor, valor_futuro):
    agente = DQN(configuracao=ConfiguracaoDQN(gamma=0.95, double=True))
    with torch.no_grad():
        agente.rede_online[-1].weight.zero_()
        agente.rede_online[-1].bias.copy_(torch.tensor([1.0, 5.0]))
        agente.rede_alvo[-1].weight.zero_()
        agente.rede_alvo[-1].bias.copy_(torch.tensor([7.0, 2.0]))

    estado = np.array([2, 1, VERDE_NS, VERDE_MIN], dtype=np.int64)
    sucessor = np.array([1, 1, fase_sucessora, tempo_sucessor], dtype=np.int64)
    for _ in range(DQN_INICIO_ATUALIZACOES):
        perda = agente.atualizar(estado, ACAO_TROCAR, -4.0, sucessor, terminated=False, truncated=True)

    alvo = -4.0 + 0.95 * valor_futuro
    assert perda == pytest.approx((5.0 - alvo) ** 2)


def test_dqn_ajustado_recarrega_configuracao_e_preserva_leitura_do_checkpoint_legado(tmp_path):
    configuracao = ConfiguracaoDQN(gamma=0.95, double=True)
    ajustado = DQN(configuracao=configuracao)
    with torch.no_grad():
        ajustado.rede_online[-1].weight.zero_()
        ajustado.rede_online[-1].bias.copy_(torch.tensor([1.0, 5.0]))

    caminho_ajustado = tmp_path / "ajustado.pt"
    ajustado.salvar(caminho_ajustado)
    politica = DQN.carregar(caminho_ajustado)
    assert politica.configuracao == configuracao
    estado = np.array([2, 7, VERDE_EW, VERDE_MIN], dtype=np.int64)
    assert politica.escolher_acao(estado) == ACAO_TROCAR
    estado[3] = VERDE_MIN - 1
    assert politica.escolher_acao(estado) == ACAO_MANTER

    legado = DQN()
    with torch.no_grad():
        legado.rede_online[-1].weight.zero_()
        legado.rede_online[-1].bias.copy_(torch.tensor([1.0, 5.0]))
    caminho_legado = tmp_path / "legado.pt"
    torch.save(legado.rede_online.state_dict(), caminho_legado)
    assert DQN.carregar(caminho_legado).escolher_acao(estado) == ACAO_TROCAR


def test_dueling_centraliza_vantagens_e_recarrega_a_politica(tmp_path):
    configuracao = ConfiguracaoDQN(dueling=True)
    agente = DQN(configuracao=configuracao)
    estado = np.array([2, 7, VERDE_EW, VERDE_MIN], dtype=np.int64)
    sucessor = np.array([2, 7, TRANSICAO_EW_PARA_NS, 1], dtype=np.int64)
    transicao = (estado, ACAO_TROCAR, -4.0, sucessor, False)

    for _ in range(DQN_INICIO_ATUALIZACOES - 1):
        assert agente.atualizar(*transicao) is None
    assert np.isfinite(agente.atualizar(*transicao))
    assert agente.atualizar(*transicao) is None
    assert np.isfinite(agente.atualizar(*transicao))

    with torch.no_grad():
        agente.rede_online.valor.weight.zero_()
        agente.rede_online.valor.bias.fill_(9.0)
        agente.rede_online.vantagem.weight.zero_()
        agente.rede_online.vantagem.bias.copy_(torch.tensor([3.0, 7.0]))

    caminho = tmp_path / "dueling.pt"
    agente.salvar(caminho)
    politica = DQN.carregar(caminho)
    assert politica.configuracao == configuracao
    torch.testing.assert_close(politica.rede_online(torch.zeros(1, 6)), torch.tensor([[7.0, 11.0]]))
    assert politica.escolher_acao(estado) == ACAO_TROCAR


def test_controladores_e_q_learning_completam_episodio():
    controladores = [
        ("ciclo_fixo", CicloFixo("equilibrado")),
        ("maior_fila", MaiorFila()),
        ("q_learning", QLearning(total_passos_treino=600, seed=42)),
    ]

    chegadas_referencia = None
    for nome, agente in controladores:
        env = CruzamentoEnv("equilibrado")
        obs, _ = env.reset(seed=1000)
        chegadas = []

        for _ in range(600):
            acao = agente.escolher_acao(obs, avaliar=(nome != "q_learning"))
            prox_obs, recompensa, terminated, truncated, info = env.step(acao)
            if nome == "q_learning":
                agente.atualizar(obs, acao, recompensa, prox_obs, terminated, truncated)
            obs = prox_obs
            chegadas.append((info["chegou_ns"], info["chegou_ew"]))

        assert truncated
        resumo = env.resumo_episodio()
        assert resumo["fila_final_ns"] == resumo["chegadas_ns"] - resumo["atendidos_ns"]
        assert resumo["fila_final_ew"] == resumo["chegadas_ew"] - resumo["atendidos_ew"]

        if chegadas_referencia is None:
            chegadas_referencia = chegadas
        else:
            assert chegadas == chegadas_referencia


@pytest.mark.parametrize("tipo_agente", [QLearning, DQN], ids=["q_learning", "dqn"])
def test_avaliacao_completa_preserva_o_estado_de_treino(tipo_agente, monkeypatch):
    agente = tipo_agente(total_passos_treino=641, seed=42)
    env_treino = CruzamentoEnv("equilibrado", max_passos=641)
    treino = executar_episodio(env_treino, agente, treino=True, seed=42)
    assert treino["atualizacoes"] > 0
    assert agente.passos_treino == 641

    passos_antes = agente.passos_treino
    epsilon_antes = agente.epsilon
    rng_antes = agente.rng.bit_generator.state
    if isinstance(agente, DQN):
        online_antes = deepcopy(agente.rede_online.state_dict())
        alvo_antes = deepcopy(agente.rede_alvo.state_dict())
        memoria_antes = deepcopy(list(agente.memoria))
        otimizador_antes = deepcopy(agente.otimizador.state_dict())
    else:
        tabela_antes = deepcopy(agente.tabela_q)

    def falhar_em_atualizacao(*args, **kwargs):
        pytest.fail("O executor chamou atualizar() durante a avaliação.")

    monkeypatch.setattr(agente, "atualizar", falhar_em_atualizacao)
    env_avaliacao = CruzamentoEnv("equilibrado")
    avaliacao = executar_episodio(env_avaliacao, agente, treino=False, seed=1000)

    assert avaliacao["passos"] == 600
    assert avaliacao["truncated"] is True
    assert avaliacao["terminated"] is False
    assert avaliacao["atualizacoes"] == 0
    assert avaliacao["retorno"] == -avaliacao["espera_acumulada"]
    assert np.isfinite(avaliacao["duracao_segundos"])
    assert avaliacao["duracao_segundos"] >= 0

    assert agente.passos_treino == passos_antes
    assert agente.epsilon == epsilon_antes
    assert agente.rng.bit_generator.state == rng_antes
    if isinstance(agente, DQN):
        torch.testing.assert_close(agente.rede_online.state_dict(), online_antes, rtol=0, atol=0)
        torch.testing.assert_close(agente.rede_alvo.state_dict(), alvo_antes, rtol=0, atol=0)
        for antes, depois in zip(memoria_antes, agente.memoria, strict=True):
            np.testing.assert_array_equal(depois[0], antes[0])
            np.testing.assert_array_equal(depois[3], antes[3])
            assert depois[1:3] == antes[1:3]
            assert depois[4:] == antes[4:]
        torch.testing.assert_close(agente.otimizador.state_dict(), otimizador_antes, rtol=0, atol=0)
    else:
        assert agente.tabela_q == tabela_antes

