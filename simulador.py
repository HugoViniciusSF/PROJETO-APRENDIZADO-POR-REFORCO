import gymnasium as gym
from gymnasium import spaces
import numpy as np


# Fases explícitas permitem saber qual direção abre após a transição.
VERDE_NS = 0
TRANSICAO_NS_PARA_EW = 1
VERDE_EW = 2
TRANSICAO_EW_PARA_NS = 3

ACAO_MANTER = 0
ACAO_TROCAR = 1

VERDE_MIN = 5
VERDE_MAX = 30
DURACAO_AMARELO = 2
DURACAO_VERMELHO_GERAL = 1
DURACAO_TRANSICAO = DURACAO_AMARELO + DURACAO_VERMELHO_GERAL
MAX_PASSOS_PADRAO = 600

CENARIOS = {
    "equilibrado": {"p_ns": 0.30, "p_ew": 0.30, "verde_fixo_ns": 15, "verde_fixo_ew": 15},
    "predominio_ns": {"p_ns": 0.50, "p_ew": 0.15, "verde_fixo_ns": 25, "verde_fixo_ew": 10},
    "predominio_ew": {"p_ns": 0.15, "p_ew": 0.50, "verde_fixo_ns": 10, "verde_fixo_ew": 25},
}


def pode_escolher_troca(fase, tempo):
    return fase in (VERDE_NS, VERDE_EW) and VERDE_MIN <= tempo < VERDE_MAX


class CruzamentoEnv(gym.Env):
    # Ambiente Gymnasium de um cruzamento com duas filas (NS e EW).
    #
    # Observação: vetor int64 [q_ns, q_ew, fase, tempo_na_fase].
    # Ações: 0 = pedir manutenção da fase, 1 = pedir troca.

    metadata = {"render_modes": []}

    def __init__(self, cenario="equilibrado", p_ns=None, p_ew=None, max_passos=MAX_PASSOS_PADRAO):
        super().__init__()
        if cenario not in CENARIOS:
            opcoes = ", ".join(CENARIOS)
            raise ValueError(f"Cenário desconhecido: {cenario!r}. Use uma das opções: {opcoes}.")

        config = CENARIOS[cenario]
        self.cenario = cenario
        self.p_ns = float(config["p_ns"] if p_ns is None else p_ns)
        self.p_ew = float(config["p_ew"] if p_ew is None else p_ew)
        self.max_passos = int(max_passos)

        self.action_space = spaces.Discrete(2)
        max_int = int(np.iinfo(np.int64).max)
        self.observation_space = spaces.Box(
            low=np.array([0, 0, VERDE_NS, 0], dtype=np.int64),
            high=np.array([max_int, max_int, TRANSICAO_EW_PARA_NS, VERDE_MAX], dtype=np.int64),
            dtype=np.int64,
        )

        # Gerador exclusivo para as chegadas, isolado da exploração dos agentes.
        self._rng_trafego = None
        self._ultima_fase_inicial = None
        self._zerar_estado(VERDE_NS)

    def _zerar_estado(self, fase_inicial):
        self.q_ns = 0
        self.q_ew = 0
        self.fase = fase_inicial
        self.tempo_na_fase = 0
        self.passo_atual = 0

        self.espera_acumulada = 0
        self.soma_fila_ns = 0
        self.soma_fila_ew = 0
        self.atendidos_ns = 0
        self.atendidos_ew = 0
        self.chegadas_ns = 0
        self.chegadas_ew = 0
        self.trocas = 0
        self.retorno_acumulado = 0.0

    def _escolher_fase_inicial(self, seed, options):
        if options and "fase_inicial" in options:
            fase = int(options["fase_inicial"])
            if fase not in (VERDE_NS, VERDE_EW):
                raise ValueError("fase_inicial deve ser VERDE_NS (0) ou VERDE_EW (2).")
            return fase

        # Com semente explícita, a direção inicial segue a semente para reproduzir a mesma partida.
        if seed is not None:
            return VERDE_NS if int(seed) % 2 == 0 else VERDE_EW

        # Sem nova semente entre episódios de treino, alterna a direção inicial.
        return VERDE_EW if self._ultima_fase_inicial == VERDE_NS else VERDE_NS

    def _observacao(self):
        return np.array([self.q_ns, self.q_ew, self.fase, self.tempo_na_fase], dtype=np.int64)

    def sinal_atual(self):
        # Retorna o aspecto visível do semáforo (verde, amarelo ou vermelho geral).
        if self.fase == VERDE_NS:
            return "verde_ns"
        if self.fase == VERDE_EW:
            return "verde_ew"
        if self.tempo_na_fase <= DURACAO_AMARELO:
            return "amarelo_ns" if self.fase == TRANSICAO_NS_PARA_EW else "amarelo_ew"
        return "vermelho_geral"

    def resumo_episodio(self):
        # Retorna as métricas acumuladas do episódio.
        divisor = max(self.passo_atual, 1)
        return {
            "cenario": self.cenario,
            "passos": self.passo_atual,
            "espera_acumulada": int(self.espera_acumulada),
            "retorno": float(self.retorno_acumulado),
            "fila_media_ns": float(self.soma_fila_ns / divisor),
            "fila_media_ew": float(self.soma_fila_ew / divisor),
            "fila_final_ns": int(self.q_ns),
            "fila_final_ew": int(self.q_ew),
            "atendidos_ns": int(self.atendidos_ns),
            "atendidos_ew": int(self.atendidos_ew),
            "chegadas_ns": int(self.chegadas_ns),
            "chegadas_ew": int(self.chegadas_ew),
            "trocas": int(self.trocas),
        }

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        if seed is not None:
            self._rng_trafego = np.random.default_rng(int(seed))
        elif self._rng_trafego is None:
            self._rng_trafego = np.random.default_rng(int(self.np_random.integers(0, 2**31 - 1)))

        fase_inicial = self._escolher_fase_inicial(seed, options)
        self._ultima_fase_inicial = fase_inicial
        self._zerar_estado(fase_inicial)

        info = {"passo": 0, "fase": self.fase, "sinal": self.sinal_atual()}
        return self._observacao(), info

    def _atualizar_fase(self, acao):
        # Restrições de tempo ficam no ambiente; o agente aprende usando a ação solicitada.
        if self.fase in (VERDE_NS, VERDE_EW):
            forcar_troca = self.tempo_na_fase >= VERDE_MAX
            aceitar_troca = acao == ACAO_TROCAR and pode_escolher_troca(self.fase, self.tempo_na_fase)
            if forcar_troca or aceitar_troca:
                self.fase = TRANSICAO_NS_PARA_EW if self.fase == VERDE_NS else TRANSICAO_EW_PARA_NS
                self.tempo_na_fase = 1
                self.trocas += 1
            else:
                self.tempo_na_fase += 1
            return

        if self.tempo_na_fase < DURACAO_TRANSICAO:
            self.tempo_na_fase += 1
        else:
            self.fase = VERDE_EW if self.fase == TRANSICAO_NS_PARA_EW else VERDE_NS
            self.tempo_na_fase = 1

    def step(self, action):
        if self._rng_trafego is None:
            raise RuntimeError("Chame reset() antes de chamar step().")

        acao = int(action)
        if acao not in (ACAO_MANTER, ACAO_TROCAR):
            raise ValueError(f"Ação inválida: {action!r}. Use 0 (manter) ou 1 (trocar).")

        # 1. Aplicar regra da fase e pedido recebido.
        self._atualizar_fase(acao)

        # 2. Atender até 1 veículo na direção com verde.
        atendido_ns = 0
        atendido_ew = 0
        if self.fase == VERDE_NS and self.q_ns > 0:
            self.q_ns -= 1
            atendido_ns = 1
            self.atendidos_ns += 1
        elif self.fase == VERDE_EW and self.q_ew > 0:
            self.q_ew -= 1
            atendido_ew = 1
            self.atendidos_ew += 1

        # 3. Contabilizar a espera do intervalo e calcular a recompensa.
        espera_no_passo = self.q_ns + self.q_ew
        self.soma_fila_ns += self.q_ns
        self.soma_fila_ew += self.q_ew
        self.espera_acumulada += espera_no_passo

        reward = -float(espera_no_passo)
        self.retorno_acumulado += reward

        # 4. Acrescentar novas chegadas independentes ao final do passo.
        chegou_ns = int(self._rng_trafego.random() < self.p_ns)
        chegou_ew = int(self._rng_trafego.random() < self.p_ew)
        self.q_ns += chegou_ns
        self.q_ew += chegou_ew
        self.chegadas_ns += chegou_ns
        self.chegadas_ew += chegou_ew

        self.passo_atual += 1
        terminated = False
        truncated = self.passo_atual >= self.max_passos

        info = {
            "passo": self.passo_atual,
            "fase": self.fase,
            "sinal": self.sinal_atual(),
            "tempo_na_fase": self.tempo_na_fase,
            "atendido_ns": atendido_ns,
            "atendido_ew": atendido_ew,
            "chegou_ns": chegou_ns,
            "chegou_ew": chegou_ew,
            "espera_no_passo": espera_no_passo,
            "espera_acumulada": self.espera_acumulada,
        }
        return self._observacao(), reward, terminated, truncated, info
