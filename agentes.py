import json
from collections import deque
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from simulador import ACAO_MANTER, ACAO_TROCAR, CENARIOS, VERDE_EW, VERDE_NS


EPSILON_INICIAL = 1.0
EPSILON_FINAL = 0.1
FRACAO_DECAIMENTO_EPSILON = 0.8
DQN_INICIO_ATUALIZACOES = 640
DQN_TAMANHO_LOTE = 64


def chave_estado(obs):
    # Converte a observação NumPy em tupla inteira para indexar a tabela Q.
    return (int(obs[0]), int(obs[1]), int(obs[2]), int(obs[3]))


def calcular_epsilon_linear(
    passo,
    total_passos,
    epsilon_inicial=EPSILON_INICIAL,
    epsilon_final=EPSILON_FINAL,
    fracao_decaimento=FRACAO_DECAIMENTO_EPSILON,
):
    # Reduz epsilon linearmente nos primeiros 80% do treino e fixa o valor final.
    passos_decaimento = max(int(total_passos * fracao_decaimento), 1)
    progresso = min(1.0, passo / passos_decaimento)
    return float(epsilon_inicial + progresso * (epsilon_final - epsilon_inicial))


class CicloFixo:
    # Alterna as direções usando tempos fixos de verde definidos por cenário.

    def __init__(self, cenario="equilibrado", verde_ns=None, verde_ew=None):
        if cenario not in CENARIOS:
            opcoes = ", ".join(CENARIOS)
            raise ValueError(f"Cenário desconhecido: {cenario!r}. Use uma das opções: {opcoes}.")

        config = CENARIOS[cenario]
        self.verde_ns = int(config["verde_fixo_ns"] if verde_ns is None else verde_ns)
        self.verde_ew = int(config["verde_fixo_ew"] if verde_ew is None else verde_ew)

    def escolher_acao(self, obs, avaliar=True):
        fase = int(obs[2])
        tempo = int(obs[3])

        if fase == VERDE_NS and tempo >= self.verde_ns:
            return ACAO_TROCAR
        if fase == VERDE_EW and tempo >= self.verde_ew:
            return ACAO_TROCAR
        return ACAO_MANTER


class MaiorFila:
    # Pede troca quando a fila no vermelho supera a fila no verde.

    def escolher_acao(self, obs, avaliar=True):
        q_ns = int(obs[0])
        q_ew = int(obs[1])
        fase = int(obs[2])

        if fase == VERDE_NS:
            return ACAO_TROCAR if q_ew > q_ns else ACAO_MANTER
        if fase == VERDE_EW:
            return ACAO_TROCAR if q_ns > q_ew else ACAO_MANTER
        return ACAO_MANTER


class QLearning:
    # Agente Q-learning tabular com tabela esparsa e política epsilon-greedy.

    def __init__(
        self,
        alpha=0.1,
        gamma=0.99,
        epsilon_inicial=EPSILON_INICIAL,
        epsilon_final=EPSILON_FINAL,
        total_passos_treino=120000,
        seed=42,
    ):
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon_inicial = float(epsilon_inicial)
        self.epsilon_final = float(epsilon_final)
        self.total_passos_treino = int(total_passos_treino)
        self.epsilon = self.epsilon_inicial
        self.passos_treino = 0
        self._somente_avaliacao = False

        # Gerador próprio para manter a exploração separada do tráfego do ambiente.
        self.rng = np.random.default_rng(int(seed))
        # Dicionário comum evita criar chaves novas durante a avaliação.
        self.tabela_q = {}

    def escolher_acao(self, obs, avaliar=False):
        if not (avaliar or self._somente_avaliacao) and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, 2))

        valores = self.tabela_q.get(chave_estado(obs))
        if valores is None:
            return ACAO_MANTER
        # Em empate entre as ações, retorna 0 para manter a fase.
        return ACAO_TROCAR if valores[1] > valores[0] else ACAO_MANTER

    def atualizar(self, obs, acao, recompensa, prox_obs, terminated, truncated=False):
        if self._somente_avaliacao:
            raise RuntimeError("A política carregada é somente para avaliação.")

        estado = chave_estado(obs)
        prox_estado = chave_estado(prox_obs)
        acao = int(acao)

        valores_atual = self.tabela_q.setdefault(estado, [0.0, 0.0])
        valores_prox = self.tabela_q.get(prox_estado, [0.0, 0.0])

        # Preserva o valor futuro em truncamento; zera somente em término natural.
        valor_futuro = 0.0 if terminated else max(valores_prox)
        alvo = float(recompensa) + self.gamma * valor_futuro
        erro_td = alvo - valores_atual[acao]
        valores_atual[acao] += self.alpha * erro_td

        self.passos_treino += 1
        self.epsilon = calcular_epsilon_linear(
            self.passos_treino,
            self.total_passos_treino,
            self.epsilon_inicial,
            self.epsilon_final,
        )
        return float(erro_td)

    def salvar(self, caminho):
        # Salva os parâmetros e a tabela Q aprendida em JSON.
        dados = {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_inicial": self.epsilon_inicial,
            "epsilon_final": self.epsilon_final,
            "total_passos_treino": self.total_passos_treino,
            "passos_treino": self.passos_treino,
            "tabela_q": [
                [estado[0], estado[1], estado[2], estado[3], valores[0], valores[1]]
                for estado, valores in self.tabela_q.items()
            ],
        }
        with open(caminho, "w", encoding="utf-8") as arquivo:
            json.dump(dados, arquivo, ensure_ascii=False)

    @classmethod
    def carregar(cls, caminho, seed=42):
        # Carrega uma tabela Q salva em JSON para uso em avaliação.
        with open(caminho, "r", encoding="utf-8") as arquivo:
            dados = json.load(arquivo)

        agente = cls(
            alpha=dados["alpha"],
            gamma=dados["gamma"],
            epsilon_inicial=dados["epsilon_inicial"],
            epsilon_final=dados["epsilon_final"],
            total_passos_treino=dados["total_passos_treino"],
            seed=seed,
        )
        agente.epsilon = float(dados["epsilon"])
        agente.passos_treino = int(dados["passos_treino"])
        agente.tabela_q = {
            (int(item[0]), int(item[1]), int(item[2]), int(item[3])): [float(item[4]), float(item[5])]
            for item in dados["tabela_q"]
        }
        agente._somente_avaliacao = True
        return agente


class DQN:
    # Agente DQN em CPU com memória de repetição e atualização suave da rede alvo.

    def __init__(self, total_passos_treino=120000, seed=42):
        self.total_passos_treino = int(total_passos_treino)
        self.passos_treino = 0
        self.epsilon = EPSILON_INICIAL
        self.gamma = 0.99
        self.tau = 0.01
        self.rng = np.random.default_rng(int(seed))
        self.memoria = deque(maxlen=10_000)
        self._somente_avaliacao = False

        # Inicializa a rede com a semente do agente e restaura o gerador global do PyTorch.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            self.rede_online = nn.Sequential(
                nn.Linear(4, 64, device="cpu", dtype=torch.float32),
                nn.ReLU(),
                nn.Linear(64, 2, device="cpu", dtype=torch.float32),
            )
        self.rede_alvo = deepcopy(self.rede_online).requires_grad_(False).eval()
        self.otimizador = torch.optim.Adam(self.rede_online.parameters(), lr=1e-4)

    def escolher_acao(self, obs, avaliar=False):
        if not (avaliar or self._somente_avaliacao) and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, 2))

        with torch.no_grad():
            estado = torch.tensor(np.asarray(obs).tolist(), dtype=torch.float32, device="cpu")
            return int(self.rede_online(estado).argmax().item())

    def atualizar(self, obs, acao, recompensa, prox_obs, terminated, truncated=False):
        # Guarda a transição e devolve a perda após cada passo de otimização.
        if self._somente_avaliacao:
            raise RuntimeError("A política carregada é somente para avaliação.")

        acao = int(acao)
        if acao not in (ACAO_MANTER, ACAO_TROCAR):
            raise ValueError(f"Ação inválida: {acao!r}. Use 0 (manter) ou 1 (trocar).")

        self.memoria.append((
            np.array(obs, dtype=np.float32),
            acao,
            float(recompensa),
            np.array(prox_obs, dtype=np.float32),
            bool(terminated),
            bool(truncated),
        ))
        self.passos_treino += 1
        self.epsilon = calcular_epsilon_linear(self.passos_treino, self.total_passos_treino)

        if self.passos_treino < DQN_INICIO_ATUALIZACOES:
            return None
        return self._treinar_lote()

    def _treinar_lote(self):
        indices = self.rng.choice(len(self.memoria), size=DQN_TAMANHO_LOTE, replace=False)
        lote = [self.memoria[indice] for indice in indices]
        obs, acoes, recompensas, prox_obs, terminados, _ = zip(*lote)

        # Listas mantêm a conversão compatível com versões do PyTorch anteriores ao NumPy 2.
        estados = torch.tensor([estado.tolist() for estado in obs], dtype=torch.float32, device="cpu")
        proximos_estados = torch.tensor(
            [estado.tolist() for estado in prox_obs], dtype=torch.float32, device="cpu"
        )
        acoes = torch.tensor(acoes, dtype=torch.long, device="cpu").unsqueeze(1)
        recompensas = torch.tensor(recompensas, dtype=torch.float32, device="cpu")
        terminados = torch.tensor(terminados, dtype=torch.bool, device="cpu")

        valores = self.rede_online(estados).gather(1, acoes).squeeze(1)
        with torch.no_grad():
            # Truncamento encerra a coleta do episódio, mas preserva o valor futuro.
            valor_futuro = self.rede_alvo(proximos_estados).amax(dim=1)
            alvos = recompensas + self.gamma * valor_futuro.masked_fill(terminados, 0.0)

        perda = nn.functional.mse_loss(valores, alvos)
        self.otimizador.zero_grad()
        perda.backward()
        self.otimizador.step()

        with torch.no_grad():
            for alvo, online in zip(self.rede_alvo.parameters(), self.rede_online.parameters()):
                alvo.lerp_(online, self.tau)
        return perda.item()

    def salvar(self, caminho):
        # Salva os pesos da política aprendida para avaliação.
        torch.save(self.rede_online.state_dict(), caminho)

    @classmethod
    def carregar(cls, caminho):
        # Carrega os pesos em CPU e disponibiliza a política somente para avaliação.
        pesos = torch.load(caminho, map_location="cpu", weights_only=True)
        agente = cls()
        agente.rede_online.load_state_dict(pesos)
        agente.rede_online.requires_grad_(False).eval()
        agente.rede_alvo.load_state_dict(pesos)
        agente._somente_avaliacao = True
        return agente
