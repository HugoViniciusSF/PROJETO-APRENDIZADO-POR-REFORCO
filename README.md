# Semáforo Adaptativo com Q-learning e DQN

Projeto para avaliar se agentes de aprendizado por reforço (Q-learning tabular e DQN) reduzem as filas e o tempo de espera em um cruzamento semaforizado em comparação com o ciclo fixo e a regra da maior fila.

## Ambiente e testes

Na raiz do repositório, crie o ambiente virtual com Python 3.12 ou troque `python3.12` por `python3.11` se essa for a versão instalada.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
pytest -q testes.py
```

## Execução dos experimentos em CPU

Na raiz do repositório, rode o comando abaixo após instalar as dependências.

```sh
.venv/bin/python experimentos.py
```

O comando treina Q-learning e DQN do zero em cada um dos três cenários. Cada combinação usa a semente `42` e 200 episódios de 600 passos. O primeiro episódio inicializa o gerador de tráfego com a semente `42`, e a sequência continua nos demais. Os seis treinamentos somam 720.000 passos.

Cada cenário é avaliado com quatro controladores e as sementes `1000` a `1019`. A mesma semente produz as mesmas chegadas, passo a passo, para os quatro controladores de um cenário. Q-learning e DQN usam os modelos finais salvos, com exploração e atualizações desativadas.

O desvio padrão populacional (`ddof=0`) mede a dispersão entre os vinte episódios de tráfego de cada avaliação. Cada combinação de algoritmo e cenário tem um único treinamento.

- `resultados/resultados.json` contém configurações, versões, métricas por episódio e resumos da avaliação. As métricas incluem espera acumulada, filas médias e finais por direção, veículos atendidos e retorno.
- `resultados/modelos/` contém os seis modelos finais usados na avaliação.
- `resultados/curvas_treino.png` mostra o retorno por episódio de treino.
- `resultados/espera_avaliacao.png` compara a espera acumulada média na avaliação, com barras de desvio padrão.
- `resultados/trajetorias_1000.json` contém as 12 trajetórias para a semente `1000`, escolhida no protocolo antes de observar os resultados.

## Demonstração offline

Abra [`painel/index.html`](painel/index.html) diretamente no navegador. O painel lê os dados do episódio com semente `1000` em `painel/dados.js` e funciona offline, sem servidor.

Selecione um dos três cenários e dois controladores diferentes. Os dois lados seguem o mesmo relógio e as mesmas chegadas de veículos. O painel exibe as filas por direção, a espera acumulada e os sinais com cores e símbolos a partir dos estados gravados.

Use **Reproduzir**, **Pausar** e **Reiniciar** para controlar os dois lados juntos. **Passo anterior** e **Próximo passo** pausam a reprodução automática, se estiver ativa, e movem os dois lados um passo juntos. O episódio completo leva 1 minuto na velocidade padrão de **10×** e 10 minutos a **1×**.

Quando um passo registra um veículo atendido, o carro parte da linha de retenção, atravessa o cruzamento e segue pela via de saída. O traço indica o percurso naquele passo. Use **1×** ou os botões de passo para acompanhar a travessia. Cada via desenha tantos veículos da fila quanto couberem no espaço disponível. Se houver veículos que não cabem, o indicador `+N` mostra quantos ficaram fora do desenho.

Quando `resultados/trajetorias_1000.json` mudar, gere novamente `painel/dados.js` com este comando na raiz do repositório.

```sh
python3 gerar_dados_painel.py
```

## Piloto em CPU

Com a `.venv` ativa, rode na raiz do repositório.

```sh
python experimentos.py --piloto
```

O comando treina Q-learning e DQN por dez episódios de 600 passos no cenário equilibrado. Cada agente começa com a semente `42` e usa o mesmo horizonte de `epsilon` da execução principal, de 120.000 passos. O primeiro episódio de cada série também usa a semente `42` para o tráfego, cuja sequência continua nos episódios seguintes.

O comando grava tempos em segundos, versões, métricas por episódio e contagens de atualização em `resultados/piloto.json`. Cada execução substitui o registro pela rodada concluída mais recente.

Os hiperparâmetros foram mantidos após o piloto.

## Como funciona a simulação

O ambiente segue a API do Gymnasium para modelar um cruzamento com duas filas, norte-sul e leste-oeste:

- **Tempo:** passos de 1 segundo em episódios de 600 segundos.
- **Sinais:** verde entre 5 e 30 segundos, com transição fixa de 2 segundos de amarelo e 1 segundo de vermelho geral sem saída de veículos.
- **Atendimento:** até 1 veículo por segundo na direção aberta.
- **Ações:** manter a fase atual ou pedir troca, respeitando os tempos mínimo, máximo e de transição.
- **Estado e recompensa:** o agente observa o tamanho das duas filas, a fase atual e o tempo nessa fase, e recebe como recompensa a soma negativa das filas a cada segundo.

## Cenários de tráfego

Os testes cobrem três cenários com chegadas independentes de veículos por segundo:

| Cenário | Norte-Sul | Leste-Oeste |
| --- | ---: | ---: |
| Equilibrado | 0,30 | 0,30 |
| Predomínio norte-sul | 0,50 | 0,15 |
| Predomínio leste-oeste | 0,15 | 0,50 |

## Métodos comparados

- **Ciclo fixo** usa verdes norte-sul/leste-oeste de 15/15 segundos no cenário equilibrado, 25/10 no predomínio norte-sul e 10/25 no predomínio leste-oeste.
- **Maior fila:** troca a fase sempre que a fila no vermelho supera a do verde dentro dos limites de tempo.
- **Q-learning:** versão tabular esparsa sobre o estado exato.
- **DQN:** rede neural em PyTorch com replay buffer e rede-alvo separada.

## Estrutura do projeto

```text
├── README.md
├── requirements.txt
├── simulador.py        # Ambiente Gymnasium, cenários e métricas
├── agentes.py          # Ciclo fixo, maior fila, Q-learning e DQN
├── experimentos.py     # Treino, avaliação e exportação
├── graficos.py         # Curvas de treino e comparação da espera
├── gerar_dados_painel.py # Dados de reprodução do painel
├── testes.py           # Testes automatizados do simulador e agentes
├── resultados/         # Dados consolidados, modelos e gráficos
├── painel/             # Painel offline em HTML, CSS e JavaScript
└── entregas/           # Relatório em PDF e slides da apresentação
```
