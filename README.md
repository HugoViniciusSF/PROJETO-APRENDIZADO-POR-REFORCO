# Semáforo Adaptativo com Q-learning e DQN

Projeto para avaliar agentes de aprendizado por reforço em um cruzamento semaforizado. A comparação inclui Q-learning tabular, DQN original, Double DQN e Dueling Double DQN. O ciclo fixo e a regra da maior fila são referências determinísticas.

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

O comando treina Q-learning e Dueling Double DQN do zero em cada um dos três cenários. Cada combinação usa a semente `42` e 200 episódios de 600 passos. O primeiro episódio inicializa o gerador de tráfego com a semente `42`, e a sequência continua nos demais. Os seis treinamentos somam 720.000 passos.

A seleção inicial dos ajustes usou as 12 sementes de validação de `2000` a `2011`. A etapa seguinte avaliou o Double DQN em `3000` a `3019` e motivou a adoção de Dueling. Depois de congelar a configuração, o teste final comparou as seis políticas em 40 sementes reservadas de `4000` a `4039`. A mesma semente produz as mesmas chegadas e direção inicial, passo a passo, para todos os controladores de um cenário. Os agentes treináveis usam os modelos do episódio 200, com exploração e atualizações desativadas.

O desvio padrão populacional (`ddof=0`) mede a dispersão entre os episódios de tráfego. Cada combinação de algoritmo e cenário tem um único treinamento.

- `resultados/resultados.json` contém configurações, versões, métricas por episódio e resumos do teste final. As métricas incluem espera acumulada, filas médias e finais por direção, veículos atendidos e retorno.
- `resultados/validacao_ajustes_dqn.json` registra os candidatos, hiperparâmetros e métricas por semente na validação inicial e na verificação de Dueling.
- `resultados/avaliacao_intermediaria_dqn.json` registra a comparação entre Double DQN e ciclo fixo que motivou o segundo ajuste.
- `resultados/modelos/` contém os seis modelos finais e os seis checkpoints das duas referências DQN (`*_dqn_original.pt` e `*_double_dqn.pt`).
- `resultados/curvas_treino.png` mostra o retorno por episódio de treino.
- `resultados/espera_avaliacao.png` compara a espera acumulada média na avaliação, com barras de desvio padrão.
- `resultados/trajetorias_1000.json` contém as 12 trajetórias da demonstração offline para a semente `1000`, fora do teste final.

## Ajustes no DQN

No DQN original, a rede-alvo escolhe e avalia a melhor ação do próximo estado. O Double DQN usa a rede online para escolher a ação e a rede-alvo para avaliá-la, como na Aula 19. Ambos usam rede com uma camada oculta de 64 unidades, ReLU, MSE, Adam, replay uniforme e atualização suave da rede-alvo.

Na versão ajustada, as entradas são as filas da via de referência e da via oposta divididas por 10, o indicador de transição, o tempo na fase dividido por 30 e a identidade da via de referência. A referência é a via atualmente verde ou a última via verde durante a transição. Nos estados em que a ação solicitada não altera o próximo estado, o agente usa a ação canônica `manter`. Essa convenção também vale na escolha da ação para o alvo de treinamento.

A taxa do Adam passou de 0,0001 para 0,0003, e a exploração caiu linearmente de 1 para 0,03 nos primeiros 60% dos passos de treino. Na triagem, foram comparados DQN ajustado com γ de 0,95 e Double DQN ajustado com γ de 0,99 e 0,95. O Double DQN com γ de 0,95 obteve a menor média de espera entre os três cenários de validação. Dois episódios com espera alta elevaram a média no predomínio leste–oeste na rodada seguinte.

A arquitetura Dueling, apresentada na Aula 19, estima o valor do estado e a vantagem de cada ação em saídas separadas. Ela combina essas estimativas em `Q(s,a) = V(s) + A(s,a) − média(A(s,·))`. A versão final inclui uma segunda camada oculta de 64 unidades, usa o indicador de escolha efetiva como sexta entrada, faz uma atualização a cada dois passos e reduz a exploração até 0,02. A escolha do alvo continua seguindo Double DQN.

A espera acumulada soma, a cada segundo simulado, o número de veículos que continuam nas filas após o atendimento e antes das novas chegadas. Sua unidade é veículo-segundo. O tempo de execução em CPU aparece separadamente no campo `duracao_segundos`.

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

O comando treina Q-learning e Dueling Double DQN por dez episódios de 600 passos no cenário equilibrado. Cada agente começa com a semente `42` e usa o mesmo horizonte de `epsilon` da execução principal, de 120.000 passos. O primeiro episódio de cada série também usa a semente `42` para o tráfego, cuja sequência continua nos episódios seguintes.

O comando grava tempos em segundos, versões, métricas por episódio e contagens de atualização em `resultados/piloto.json`. Cada execução substitui o registro pela rodada concluída mais recente.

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
- **DQN original** usa uma rede neural em PyTorch com replay e rede-alvo separada.
- **Double DQN ajustado** usa entradas relativas à fase e separa a seleção da ação no alvo de treino da avaliação dessa ação.
- **Dueling Double DQN** estima separadamente o valor do estado e as vantagens das ações, com o alvo Double DQN.

## Estrutura do projeto

```text
├── README.md
├── requirements.txt
├── simulador.py        # Ambiente Gymnasium, cenários e métricas
├── agentes.py          # Ciclo fixo, maior fila, Q-learning e variantes de DQN
├── experimentos.py     # Treino, avaliação e exportação
├── graficos.py         # Curvas de treino e comparação da espera
├── gerar_dados_painel.py # Dados de reprodução do painel
├── testes.py           # Testes automatizados do simulador e agentes
├── resultados/         # Dados consolidados, modelos e gráficos
├── painel/             # Painel offline em HTML, CSS e JavaScript
└── entregas/           # Relatório em PDF e slides da apresentação
```
