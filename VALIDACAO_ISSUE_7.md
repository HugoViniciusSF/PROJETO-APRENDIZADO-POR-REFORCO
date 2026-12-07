# Validação do painel da Issue 7

Em 7/12/2026, abri o [painel](painel/index.html) direto no Chrome 158.0.8127.108, com a rede desativada. O navegador carregou só os quatro arquivos locais. A reprodução leu os estados gravados, sem executar o simulador nem treinar agentes. [Commit testado (`a5a54a6`)](https://github.com/HugoViniciusSF/PROJETO-APRENDIZADO-POR-REFORCO/commit/a5a54a6a0d4ca2d20ec83b2a2996a40b34df22ae)

Gerei o `dados.js` a partir das [trajetórias da semente 1000](resultados/trajetorias_1000.json) e comparei com o [arquivo do painel](painel/dados.js). Os 744.399 bytes eram idênticos. Conferi 7.212 quadros, cobrindo quatro controladores em cada um dos três cenários. Em cada cenário, as chegadas por passo foram iguais para os quatro.

Nos três cenários, reproduzi, pausei, retomei e reiniciei os dois lados. A troca de controlador manteve o passo compartilhado. Troquei de cenário durante a reprodução e o painel voltou ao passo 0. Em Predomínio norte–sul, Ciclo fixo e DQN pararam no passo 600 após 61,5 segundos a 10×. As chegadas, filas, espera acumulada e sinais dos 601 quadros conferem com os registros.

As amostras abaixo mostram as filas, a espera acumulada em veículo-segundos e os sinais de cada controlador. A ordem dos eixos é N–S/L–O. No painel, ● é verde, ▲ é amarelo e ■ é vermelho.

| Cenário e passo | Chegadas | Ciclo fixo | DQN |
| --- | --- | --- | --- |
| Equilibrado, 8 | 0/1 | 0/4 · 13 · ●/■ | 1/4 · 14 · ■/■ |
| Predomínio norte–sul, 8 | 0/0 | 0/0 · 0 · ●/■ | 1/0 · 1 · ■/■ |
| Predomínio leste–oeste, 9 | 0/0 | 0/4 · 17 · ●/■ | 0/3 · 16 · ■/● |
| Predomínio norte–sul, 600 | 0/1 | 1/5 · 2.877 · ▲/■ | 4/5 · 3.734 · ●/■ |

Os 23 testes do simulador e dos agentes passaram com `.venv/bin/python -B -m pytest -q -p no:cacheprovider testes.py`.
