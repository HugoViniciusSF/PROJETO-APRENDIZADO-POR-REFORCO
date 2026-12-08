(() => {
  "use strict";

  const dados = window.DADOS_PAINEL;
  const interfacePainel = document.getElementById("interface");
  if (dados?.modelo_dqn !== "dueling_double_dqn" || !dados.cenarios
      || !Number.isInteger(dados.passos) || dados.passos < 1) {
    interfacePainel.hidden = true;
    const aviso = document.getElementById("erro-dados");
    aviso.textContent = "Os dados desta versão do painel não foram carregados. Reabra o painel atualizado ou gere o arquivo dados.js conforme o README.";
    aviso.hidden = false;
    return;
  }

  const cenario = document.getElementById("cenario");
  const velocidade = document.getElementById("velocidade");
  const reproduzir = document.getElementById("reproduzir");
  const passoAnterior = document.getElementById("passo-anterior");
  const proximoPasso = document.getElementById("proximo-passo");
  const estadoExibido = document.getElementById("estado-reproducao");
  const passoAtual = document.getElementById("passo-atual");
  const progresso = document.getElementById("progresso");
  const chegadasNs = document.getElementById("chegadas-ns");
  const chegadasEw = document.getElementById("chegadas-ew");
  const numeros = new Intl.NumberFormat("pt-BR");
  const duracaoMaximaTravessia = 780;

  const aspectos = {
    verde_ns: ["verde", "vermelho"],
    verde_ew: ["vermelho", "verde"],
    amarelo_ns: ["amarelo", "vermelho"],
    amarelo_ew: ["vermelho", "amarelo"],
    vermelho_geral: ["vermelho", "vermelho"],
  };
  const nomesSinais = { verde: "Verde", amarelo: "Amarelo", vermelho: "Vermelho" };
  const nomesEstados = {
    pronto: "Pronto",
    reproduzindo: "Em reprodução",
    pausado: "Pausado",
    concluido: "Concluído",
  };

  const modeloControlador = document.getElementById("modelo-controlador");
  const paineis = ["esquerdo", "direito"].map((lado) => {
    const cartao = document.querySelector(`[data-painel="${lado}"]`);
    cartao.append(modeloControlador.content.cloneNode(true));
    return {
      cartao,
      seletor: document.getElementById(`controlador-${lado}`),
      campos: Object.fromEntries(
        Array.from(cartao.querySelectorAll("[data-campo]"), (elemento) => [
          elemento.dataset.campo,
          elemento,
        ]),
      ),
      direcoes: ["ns", "ew"].map((direcao) => ({
        nome: direcao,
        luzes: cartao.querySelectorAll(`[data-sinal="${direcao}"]`),
        filaVisual: cartao.querySelector(`[data-veiculos="${direcao}"]`),
        carros: [],
        medida: null,
        visiveis: 0,
        restantes: 0,
        excedente: cartao.querySelector(`[data-excedente="${direcao}"]`),
        trajeto: cartao.querySelector(`[data-trajeto="${direcao}"]`),
        atendido: cartao.querySelector(`[data-atendido="${direcao}"]`),
      })),
    };
  });

  let passo = 0;
  let estado = "pronto";
  let temporizador;

  function formatarTempo(segundos) {
    const minutos = Math.floor(segundos / 60);
    return `${String(minutos).padStart(2, "0")}:${String(segundos % 60).padStart(2, "0")}`;
  }

  function reiniciarAnimacoes(elemento) {
    for (const animacao of elemento.getAnimations?.({ subtree: true }) ?? []) {
      animacao.currentTime = 0;
      animacao.play();
    }
  }

  function ajustarAvanco(direcao, visiveis) {
    const { comprimentoFila, comprimentoCarro, espaco } = direcao.medida;
    const deslocamentoCompleto = comprimentoCarro + espaco;
    const ocupado = visiveis * comprimentoCarro + Math.max(0, visiveis - 1) * espaco;
    const avanco = Math.min(deslocamentoCompleto, Math.max(0, comprimentoFila - ocupado));
    const separacao = deslocamentoCompleto - avanco;

    if (avanco !== direcao.avanco) {
      direcao.filaVisual.style.setProperty("--avanco-fila", `${avanco}px`);
      direcao.avanco = avanco;
    }
    if (separacao !== direcao.separacao) {
      direcao.trajeto.style.setProperty("--separacao-partida", `${separacao}px`);
      direcao.separacao = separacao;
    }
  }

  function renderizarFila(direcao, fila, medidaMudou = false) {
    const visiveis = Math.min(fila, direcao.medida.capacidade);
    if (medidaMudou || visiveis !== direcao.visiveis) ajustarAvanco(direcao, visiveis);
    const inicio = Math.min(direcao.visiveis, visiveis);
    const fim = Math.max(direcao.visiveis, visiveis);
    for (let posicao = inicio; posicao < fim; posicao += 1) {
      direcao.carros[posicao].hidden = posicao >= visiveis;
    }
    direcao.visiveis = visiveis;

    const restantes = fila - visiveis;
    if (restantes !== direcao.restantes) {
      direcao.excedente.hidden = restantes === 0;
      direcao.excedente.textContent = restantes ? `+${numeros.format(restantes)}` : "";
      direcao.restantes = restantes;
    }
  }

  function medirFila({ nome, filaVisual }) {
    const { width, height } = filaVisual.getBoundingClientRect();
    const comprimentoFila = nome === "ns" ? height : width;
    const estilo = getComputedStyle(filaVisual);
    const comprimentoCarro = Number.parseFloat(estilo.fontSize) || 0;
    const espaco = Number.parseFloat(estilo.gap) || 0;
    const capacidade = comprimentoCarro > 0 ? Math.floor((comprimentoFila + espaco) / (comprimentoCarro + espaco)) : 0;
    return { comprimentoFila, comprimentoCarro, espaco, capacidade };
  }

  function atualizarCapacidades() {
    const registro = dados.cenarios[cenario.value];
    const medidas = paineis.flatMap(({ seletor, direcoes }) => {
      const quadro = registro.controladores[seletor.value][passo];
      return direcoes.map((direcao) => ({
        direcao,
        fila: quadro[`fila_${direcao.nome}`],
        medida: medirFila(direcao),
      }));
    });

    for (const { direcao, fila, medida } of medidas) {
      const anterior = direcao.medida;
      if (
        anterior &&
        anterior.comprimentoFila === medida.comprimentoFila &&
        anterior.comprimentoCarro === medida.comprimentoCarro &&
        anterior.espaco === medida.espaco
      ) continue;
      direcao.medida = medida;
      for (let posicao = direcao.carros.length; posicao < medida.capacidade; posicao += 1) {
        const carro = document.createElement("span");
        carro.className = "carro";
        carro.hidden = true;
        direcao.filaVisual.append(carro);
        direcao.carros.push(carro);
      }
      renderizarFila(direcao, fila, true);
    }
  }

  function renderizar(duracaoTravessia = 0) {
    const registro = dados.cenarios[cenario.value];
    const [ns, ew] = registro.chegadas[passo];
    passoAtual.textContent = formatarTempo(passo);
    progresso.value = passo;
    passoAnterior.disabled = passo === 0;
    proximoPasso.disabled = passo === dados.passos;
    chegadasNs.textContent = numeros.format(ns);
    chegadasEw.textContent = numeros.format(ew);

    for (const { cartao, seletor, campos, direcoes } of paineis) {
      const quadro = registro.controladores[seletor.value][passo];
      const sinais = aspectos[quadro.sinal];
      campos.espera.textContent = numeros.format(quadro.espera_acumulada);
      cartao.style.setProperty("--duracao-travessia", `${duracaoTravessia}ms`);

      direcoes.forEach((direcao, indice) => {
        const { nome, luzes, filaVisual, trajeto, atendido } = direcao;
        const fila = quadro[`fila_${nome}`];
        const aspecto = sinais[indice];
        campos[`fila-${nome}`].textContent = numeros.format(fila);
        const sinal = campos[`sinal-${nome}`];
        sinal.textContent = nomesSinais[aspecto];
        sinal.dataset.estado = aspecto;
        for (const luz of luzes) luz.dataset.estado = aspecto;
        renderizarFila(direcao, fila);
        const passou = quadro[`atendido_${nome}`] === 1;
        const animar = passou && duracaoTravessia > 0;
        trajeto.hidden = !passou;
        trajeto.toggleAttribute("data-movimento", animar);
        filaVisual.toggleAttribute("data-avanco", animar);
        if (animar) {
          reiniciarAnimacoes(atendido);
          reiniciarAnimacoes(filaVisual);
        }
      });
    }
  }

  function mostrarEstado(novoEstado) {
    estado = novoEstado;
    estadoExibido.textContent = nomesEstados[estado];
    estadoExibido.dataset.estado = estado;
    reproduzir.textContent = estado === "reproduzindo" ? "Pausar" : "Reproduzir";
  }

  function agendarPasso() {
    const intervalo = 1000 / Number(velocidade.value);
    temporizador = setTimeout(() => {
      passo += 1;
      renderizar(Math.min(duracaoMaximaTravessia, intervalo * 0.9));
      if (passo === dados.passos) {
        mostrarEstado("concluido");
      } else {
        agendarPasso();
      }
    }, intervalo);
  }

  function moverPasso(deslocamento) {
    clearTimeout(temporizador);
    passo = Math.min(dados.passos, Math.max(0, passo + deslocamento));
    if (passo === 0) mostrarEstado("pronto");
    else if (passo === dados.passos) mostrarEstado("concluido");
    else mostrarEstado("pausado");
    renderizar(duracaoMaximaTravessia);
  }

  function reiniciar() {
    clearTimeout(temporizador);
    passo = 0;
    mostrarEstado("pronto");
    renderizar();
  }

  function atualizarSeletores() {
    const [esquerdo, direito] = paineis;
    for (const [{ seletor, campos }, outro] of [[esquerdo, direito], [direito, esquerdo]]) {
      for (const opcao of seletor.options) {
        opcao.disabled = opcao.value === outro.seletor.value;
      }
      campos.nome.textContent = seletor.selectedOptions[0].textContent;
    }
    renderizar();
  }

  reproduzir.addEventListener("click", () => {
    if (estado === "reproduzindo") {
      clearTimeout(temporizador);
      mostrarEstado("pausado");
      return;
    }
    if (estado === "concluido") {
      passo = 0;
      renderizar();
    }
    mostrarEstado("reproduzindo");
    agendarPasso();
  });

  document.getElementById("reiniciar").addEventListener("click", reiniciar);
  passoAnterior.addEventListener("click", () => moverPasso(-1));
  proximoPasso.addEventListener("click", () => moverPasso(1));
  cenario.addEventListener("change", reiniciar);
  velocidade.addEventListener("change", () => {
    if (estado === "reproduzindo") {
      clearTimeout(temporizador);
      agendarPasso();
    }
  });
  for (const { seletor } of paineis) {
    seletor.addEventListener("change", atualizarSeletores);
  }

  progresso.max = dados.passos;
  document.getElementById("passo-total").textContent = formatarTempo(dados.passos);
  document.getElementById("semente").textContent = String(dados.semente);
  atualizarCapacidades();
  if (typeof ResizeObserver === "function") {
    const observador = new ResizeObserver(atualizarCapacidades);
    for (const { direcoes } of paineis) {
      for (const { filaVisual } of direcoes) observador.observe(filaVisual);
    }
  } else {
    window.addEventListener("resize", atualizarCapacidades);
  }
  mostrarEstado("pronto");
  atualizarSeletores();
})();
