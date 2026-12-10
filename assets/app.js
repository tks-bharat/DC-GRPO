"use strict";

(() => {
  const root = document.documentElement;
  const data = globalThis.DC_GRPO_DATA;
  const svgNS = "http://www.w3.org/2000/svg";
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const systemTheme = matchMedia("(prefers-color-scheme: dark)");
  const motionButton = document.querySelector("#motion-toggle");
  const themeButton = document.querySelector("#theme-toggle");
  const autoButton = document.querySelector("#auto-beta");
  const betaInput = document.querySelector("#beta");
  const figures = [...document.querySelectorAll(".animated-figure")];
  document.querySelectorAll("#beta-explorer output").forEach(output => output.setAttribute("aria-live", "off"));
  let pausedByUser = false;
  let themeChosen = false;
  let autoBeta = true;
  let demoStep = 0;
  const demoValues = [0, 0.5, -0.5];

  /* ---------- Theme ---------- */
  function updateTheme(theme) {
    root.dataset.theme = theme;
    document.querySelector('meta[name="theme-color"]').content = theme === "dark" ? "#0a0c11" : "#fbfbfc";
    const label = theme === "dark" ? "Switch to light mode" : "Switch to dark mode";
    themeButton.setAttribute("aria-label", label);
    themeButton.title = label;
  }
  themeButton.addEventListener("click", () => {
    themeChosen = true;
    const theme = root.dataset.theme === "dark" ? "light" : "dark";
    updateTheme(theme);
    try {
      localStorage.setItem("dc-grpo-theme", theme);
    } catch (error) {
      if (!(error instanceof DOMException)) throw error;
      console.warn("Could not save your theme preference; it applies for this visit only.", error.name);
      themeButton.title += " (preference cannot be saved in this browser)";
    }
  });
  systemTheme.addEventListener("change", event => {
    let saved = null;
    try {
      saved = localStorage.getItem("dc-grpo-theme");
    } catch (error) {
      if (!(error instanceof DOMException)) throw error;
      console.warn("Theme preference storage cannot be read.", error.name);
    }
    if (!themeChosen && saved !== "light" && saved !== "dark") updateTheme(event.matches ? "dark" : "light");
  });
  updateTheme(root.dataset.theme);

  /* ---------- Motion ---------- */
  function isPaused() {
    return pausedByUser || reduceMotion.matches;
  }
  function syncMotion() {
    const paused = isPaused();
    root.classList.toggle("motion-paused", paused);
    motionButton.setAttribute("aria-pressed", String(paused));
    motionButton.setAttribute("aria-label", paused ? "Resume animations" : "Pause animations");
    motionButton.title = reduceMotion.matches ? "Your system reduced-motion preference is enabled" : paused ? "Resume animations" : "Pause animations";
    motionButton.disabled = reduceMotion.matches;
    document.querySelector("#motion-icon").textContent = paused ? "▷" : "Ⅱ";
    autoButton.disabled = paused;
    processAutoButton.disabled = paused;
  }
  motionButton.addEventListener("click", () => {
    pausedByUser = !pausedByUser;
    syncMotion();
  });
  reduceMotion.addEventListener("change", syncMotion);
  document.addEventListener("visibilitychange", syncMotion);

  const observer = new IntersectionObserver(entries => {
    entries.forEach(entry => {
      const visible = entry.intersectionRatio >= 0.18 || entry.intersectionRect.height >= innerHeight * 0.35;
      entry.target.classList.toggle("is-active", entry.isIntersecting && visible);
    });
  }, {threshold: [0, 0.05, 0.1, 0.18, 0.3, 0.5]});
  figures.forEach(figure => observer.observe(figure));
  const canAnimate = figure => !isPaused() && !document.hidden && figure.classList.contains("is-active");

  /* ---------- SVG helper ---------- */
  function element(tag, attributes = {}, text) {
    const node = document.createElementNS(svgNS, tag);
    Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function add(parent, tag, attributes, text) {
    return parent.appendChild(element(tag, attributes, text));
  }
  function addTitle(node, text) {
    add(node, "title", {}, text);
    return node;
  }
  const signed = (value, digits) => `${value < 0 ? "−" : value > 0 ? "+" : ""}${Math.abs(value).toFixed(digits)}`;
  const plain = (value, digits) => `${value < 0 ? "−" : ""}${Math.abs(value).toFixed(digits)}`;
  const delay = seconds => `--d:${seconds.toFixed(2)}s`;
  function scale(domain, range) {
    return value => range[0] + (value - domain[0]) / (domain[1] - domain[0]) * (range[1] - range[0]);
  }

  /* ---------- Process: one continuous path ---------- */
  const processFigure = document.querySelector("#process");
  const rail = processFigure.querySelector(".process-rail");
  const stages = [...processFigure.querySelectorAll(".process-stage")];
  const details = [...processFigure.querySelectorAll(".process-detail")];
  const processAutoButton = document.querySelector("#process-auto");
  let currentStage = 0;
  let autoProcess = true;

  function setStage(index) {
    currentStage = index;
    rail.style.setProperty("--p", String(index / (stages.length - 1)));
    processFigure.dataset.stage = String(index);
    stages.forEach((stage, i) => {
      stage.classList.toggle("is-done", i < index);
      stage.classList.toggle("is-current", i === index);
      const button = stage.querySelector("button");
      if (i === index) button.setAttribute("aria-current", "step");
      else button.removeAttribute("aria-current");
      button.setAttribute("aria-expanded", String(i === index));
    });
    details.forEach((detail, i) => { detail.hidden = i !== index; });
  }
  function updateProcessAuto() {
    processAutoButton.setAttribute("aria-pressed", String(autoProcess));
    processAutoButton.lastChild.textContent = autoProcess ? " Auto-play on" : " Auto-play off";
  }
  stages.forEach((stage, i) => stage.querySelector("button").addEventListener("click", () => {
    autoProcess = false;
    updateProcessAuto();
    setStage(i);
  }));
  processAutoButton.addEventListener("click", () => {
    autoProcess = !autoProcess;
    updateProcessAuto();
  });
  setInterval(() => {
    if (autoProcess && canAnimate(processFigure)) setStage((currentStage + 1) % stages.length);
  }, 3400);

  // Illustrative group of G = 8: samples 0–5 agree, 6 partly, 7 is isolated.
  function similarity(i, j) {
    if (i === j) return 1;
    const [a, b] = [Math.min(i, j), Math.max(i, j)];
    if (b === 7) return a === 6 ? 0.28 : 0.14 + (a % 3) * 0.04;
    if (b === 6) return 0.46 + (a % 2) * 0.08;
    return 0.72 + ((a * 3 + b * 5) % 6) * 0.04;
  }
  const heat = processFigure.querySelector(".g-heat");
  for (let i = 0; i < 8; i += 1) {
    for (let j = 0; j < 8; j += 1) {
      const isolated = (i === 7 || j === 7) && i !== j;
      add(heat, "rect", {x:36 + j * 11, y:4 + i * 11, width:10, height:10, rx:1.5, opacity:similarity(i, j).toFixed(2), class:isolated ? "cell-iso" : "", style:`--k:${i + j}`});
    }
  }
  const advantages = [0.9, -0.4, 1.2, -0.9, 0.3, 1.0, -0.6, 0.8];
  const weights = [0.95, 0.93, 0.96, 0.92, 0.94, 0.95, 0.93, 0.45];
  const adv = processFigure.querySelector(".g-adv");
  advantages.forEach((a, i) => {
    const x = 28 + i * 14.5;
    const bar = (value, cls, extra = {}) => {
      const h = Math.abs(value) * 30;
      return add(adv, "rect", {x, y:value >= 0 ? 48 - h : 48, width:10, height:h, rx:1.5, class:cls, ...extra});
    };
    bar(a, "ghost");
    const tone = i === 7 ? " iso" : a < 0 ? " neg" : "";
    bar(a * weights[i], `wa${tone}`, {style:`--i:${i};--from:${(1 / weights[i]).toFixed(3)}`});
  });
  setStage(0);
  updateProcessAuto();

  /* ---------- β explorer (conceptual) ---------- */
  function updateAutoButton() {
    autoButton.setAttribute("aria-pressed", String(autoBeta));
    autoButton.lastChild.textContent = autoBeta ? " Auto demonstration on" : " Auto demonstration off";
  }
  function updateWeights(announce = false) {
    const beta = Number(betaInput.value);
    document.querySelector("#beta-output").value = `${beta > 0 ? "+" : beta < 0 ? "−" : ""}${Math.abs(beta).toFixed(2)}`;
    document.querySelectorAll(".weight-row").forEach((row, i) => {
      const support = Number(row.dataset.support);
      const weight = Math.min(3, Math.max(0.1, support ** beta));
      document.querySelector(`#weight-${i}`).style.width = `${weight / 3 * 100}%`;
      document.querySelector(`#weight-value-${i}`).value = `${weight.toFixed(3)}×`;
    });
    document.querySelector("#beta-heading").textContent = beta === 0 ? "Exactly GRPO." : beta > 0 ? "Trust convergence." : "Favor divergence.";
    const verdict = document.querySelector("#beta-verdict");
    verdict.setAttribute("aria-live", announce ? "polite" : "off");
    verdict.textContent = beta === 0
      ? "Every weight is 1. The ordinary GRPO advantages are unchanged."
      : beta > 0
        ? "Positive β attenuates outputs with less semantic support."
        : "Negative β amplifies isolated outputs, capped at 3×.";
  }
  betaInput.addEventListener("input", () => {
    autoBeta = false;
    updateAutoButton();
    updateWeights(true);
  });
  autoButton.addEventListener("click", () => {
    autoBeta = !autoBeta;
    updateAutoButton();
  });
  setInterval(() => {
    if (!autoBeta || !canAnimate(document.querySelector("#beta-explorer"))) return;
    betaInput.value = String(demoValues[demoStep]);
    demoStep = (demoStep + 1) % demoValues.length;
    updateWeights();
  }, 4500);
  updateWeights();
  syncMotion();

  /* ---------- Measured-data charts ---------- */
  function frame(svg, height) {
    const width = Math.max(300, Math.round(svg.getBoundingClientRect().width));
    svg.replaceChildren();
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.dataset.width = String(width);
    return width;
  }
  function xAxis(svg, x, ticks, y0, y1, format, title) {
    ticks.forEach(tick => {
      add(svg, "line", {x1:x(tick), x2:x(tick), y1:y0, y2:y1, class:"grid-line"});
      add(svg, "text", {x:x(tick), y:y1 + 16, "text-anchor":"middle", class:"ax-tick"}, format(tick));
    });
    if (title) add(svg, "text", {x:(x(ticks[0]) + x(ticks[ticks.length - 1])) / 2, y:y1 + 36, "text-anchor":"middle", class:"ax-title"}, title);
  }
  // Intervals draw outward from the point estimate, so every frame stays anchored at the true value.
  function interval(svg, x, lo, mid, hi, y, cls, start) {
    [[mid, lo], [mid, hi]].forEach(([a, b]) => add(svg, "line", {x1:x(a), x2:x(b), y1:y, y2:y, pathLength:1, class:`${cls} rv-draw`, style:delay(start)}));
  }
  function rowLabels(svg, wide, labelX, top, lines) {
    lines.forEach(([text, cls], i) => add(svg, "text", {x:labelX, y:top + (wide ? 22 + i * 16 : 16 + i * 16), class:cls}, text));
  }

  function xsumChart() {
    const svg = document.querySelector("#xsum-chart");
    const width = Math.max(300, Math.round(svg.getBoundingClientRect().width));
    const wide = width >= 540;
    const rowH = wide ? 74 : 104;
    const top = 34;
    const height = top + data.xsum.effects.length * rowH + 46;
    frame(svg, height);
    const left = wide ? 182 : 10;
    const x = scale([-0.0135, 0.0065], [left, width - 12]);
    const plotBottom = top + data.xsum.effects.length * rowH;
    add(svg, "rect", {x:x(-0.0135), y:top - 8, width:x(data.xsum.margin) - x(-0.0135), height:plotBottom - top + 8, class:"margin-zone rv-fade"});
    xAxis(svg, x, [-0.01, -0.005, 0, 0.005], top - 8, plotBottom, value => plain(value, 3), "PAIRED Δ ROUGE-L F1  ·  ARM − GRPO");
    add(svg, "line", {x1:x(data.xsum.margin), x2:x(data.xsum.margin), y1:top - 8, y2:plotBottom, class:"margin-line"});
    add(svg, "text", {x:x(data.xsum.margin) - 4, y:top - 14, "text-anchor":"end", class:"zone-label"}, wide ? "inferior beyond margin" : "inferior");
    add(svg, "text", {x:x(data.xsum.margin) + 4, y:top - 14, class:"zone-label"}, "Δ = −0.01");
    add(svg, "line", {x1:x(0), x2:x(0), y1:top - 8, y2:plotBottom, class:"zero-line"});
    add(svg, "text", {x:x(0) + 4, y:top - 14, class:"chance-label"}, "no difference");
    const tones = {primary:"", secondary:"muted", control:"warn"};
    const verdicts = ["non-inferior · not better", "tie · Holm p = 0.82", "worse · Holm p = 0.016"];
    data.xsum.effects.forEach((effect, i) => {
      const rowTop = top + i * rowH;
      const tone = tones[effect.role] ?? "muted";
      const ciY = rowTop + (wide ? 30 : 68);
      const seedY = ciY + 15;
      if (i % 2 === 0) add(svg, "rect", {x:0, y:rowTop, width, height:rowH, class:"row-band", opacity:0.55});
      rowLabels(svg, wide, wide ? 4 : left, rowTop, wide
        ? [[effect.label, "row-label"], [effect.note, "row-sub"], [verdicts[i], `val-label ${tone || "accent"}`]]
        : [[effect.label, "row-label"], [effect.note, "row-sub"], [verdicts[i], `val-label ${tone || "accent"}`]]);
      const start = 0.25 + i * 0.35;
      interval(svg, x, effect.seedInterval[0], effect.diff, effect.seedInterval[1], seedY, "seed-line", start + 0.15);
      effect.seedInterval.forEach(bound => add(svg, "line", {x1:x(bound), x2:x(bound), y1:seedY - 4, y2:seedY + 4, class:"seed-cap rv-fade", style:delay(start + 0.9)}));
      interval(svg, x, effect.ci[0], effect.diff, effect.ci[1], ciY, `ci-line ${tone}`, start);
      effect.seedDiffs.forEach((value, j) => addTitle(add(svg, "rect", {x:x(value) - 3.2, y:seedY - 3.2, width:6.4, height:6.4, transform:`rotate(45 ${x(value)} ${seedY})`, class:"seed-pt rv-pop", style:delay(start + 0.7 + j * 0.1)}), `Seed ${42 + j}: ${signed(value, 5)}`));
      addTitle(add(svg, "circle", {cx:x(effect.diff), cy:ciY, r:6.5, class:`est-dot ${tone} rv-pop`, style:delay(start)}), `${effect.label}: ${signed(effect.diff, 5)} [${signed(effect.ci[0], 5)}, ${signed(effect.ci[1], 5)}]`);
      add(svg, "text", {x:x(effect.ci[1]) + 8, y:ciY + 4, class:`val-label ${tone || "accent"} rv-fade`, style:delay(start + 0.8)}, signed(effect.diff, effect.role === "primary" ? 5 : 4));
    });
  }

  function tibetanChart() {
    const svg = document.querySelector("#tibetan-chart");
    const width = Math.max(300, Math.round(svg.getBoundingClientRect().width));
    const wide = width >= 540;
    const rateTop = 30, rateRow = 30;
    const rateBottom = rateTop + data.tibetan.rates.length * rateRow;
    const forestTitle = rateBottom + 62;
    const forestTop = forestTitle + 22;
    const rowH = wide ? 62 : 100;
    const height = forestTop + data.tibetan.effects.length * rowH + 46;
    frame(svg, height);
    const rateLeft = wide ? 182 : 86;
    add(svg, "text", {x:0, y:14, class:"panel-title"}, "A · REPEATED 8-GRAM RATE PER ARM");
    const xr = scale([0, 12], [rateLeft, width - 52]);
    xAxis(svg, xr, [0, 3, 6, 9, 12], rateTop - 6, rateBottom, value => `${value}%`);
    data.tibetan.rates.forEach((rate, i) => {
      const y = rateTop + i * rateRow + rateRow / 2 - 3;
      const dc = rate.label === "DC-GRPO";
      add(svg, "text", {x:wide ? 4 : 0, y:y + 4, class:"row-label"}, rate.label);
      add(svg, "line", {x1:xr(0), x2:xr(rate.value), y1:y, y2:y, pathLength:1, class:`ci-line ${dc ? "" : "muted"} rv-draw`, style:delay(0.2 + i * 0.25)});
      addTitle(add(svg, "circle", {cx:xr(rate.value), cy:y, r:6, class:`rate-dot ${dc ? "" : "base"} rv-pop`, style:delay(0.9 + i * 0.25)}), `${rate.label}: ${rate.value.toFixed(2)}%`);
      add(svg, "text", {x:xr(rate.value) + 11, y:y + 4, class:`val-label ${dc ? "accent" : ""} rv-fade`, style:delay(1 + i * 0.25)}, `${rate.value.toFixed(1)}%`);
    });

    add(svg, "text", {x:0, y:forestTitle, class:"panel-title"}, wide ? "B · PAIRED DC-GRPO − GRPO, PERCENTAGE POINTS" : "B · PAIRED DC − GRPO (pp)");
    const left = wide ? 182 : 10;
    const x = scale([-8, 11], [left, width - 12]);
    const bottom = forestTop + data.tibetan.effects.length * rowH;
    xAxis(svg, x, [-5, 0, 5, 10], forestTop - 6, bottom, value => signed(value, 0), wide ? "Δ RATE (pp) · 95% PAIRED BOOTSTRAP OVER 97 SOURCES" : "Δ RATE (pp) · 95% BOOTSTRAP");
    add(svg, "line", {x1:x(0), x2:x(0), y1:forestTop - 6, y2:bottom, class:"zero-line"});
    data.tibetan.effects.forEach((effect, i) => {
      const rowTop = forestTop + i * rowH;
      const primary = effect.role === "primary";
      const tone = primary ? "" : "muted";
      const ciY = rowTop + (wide ? 30 : 76);
      if (primary) add(svg, "rect", {x:0, y:rowTop, width, height:rowH, class:"row-band", opacity:0.7});
      const verdict = primary ? `excludes 0 · p = ${effect.p}` : "interval includes 0";
      rowLabels(svg, wide, wide ? 4 : left, rowTop, wide
        ? [[effect.label, "row-label"], [effect.note, "row-sub"], [verdict, `val-label ${primary ? "accent" : ""}`]]
        : [[effect.label, "row-label"], [effect.note, "row-sub"], [verdict, `val-label ${primary ? "accent" : ""}`]]);
      const start = 1.4 + i * 0.3;
      interval(svg, x, effect.ci[0], effect.diff, effect.ci[1], ciY, `ci-line ${tone}`, start);
      addTitle(add(svg, "circle", {cx:x(effect.diff), cy:ciY, r:6.5, class:`est-dot ${tone} rv-pop`, style:delay(start)}), `${effect.label}: ${signed(effect.diff, 2)} pp [${signed(effect.ci[0], 2)}, ${signed(effect.ci[1], 2)}]`);
      const labelX = x(effect.ci[1]) + 8;
      const fits = labelX + 60 < width;
      add(svg, "text", {x:fits ? labelX : x(effect.diff), y:fits ? ciY + 4 : ciY - 11, "text-anchor":fits ? "start" : "middle", class:`val-label ${primary ? "accent" : ""} rv-fade`, style:delay(start + 0.8)}, `${signed(effect.diff, 2)} pp`);
    });
  }

  function validityChart() {
    const svg = document.querySelector("#validity-chart");
    const width = Math.max(300, Math.round(svg.getBoundingClientRect().width));
    const wide = width >= 540;
    const rowH = wide ? 32 : 46;
    const headerH = 30;
    const groups = [...new Set(data.validity.rows.map(row => row.group))];
    const top = 30;
    const height = top + groups.length * headerH + data.validity.rows.length * rowH + 48;
    frame(svg, height);
    const left = wide ? 206 : 18;
    const x = scale([0, 1], [left, width - 50]);
    const bottom = height - 48;
    add(svg, "rect", {x:x(data.validity.threshold), y:top - 8, width:x(1) - x(data.validity.threshold), height:bottom - top + 8, class:"pass-zone rv-fade"});
    xAxis(svg, x, [0, 0.25, 0.5, 0.75, 1], top - 8, bottom, value => value.toFixed(2), wide ? "AUC · TRUE CONTENT vs. SHUFFLED (WRONG) CONTENT" : "AUC vs. WRONG CONTENT");
    add(svg, "line", {x1:x(0.5), x2:x(0.5), y1:top - 8, y2:bottom, class:"chance-line"});
    add(svg, "text", {x:x(0.5), y:top - 14, "text-anchor":"middle", class:"chance-label"}, "chance");
    add(svg, "line", {x1:x(data.validity.threshold), x2:x(data.validity.threshold), y1:top - 8, y2:bottom, class:"pass-line"});
    add(svg, "text", {x:(x(data.validity.threshold) + x(1)) / 2, y:top - 14, "text-anchor":"middle", class:"pass-label"}, wide ? "gate ≥ 0.75" : "gate");
    let y = top;
    let k = 0;
    const headers = wide ? {Tibetan:"TIBETAN · REWARD AUDIT (POINT ESTIMATES)", Gate:"LANGUAGE GATE · 95% BOOTSTRAP CI"} : {Tibetan:"TIBETAN · REWARD AUDIT", Gate:"LANGUAGE GATE · 95% CI"};
    groups.forEach(group => {
      add(svg, "text", {x:0, y:y + 19, class:"panel-title"}, headers[group] ?? group.toUpperCase());
      y += headerH;
      data.validity.rows.filter(row => row.group === group).forEach(row => {
        const cy = wide ? y + rowH / 2 : y + 32;
        const start = 0.2 + k * 0.18;
        const tone = row.kind === "ceiling" ? "ceiling" : row.kind === "gate" ? "warn" : "";
        add(svg, "text", {x:wide ? 4 : left, y:wide ? cy + 4 : y + 14, class:"row-label"}, row.label);
        add(svg, "line", {x1:x(0.5), x2:x(row.value), y1:cy, y2:cy, pathLength:1, class:"dumb-line rv-draw", opacity:0.6, style:delay(start)});
        if (row.ci) interval(svg, x, row.ci[0], row.value, row.ci[1], cy, "ci-line warn", start + 0.5);
        addTitle(add(svg, "circle", {cx:x(row.value), cy, r:6, class:`est-dot ${tone} rv-pop`, style:delay(start + 0.45)}), `${row.label}: AUC ${row.value.toFixed(3)}${row.ci ? ` [${row.ci[0].toFixed(3)}, ${row.ci[1].toFixed(3)}]` : ""}`);
        const text = row.ci && row.ci[1] > 0.7 ? `${row.value.toFixed(2)} · upper ${row.ci[1].toFixed(3)}` : row.value.toFixed(2);
        const right = row.ci ? row.ci[1] : row.value;
        const fits = wide && row.value >= 0.5 && x(right) + 10 + text.length * 7 < width;
        const labelPos = fits ? {x:x(right) + 10, y:cy + 4, "text-anchor":"start"} : wide ? {x:x(row.value), y:cy - 10, "text-anchor":"middle"} : {x:width - 2, y:y + 14, "text-anchor":"end"};
        add(svg, "text", {...labelPos, class:`val-label ${tone === "warn" ? "warn" : tone === "ceiling" ? "good" : ""} rv-fade`, style:delay(start + 0.9)}, text);
        y += rowH;
        k += 1;
      });
    });
  }

  function mechanismChart() {
    const svg = document.querySelector("#mechanism-chart");
    const width = Math.max(300, Math.round(svg.getBoundingClientRect().width));
    const wide = width >= 540;
    const rowH = wide ? 40 : 54;
    const top = 66;
    const height = top + data.mechanism.rows.length * rowH + 48;
    frame(svg, height);
    const left = wide ? 196 : 10;
    const x = scale([0, 2.2], [left, width - 14]);
    const bottom = top + data.mechanism.rows.length * rowH;
    add(svg, "circle", {cx:6, cy:10, r:5, class:"dumb-seq"});
    add(svg, "text", {x:16, y:14, class:"row-sub"}, "sequence-sum p̃ (log-probabilities summed)");
    add(svg, "circle", {cx:6, cy:28, r:5, class:"dumb-norm"});
    add(svg, "text", {x:16, y:32, class:"row-sub"}, "length-normalised p̃ (mean log-probability)");
    xAxis(svg, x, [0, 0.5, 1, 1.5, 2], top - 6, bottom, value => value.toFixed(1), wide ? "ENTROPY OF p̃ ACROSS THE GROUP (NATS)" : "ENTROPY OF p̃ (NATS)");
    add(svg, "line", {x1:x(data.mechanism.maxEntropy), x2:x(data.mechanism.maxEntropy), y1:top - 6, y2:bottom, class:"max-line"});
    add(svg, "text", {x:x(data.mechanism.maxEntropy) - 4, y:top - 12, "text-anchor":"end", class:"chance-label"}, "uniform · ln 8 = 2.08");
    data.mechanism.rows.forEach((row, i) => {
      const rowTop = top + i * rowH;
      const cy = wide ? rowTop + rowH / 2 : rowTop + 36;
      const start = 0.2 + i * 0.22;
      if (i === 2) add(svg, "line", {x1:0, x2:width, y1:rowTop, y2:rowTop, class:"group-rule"});
      add(svg, "text", {x:wide ? 4 : left, y:wide ? cy + 4 : rowTop + 15, class:"row-label"}, row.label);
      add(svg, "line", {x1:x(row.sequence), x2:x(row.normalised), y1:cy, y2:cy, pathLength:1, class:"dumb-line rv-draw", style:delay(start + 0.2)});
      addTitle(add(svg, "circle", {cx:x(row.sequence), cy, r:6, class:"dumb-seq rv-pop", style:delay(start)}), `${row.label}: sequence-sum entropy ${row.sequence.toFixed(3)} nats`);
      addTitle(add(svg, "circle", {cx:x(row.normalised), cy, r:6, class:"dumb-norm rv-pop", style:delay(start + 1)}), `${row.label}: length-normalised entropy ${row.normalised.toFixed(3)} nats`);
      add(svg, "text", {x:x(row.sequence) + 10, y:cy - 8, class:"val-label warn rv-fade", style:delay(start + 0.3)}, row.sequence.toFixed(2));
      add(svg, "text", {x:x(row.normalised) - 10, y:cy - 8, "text-anchor":"end", class:"val-label accent rv-fade", style:delay(start + 1.1)}, row.normalised.toFixed(2));
    });
  }

  function integrityChart() {
    const svg = document.querySelector("#integrity-chart");
    const width = Math.max(300, Math.round(svg.getBoundingClientRect().width));
    const runs = data.integrity.runs;
    const resumed = runs.filter(run => run.resumed);
    const realised = resumed.reduce((sum, run) => sum + run.effective, 0) / resumed.reduce((sum, run) => sum + run.nominal, 0);
    const top = 46, plotH = 170;
    const bottom = top + plotH;
    const height = bottom + 52;
    frame(svg, height);
    const left = 40, right = width - 6, groupGap = width < 540 ? 10 : 18;
    const groups = [...new Set(runs.map(run => run.group))];
    const col = (right - left - groupGap * (groups.length - 1)) / runs.length;
    const barW = Math.max(3, col * 0.72);
    const y = scale([0, 1], [bottom, top]);
    [0, 0.5, 1].forEach(tick => {
      add(svg, "line", {x1:left - 4, x2:right, y1:y(tick), y2:y(tick), class:"grid-line"});
      add(svg, "text", {x:left - 8, y:y(tick) + 4, "text-anchor":"end", class:"ax-tick"}, `${tick * 100}%`);
    });
    add(svg, "text", {x:0, y:14, class:"panel-title"}, `${resumed.length} OF ${runs.length} RUNS RESUMED`);
    add(svg, "text", {x:0, y:31, class:"row-sub"}, `resumed runs realise ≈${Math.round(realised * 100)}% of their nominal budget`);
    let cursor = left;
    groups.forEach((group, g) => {
      const members = runs.filter(run => run.group === group);
      const start = cursor;
      members.forEach((run, j) => {
        const i = runs.indexOf(run);
        const cx = cursor + col / 2;
        const ratio = run.effective / run.nominal;
        add(svg, "rect", {x:cx - barW / 2, y:y(1), width:barW, height:plotH, rx:1.5, class:"col-nominal rv-fade", style:delay(0.05 + i * 0.02)});
        addTitle(add(svg, "rect", {x:cx - barW / 2, y:y(ratio), width:barW, height:plotH * ratio, rx:1.5, class:`col-eff ${run.resumed ? "reset" : ""} rv-grow`, style:delay(0.6 + i * 0.045)}), `${group} · ${run.run}: ≈${run.effective} of ${run.nominal} steps (${Math.round(ratio * 100)}%)${run.resumed ? " · resumed" : ""}`);
        cursor += col;
        if (j === members.length - 1 && g < groups.length - 1) cursor += groupGap;
      });
      const mid = (start + cursor - (g < groups.length - 1 ? groupGap : 0)) / 2;
      const span = cursor - start - (g < groups.length - 1 ? groupGap : 0);
      add(svg, "line", {x1:start + 1, x2:start + span - 1, y1:bottom + 10, y2:bottom + 10, class:"group-rule"});
      const short = {"Tibetan replication":width < 540 ? "Repl." : "Tib. repl."}[group] ?? group;
      const label = span < group.length * 6.6 ? short : group;
      const count = `${members.filter(run => run.resumed).length}/${members.length}`;
      const tick = span >= 74 ? `${count} resumed` : count;
      // Keep labels of narrow trailing groups inside the frame.
      const place = text => mid + text.length * 3.6 > right ? {x:right, "text-anchor":"end"} : {x:mid, "text-anchor":"middle"};
      add(svg, "text", {...place(label), y:bottom + 26, class:"group-label"}, label.toUpperCase());
      add(svg, "text", {...place(tick), y:bottom + 42, class:"ax-tick"}, tick);
    });
  }

  const charts = [xsumChart, tibetanChart, validityChart, mechanismChart, integrityChart];
  function renderCharts(force = false) {
    if (!data) return;
    charts.forEach(draw => {
      const id = draw.name.replace("Chart", "-chart");
      const svg = document.querySelector(`#${id}`);
      if (!svg) return;
      const width = String(Math.max(300, Math.round(svg.getBoundingClientRect().width)));
      if (force || svg.dataset.width !== width) {
        draw();
        // Resize redraws show final values immediately instead of replaying the reveal.
        svg.classList.toggle("is-static", !force);
      }
    });
  }
  if (data) {
    renderCharts(true);
  } else {
    document.querySelectorAll(".chart").forEach(svg => {
      const note = document.createElement("p");
      note.className = "figure-footnote";
      note.textContent = "Chart data could not be loaded. The evidence files linked below contain every plotted value.";
      svg.replaceWith(note);
    });
  }
  let resizeTimer;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(renderCharts, 160);
  });
  root.classList.add("enhanced");
})();
