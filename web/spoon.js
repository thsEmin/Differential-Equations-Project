// Section 3: a spoon standing in hot tea.
// Same heat equation as the plate, solved on a spoon-shaped grid in SI units, with
// insulated edges, cooling to room air, and the part under the tea held at tea temperature.
(() => {
  const MATERIALS = {
    silver:    { name: 'Silver',          alpha: 1.66e-4, rhoC: 2.47e6, color: '#6b7280', look: ['#8d939c', '#f4f6f8', '#c3c8cf'] },
    copper:    { name: 'Copper',          alpha: 1.11e-4, rhoC: 3.45e6, color: '#c8432b', look: ['#8a4022', '#f2b48c', '#c5703f'] },
    aluminium: { name: 'Aluminium',       alpha: 9.7e-5,  rhoC: 2.43e6, color: '#1e4f8a', look: ['#9aa1a9', '#e3e6e9', '#bcc2c8'] },
    steel:     { name: 'Stainless steel', alpha: 4.2e-6,  rhoC: 4.0e6,  color: '#2f8f5b', look: ['#6f7781', '#dde1e5', '#a3aab3'] },
    wood:      { name: 'Wood',            alpha: 1.3e-7,  rhoC: 1.19e6, color: '#a0712f', look: ['#8a5a2b', '#dcae74', '#b98448'], grain: true },
  };
  const AIR = 20, SCALE_MAX = 100, HOT = 45;        // °C
  const H_AIR = 10, THICKNESS = 0.0015;             // W/m²K, m
  const DX_CM = 0.15, DX = DX_CM / 100;             // grid spacing
  const CUP_R = 4.2, LENGTH = 16;                   // cm
  const GX0 = -0.3, GY0 = -2.25, NX = 112, NY = 30; // grid covers the spoon
  const X0 = -7, X1 = 16.8, W = 1200, HGT = 500, S = W / (X1 - X0);
  const MAX_STEPS_PER_FRAME = 900;

  const $ = (id) => document.getElementById(id);
  const canvas = $('spoonCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const chart = $('spoonChart'), chartCtx = chart.getContext('2d');
  const controls = { tea: $('spoonTea'), dip: $('spoonDip'), speed: $('spoonSpeed') };
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  /* ---------- geometry ---------- */
  function halfWidth(x) {
    let w = 0;
    if (x >= 0 && x <= 6) w = 2 * Math.sqrt(Math.max(0, 1 - ((x - 3) / 3) ** 2));          // bowl
    if (x >= 5 && x <= 15.2) { const s = clamp((x - 7) / 8, 0, 1); w = Math.max(w, 0.35 + 0.45 * s * s * (3 - 2 * s)); } // handle
    if (x > 15.2 && x <= LENGTH) w = Math.max(w, Math.sqrt(Math.max(0, 0.64 - (x - 15.2) ** 2))); // rounded end
    return w;
  }
  const spoonPath = new Path2D();
  {
    const top = [];
    for (let k = 0; k <= 400; k++) { const x = LENGTH / 2 - LENGTH / 2 * Math.cos(Math.PI * k / 400); top.push([x, halfWidth(x)]); }
    top.forEach(([x, y], k) => spoonPath[k ? 'lineTo' : 'moveTo'](x, y));
    for (let k = top.length - 1; k >= 0; k--) spoonPath.lineTo(top[k][0], -top[k][1]);
    spoonPath.closePath();
  }
  const cellX = (c) => GX0 + (c + 0.5) * DX_CM, cellY = (r) => GY0 + (r + 0.5) * DX_CM;
  const inside = new Uint8Array(NX * NY);
  for (let r = 0; r < NY; r++) for (let c = 0; c < NX; c++) inside[r * NX + c] = Math.abs(cellY(r)) < halfWidth(cellX(c)) ? 1 : 0;
  // Outside cells borrow the nearest spoon value, so smooth scaling does not bleed dark colour into the edge.
  const nearest = new Int32Array(NX * NY).fill(-1);
  for (let r = 0; r < NY; r++) for (let c = 0; c < NX; c++) {
    const i = r * NX + c; if (inside[i]) { nearest[i] = i; continue; }
    let best = -1, bestD = 9;
    for (let dr = -2; dr <= 2; dr++) for (let dc = -2; dc <= 2; dc++) {
      const rr = r + dr, cc = c + dc, d = dr * dr + dc * dc;
      if (rr >= 0 && rr < NY && cc >= 0 && cc < NX && inside[rr * NX + cc] && d < bestD) { bestD = d; best = rr * NX + cc; }
    }
    nearest[i] = best;
  }
  const cellAt = (x, y) => {
    const c = Math.floor((x - GX0) / DX_CM), r = Math.floor((y - GY0) / DX_CM);
    return c >= 0 && c < NX && r >= 0 && r < NY && inside[r * NX + c] ? r * NX + c : -1;
  };
  const END = { x: 15.6, y: 0 }, endCell = cellAt(END.x, END.y);

  /* ---------- solver ---------- */
  const sim = {
    material: 'silver', T: new Float64Array(NX * NY), next: new Float64Array(NX * NY),
    active: null, nb: null, time: 0, dt: 0, steps: 0, playing: false, frame: null, last: 0,
    snapshot: new Float64Array(NX * NY), snapTime: 0, steady: false, reached: null, traces: [], hover: null,
  };
  const tea = () => +controls.tea.value, dip = () => +controls.dip.value;
  const cupX = () => dip() - CUP_R;
  const underTea = (x, y) => (x - cupX()) ** 2 + y * y < CUP_R * CUP_R;
  const props = () => {
    const m = MATERIALS[sim.material], k = 2 * H_AIR / (m.rhoC * THICKNESS);
    return { ...m, k, reach: Math.sqrt(m.alpha / k) };
  };

  function build() {
    const active = [], nb = [];
    for (let r = 0; r < NY; r++) for (let c = 0; c < NX; c++) {
      const i = r * NX + c; if (!inside[i]) continue;
      if (underTea(cellX(c), cellY(r))) { sim.T[i] = tea(); continue; }
      active.push(i);
      // Insulated edge: a missing neighbour mirrors the cell itself, so no heat crosses it.
      for (const j of [i - 1, i + 1, i - NX, i + NX]) nb.push(inside[j] ? j : i);
    }
    sim.active = Int32Array.from(active); sim.nb = Int32Array.from(nb);
    sim.dt = 0.2 * DX * DX / props().alpha;
  }

  function reset(clearTraces) {
    stop();
    sim.T.fill(AIR); build();
    sim.time = 0; sim.steady = false; sim.reached = null; sim.snapTime = 0; sim.snapshot.set(sim.T);
    if (clearTraces) sim.traces = [];
    sim.traces = sim.traces.filter(t => t.material !== sim.material);
    sim.traces.push({ material: sim.material, points: [[0, AIR]] });
    draw();
  }

  function step(count) {
    const { T, next, active, nb } = sim, p = props(), a = p.alpha * sim.dt / (DX * DX), b = p.k * sim.dt;
    for (let s = 0; s < count; s++) {
      for (let k = 0, q = 0; k < active.length; k++, q += 4) {
        const i = active[k], t = T[i];
        next[i] = t + a * (T[nb[q]] + T[nb[q + 1]] + T[nb[q + 2]] + T[nb[q + 3]] - 4 * t) - b * (t - AIR);
      }
      for (let k = 0; k < active.length; k++) T[active[k]] = next[active[k]];
    }
    sim.time += count * sim.dt;
  }

  /* ---------- colour ---------- */
  const palette = [[23,19,44],[70,28,104],[131,35,103],[187,47,78],[229,87,47],[247,174,56],[255,243,130]];
  function heatColor(temp) {
    const z = clamp((temp - AIR) / (SCALE_MAX - AIR), 0, 0.999999) * (palette.length - 1), i = Math.floor(z), q = z - i;
    return palette[i].map((v, k) => v * (1 - q) + palette[i + 1][k] * q);
  }

  /* ---------- drawing ---------- */
  const field = document.createElement('canvas'); field.width = NX; field.height = NY;
  const fieldCtx = field.getContext('2d'), image = fieldCtx.createImageData(NX, NY);
  const world = () => ctx.setTransform(S, 0, 0, -S, -X0 * S, HGT / 2);
  const toPx = (x, y) => [(x - X0) * S, HGT / 2 - y * S];

  function draw() {
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    const bg = ctx.createLinearGradient(0, 0, 0, HGT); bg.addColorStop(0, '#f3f4f6'); bg.addColorStop(1, '#e3e6ea');
    ctx.fillStyle = bg; ctx.fillRect(0, 0, W, HGT);

    world();
    const cx = cupX();
    // Cup seen from above: ceramic rim and tea.
    ctx.save(); ctx.shadowColor = 'rgba(16,28,46,.25)'; ctx.shadowBlur = 24; ctx.shadowOffsetY = -8;
    ctx.beginPath(); ctx.arc(cx, 0, CUP_R + 0.55, 0, Math.PI * 2); ctx.fillStyle = '#fff'; ctx.fill(); ctx.restore();
    ctx.lineWidth = 1.5 / S; ctx.strokeStyle = '#c9cfd6'; ctx.stroke();
    const teaFill = ctx.createRadialGradient(cx - 1, 1, 0.5, cx, 0, CUP_R);
    teaFill.addColorStop(0, '#9a6430'); teaFill.addColorStop(1, '#5a3315');
    ctx.beginPath(); ctx.arc(cx, 0, CUP_R, 0, Math.PI * 2); ctx.fillStyle = teaFill; ctx.fill();

    // Spoon: shadow, then the temperature field clipped to its outline.
    ctx.save(); ctx.translate(0.12, -0.18); ctx.fillStyle = 'rgba(16,28,46,.18)'; ctx.fill(spoonPath); ctx.restore();
    for (let r = 0; r < NY; r++) for (let c = 0; c < NX; c++) {
      const i = r * NX + c, src = nearest[i], o = (r * NX + c) * 4;
      const temp = src >= 0 ? sim.T[src] : AIR, col = heatColor(temp);
      // Room-temperature parts show the bare material; heat paints over it as the spoon warms.
      image.data[o] = col[0]; image.data[o + 1] = col[1]; image.data[o + 2] = col[2];
      image.data[o + 3] = 255 * clamp((temp - AIR) / 15, 0, 1);
    }
    fieldCtx.putImageData(image, 0, 0);
    ctx.save(); ctx.clip(spoonPath); drawMaterial(); ctx.imageSmoothingEnabled = true;
    ctx.drawImage(field, GX0, GY0, NX * DX_CM, NY * DX_CM); ctx.restore();
    ctx.lineWidth = 1.6 / S; ctx.strokeStyle = 'rgba(16,28,46,.55)'; ctx.stroke(spoonPath);

    // The part under the tea is seen through the liquid.
    ctx.save(); ctx.beginPath(); ctx.arc(cx, 0, CUP_R, 0, Math.PI * 2); ctx.clip();
    ctx.fillStyle = 'rgba(96,56,24,.5)'; ctx.fill(spoonPath);
    ctx.strokeStyle = 'rgba(255,255,255,.35)'; ctx.lineWidth = 1.2 / S;
    for (const rad of [CUP_R - 0.35]) { ctx.beginPath(); ctx.arc(cx, 0, rad, 0, Math.PI * 2); ctx.stroke(); }
    ctx.restore();

    // Labels and markers in pixel space.
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.font = '500 30px "IBM Plex Mono",monospace'; ctx.textBaseline = 'middle';
    const [tx, ty] = toPx(cx - 1.6, -2.6);
    ctx.fillStyle = 'rgba(255,255,255,.92)'; ctx.textAlign = 'center'; ctx.fillText(`TEA ${tea().toFixed(0)}°C`, tx, ty);
    ctx.fillStyle = '#566070'; ctx.textAlign = 'right'; ctx.fillText(`ROOM AIR ${AIR}°C`, W - 24, 40);

    const endT = sim.T[endCell], [ex, ey] = toPx(END.x, END.y);
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(ex, ey, 9, 0, Math.PI * 2); ctx.stroke();
    ctx.strokeStyle = '#101c2e'; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(ex, ey, 11.5, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(ex, ey - 12); ctx.lineTo(ex, ey - 64); ctx.stroke();
    label(`HANDLE END ${endT.toFixed(1)}°C`, ex, ey - 88, 'right');

    if (sim.hover) {
      const { x, y } = sim.hover, cell = cellAt(x, y);
      if (cell >= 0) {
        const [hx, hy] = toPx(x, y);
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(hx, hy, 6, 0, Math.PI * 2); ctx.stroke();
        label(`${sim.T[cell].toFixed(1)}°C`, hx, hy + 34, 'center');
      }
    }
    ctx.textAlign = 'left'; ctx.fillStyle = '#566070'; ctx.font = '500 30px "IBM Plex Mono",monospace';
    ctx.fillText(`t = ${clock(sim.time)}`, 24, 40);
    ctx.fillStyle = '#101c2e'; ctx.font = '600 32px "IBM Plex Sans",sans-serif'; ctx.textAlign = 'right';
    ctx.fillText(`${props().name} spoon`, W - 24, 86);
    drawChart(); updateReadouts();
  }

  // Bare spoon surface: a sheen across the width for metals, grain lines for wood.
  function drawMaterial() {
    const [edge, light, body] = props().look;
    const sheen = ctx.createLinearGradient(0, 2, 0, -2);
    sheen.addColorStop(0, edge); sheen.addColorStop(0.32, light); sheen.addColorStop(0.55, body); sheen.addColorStop(1, edge);
    ctx.fillStyle = sheen; ctx.fillRect(-1, -2.5, LENGTH + 2, 5);
    if (!props().grain) return;
    ctx.strokeStyle = 'rgba(90,52,20,.35)'; ctx.lineWidth = 1.4 / S;
    for (let k = 0; k < 26; k++) {
      const y0 = -2.2 + k * 0.17, wave = 0.05 + (k % 3) * 0.03;
      ctx.beginPath();
      for (let x = -0.5; x <= LENGTH + 0.5; x += 0.2) ctx[x < -0.4 ? 'moveTo' : 'lineTo'](x, y0 + wave * Math.sin(x * 0.9 + k * 1.7));
      ctx.stroke();
    }
  }

  function label(text, x, y, align) {
    ctx.font = '500 30px "IBM Plex Mono",monospace';
    const w = ctx.measureText(text).width + 20;
    const left = align === 'right' ? Math.min(x + 14, W - 8) - w : clamp(x - w / 2, 8, W - w - 8);
    ctx.fillStyle = 'rgba(16,28,46,.9)'; ctx.fillRect(left, y - 24, w, 48);
    ctx.fillStyle = '#fff'; ctx.textAlign = 'left'; ctx.fillText(text, left + 10, y + 1);
  }

  function clock(seconds) {
    const m = Math.floor(seconds / 60), s = Math.floor(seconds % 60);
    return `${m}:${String(s).padStart(2, '0')}`;
  }

  /* ---------- chart: handle-end temperature over time ---------- */
  function drawChart() {
    const cw = chart.width, ch = chart.height, L = 62, R = 18, T = 18, B = 46;
    const c = chartCtx; c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, cw, ch);
    const longest = Math.max(60, ...sim.traces.map(t => t.points[t.points.length - 1][0]));
    const unit = longest > 180 ? 60 : 1, span = longest / unit;
    const stepTick = [1, 2, 5, 10, 15, 30, 60].find(s => span / s <= 6) || 120;
    const tMax = Math.ceil(span / stepTick) * stepTick * unit;
    const yMax = Math.max(50, Math.ceil(tea() / 10) * 10);
    const px = (t) => L + t / tMax * (cw - L - R), py = (v) => ch - B - (v - AIR) / (yMax - AIR) * (ch - T - B);

    c.font = '22px "IBM Plex Mono",monospace'; c.fillStyle = '#566070'; c.strokeStyle = '#d8dde3'; c.lineWidth = 1;
    c.textAlign = 'right'; c.textBaseline = 'middle';
    for (let v = AIR; v <= yMax; v += 10) { c.beginPath(); c.moveTo(L, py(v)); c.lineTo(cw - R, py(v)); c.stroke(); c.fillText(`${v}°`, L - 8, py(v)); }
    c.textAlign = 'center'; c.textBaseline = 'top';
    for (let t = 0; t <= tMax / unit + 1e-9; t += stepTick) c.fillText(`${t}`, px(t * unit), ch - B + 8);
    c.fillText(unit === 60 ? 'minutes' : 'seconds', (L + cw - R) / 2, ch - 22);
    c.setLineDash([6, 5]); c.strokeStyle = '#c8432b'; c.beginPath(); c.moveTo(L, py(HOT)); c.lineTo(cw - R, py(HOT)); c.stroke(); c.setLineDash([]);
    c.textAlign = 'left'; c.textBaseline = 'bottom'; c.fillStyle = '#c8432b'; c.fillText(`${HOT}° feels hot`, L + 6, py(HOT) - 3);

    for (const trace of sim.traces) {
      const current = trace.material === sim.material;
      c.strokeStyle = MATERIALS[trace.material].color; c.lineWidth = current ? 4 : 2.5; c.globalAlpha = current ? 1 : 0.75;
      c.beginPath(); trace.points.forEach(([t, v], k) => c[k ? 'lineTo' : 'moveTo'](px(t), py(v))); c.stroke();
      const [lt, lv] = trace.points[trace.points.length - 1];
      c.fillStyle = c.strokeStyle; c.beginPath(); c.arc(px(lt), py(lv), current ? 5 : 4, 0, Math.PI * 2); c.fill();
    }
    c.globalAlpha = 1;
    $('spoonLegend').innerHTML = sim.traces.filter(t => t.points.length > 1 || t.material === sim.material).map(t =>
      `<span><i style="background:${MATERIALS[t.material].color}"></i>${MATERIALS[t.material].name}</span>`).join('');
  }

  function updateReadouts() {
    const p = props(), endT = sim.T[endCell];
    $('spoonEnd').textContent = `${endT.toFixed(1)}°C`;
    $('spoonClock').textContent = clock(sim.time);
    $('spoonState').textContent = sim.steady ? 'steady state reached' : sim.playing ? 'heat is spreading…' : sim.time ? 'paused' : 'spoon still at room temperature';
    $('spoonReach').textContent = sim.reached === null ? (sim.steady ? 'never' : 'not yet') : clock(sim.reached);
    $('spoonDepth').textContent = `${(p.reach * 100).toFixed(1)} cm`;
    $('spoonAlpha').textContent = `α = ${(p.alpha * 1e6).toPrecision(3)} mm²/s`;
    $('spoonTeaOut').value = `${tea().toFixed(0)}°C`;
    $('spoonDipOut').value = `${dip().toFixed(1)} cm`;
    $('spoonSpeedOut').value = `${speed().toFixed(0)}×`;
  }

  /* ---------- playback ---------- */
  const speed = () => Math.round(10 ** +controls.speed.value);
  function tick(now) {
    const real = clamp((now - sim.last) / 1000, 0, 0.05); sim.last = now;
    const steps = Math.min(MAX_STEPS_PER_FRAME, Math.max(1, Math.round(speed() * real / sim.dt)));
    step(steps);
    const endT = sim.T[endCell], trace = sim.traces[sim.traces.length - 1];
    trace.points.push([sim.time, endT]);
    if (trace.points.length > 4000) trace.points = trace.points.filter((_, k) => k % 2 === 0 || k === trace.points.length - 1);
    if (sim.reached === null && endT >= HOT) sim.reached = sim.time;
    // Steady once no point on the spoon changes faster than 0.002 °C per second.
    if (sim.time - sim.snapTime > 5) {
      let change = 0; for (const i of sim.active) change = Math.max(change, Math.abs(sim.T[i] - sim.snapshot[i]));
      if (change / (sim.time - sim.snapTime) < 0.002 || sim.time > 3600) sim.steady = true;
      sim.snapshot.set(sim.T); sim.snapTime = sim.time;
    }
    draw();
    if (sim.steady) stop(); else sim.frame = requestAnimationFrame(tick);
  }
  function play() {
    if (sim.playing) return stop();
    if (sim.steady) reset(false);
    sim.playing = true; sim.last = performance.now(); $('spoonPlay').textContent = '❚❚ Pause';
    sim.frame = requestAnimationFrame(tick);
  }
  function stop() {
    cancelAnimationFrame(sim.frame); sim.playing = false;
    $('spoonPlay').textContent = sim.steady ? '↻ Run again' : sim.time ? '▶ Continue' : '▶ Dip the spoon';
    updateReadouts();
  }

  /* ---------- interaction ---------- */
  for (const button of document.querySelectorAll('[data-material]')) button.addEventListener('click', () => {
    sim.material = button.dataset.material;
    for (const other of document.querySelectorAll('[data-material]')) other.setAttribute('aria-pressed', String(other === button));
    reset(false); play();
  });
  controls.tea.addEventListener('input', () => reset(true));
  controls.dip.addEventListener('input', () => reset(true));
  controls.speed.addEventListener('input', updateReadouts);
  $('spoonPlay').addEventListener('click', play);
  $('spoonReset').addEventListener('click', () => reset(true));
  canvas.addEventListener('pointermove', (event) => {
    const box = canvas.getBoundingClientRect();
    const x = X0 + (event.clientX - box.left) / box.width * (X1 - X0), y = (0.5 - (event.clientY - box.top) / box.height) * HGT / S;
    sim.hover = { x, y }; if (!sim.playing) draw();
  });
  canvas.addEventListener('pointerleave', () => { sim.hover = null; if (!sim.playing) draw(); });

  reset(true);
})();
