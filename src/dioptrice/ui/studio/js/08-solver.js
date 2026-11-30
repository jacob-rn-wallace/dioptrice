/* ============================================================================
   8. 3-STAGE PHOTOGRAMMETRIC SOLVER (SEC. 5.4), LIVE LM & UNDO/REDO
   ============================================================================ */
function captureSnapshot() {
  return JSON.stringify({
    symbols: State.symbols,
    blocks: State.blocks,
    cameras: State.cameras.map(c => ({ id: c.id, ext: c.ext, defaultExt: c.defaultExt, locks: c.locks, intr: c.intr, features: c.features, points: c.points, limbs: c.limbs || [] }))
  });
}

function restoreSnapshot(jsonStr) {
  const d = JSON.parse(jsonStr);
  State.symbols = d.symbols;
  State.blocks = d.blocks;
  const oldMap = new Map(State.cameras.map(c => [c.id, c]));
  State.cameras = (d.cameras || []).map(sc => {
    const prev = oldMap.get(sc.id);
    return {
      id: sc.id,
      customImage: prev ? prev.customImage : undefined,
      ext: sc.ext,
      defaultExt: sc.defaultExt || (prev ? prev.defaultExt : { ...sc.ext }),
      locks: sc.locks || { X: false, Y: false, Z: false, RX: false, RY: false, RZ: false },
      intr: sc.intr,
      features: sc.features || [],
      points: sc.points || [],
      limbs: sc.limbs || []
    };
  });
  if (!State.cameras.some(c => c.id === State.selectedCameraId)) {
    State.selectedCameraId = State.cameras[0]?.id || '';
  }
  if (!State.blocks[State.selectedBlockId]) {
    State.selectedBlockId = Object.keys(State.blocks)[1] || 'ground_plane';
  }
  State.selectedEdge = null;
  State.selectedFeatureId = null;
  refreshAllViews();
}

function syncUndoButtons() {
  const u = document.getElementById('btn-undo'), r = document.getElementById('btn-redo');
  if (u) u.disabled = State.undoStack.length === 0;
  if (r) r.disabled = State.redoStack.length === 0;
}

function pushUndo(label) {
  State.undoStack.push({ label, snap: captureSnapshot() });
  if (State.undoStack.length > 30) State.undoStack.shift();
  State.redoStack = [];
  syncUndoButtons();
}

function performUndo() {
  if (!State.undoStack.length) return;
  const item = State.undoStack.pop();
  State.redoStack.push({ label: item.label, snap: captureSnapshot() });
  restoreSnapshot(item.snap);
  syncUndoButtons();
  showToast(`Undid: ${item.label}`);
}

function performRedo() {
  if (!State.redoStack.length) return;
  const item = State.redoStack.pop();
  State.undoStack.push({ label: item.label, snap: captureSnapshot() });
  restoreSnapshot(item.snap);
  syncUndoButtons();
  showToast(`Redid: ${item.label}`);
}

function solverLog(msg, cls = 'info') {
  const ts = new Date().toLocaleTimeString([], { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
  State.solverLogs.push({ ts, msg, cls });
  if (State.solverLogs.length > 60) State.solverLogs.shift();
  const el = document.getElementById('solver-log');
  if (!el) return;
  el.innerHTML = State.solverLogs.map(l => `<div class="log-line ${l.cls}">[${l.ts}] ${l.msg}</div>`).join('');
  el.scrollTop = el.scrollHeight;
}

function drawSolverSparkline() {
  const c = document.getElementById('solver-sparkline');
  if (!c) return;
  const ctx = c.getContext('2d'), W = c.width, H = c.height;
  ctx.fillStyle = '#090b11';
  ctx.fillRect(0, 0, W, H);
  const hist = State.rmsHistory;
  if (!hist.length) return;
  const maxV = Math.max(1.0, ...hist);
  ctx.strokeStyle = 'rgba(148,163,184,0.14)';
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0, H * 0.5); ctx.lineTo(W, H * 0.5); ctx.stroke();

  ctx.strokeStyle = '#34d399';
  ctx.lineWidth = 2;
  ctx.beginPath();
  hist.forEach((v, i) => {
    const x = hist.length === 1 ? W * 0.5 : 8 + (i / (hist.length - 1)) * (W - 16);
    const y = H - 8 - (v / maxV) * (H - 16);
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  });
  ctx.stroke();

  document.getElementById('spark-iter-lbl').textContent = `Iter: ${Math.max(0, hist.length - 1)}`;
  document.getElementById('spark-init-lbl').textContent = `Init: ${hist[0].toFixed(2)} px`;
  document.getElementById('spark-curr-lbl').textContent = `Curr: ${hist[hist.length - 1].toFixed(2)} px`;
}

function solveLinearSystem(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let i = 0; i < n; i++) {
    let piv = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(M[r][i]) > Math.abs(M[piv][i])) piv = r;
    [M[i], M[piv]] = [M[piv], M[i]];
    const diag = M[i][i];
    if (Math.abs(diag) < 1e-12) continue;
    for (let r = i + 1; r < n; r++) {
      const f = M[r][i] / diag;
      for (let c = i; c <= n; c++) M[r][c] -= f * M[i][c];
    }
  }
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let s = M[i][n];
    for (let c = i + 1; c < n; c++) s -= M[i][c] * x[c];
    x[i] = Math.abs(M[i][i]) > 1e-12 ? s / M[i][i] : 0;
  }
  return x;
}

function collectFreeVariables(mode, subtreeRootId) {
  const vars = [];
  const subSet = new Set();
  if (subtreeRootId) {
    const walk = id => { subSet.add(id); getChildBlocks(id).forEach(ch => walk(ch.id)); };
    walk(subtreeRootId);
  }
  if (!subtreeRootId) {
    State.cameras.forEach(cam => {
      if (!(cam.features && cam.features.some(f => f.corr))) return;
      if (mode === 'rot' || mode === 'all') {
        ['RX', 'RY', 'RZ'].forEach(k => { if (!cam.locks[k]) vars.push({ get: () => cam.ext[k], set: v => cam.ext[k] = v, eps: 0.05 }); });
      }
      if (mode === 'lin' || mode === 'all') {
        ['X', 'Y', 'Z'].forEach(k => { if (!cam.locks[k]) vars.push({ get: () => cam.ext[k], set: v => cam.ext[k] = v, eps: 0.005 }); });
      }
    });
  }
  if (mode === 'lin' || mode === 'all') {
    const used = new Set();
    Object.values(State.blocks).forEach(b => {
      if (subtreeRootId && !subSet.has(b.id)) return;
      Object.values(b.params).forEach(s => used.add(s));
    });
    used.forEach(sn => {
      const sym = State.symbols[sn];
      if (sym && !sym.isConst) vars.push({ get: () => sym.value, set: v => sym.value = Math.max(0.05, v), eps: 0.004 });
    });
  }
  return vars;
}

function runLMSolver(mode, maxIters, subtreeRootId, silent, onDone) {
  const vars = collectFreeVariables(mode, subtreeRootId);
  if (!vars.length) {
    if (!silent) showToast('No free variables to optimize');
    if (onDone) onDone();
    return;
  }
  State.isSolving = true;
  let iter = 0, lambda = 1e-2;

  const evalResiduals = () => {
    solveModelHierarchy();
    const out = [];
    State.cameras.forEach(cam => {
      (cam.features || []).forEach(feat => {
        const e = computeEdgeError(cam, feat);
        if (e) out.push(e.r1, e.r2);
      });
    });
    return out;
  };

  const step = () => {
    const r0 = evalResiduals();
    const m = r0.length, n = vars.length;
    if (m === 0) { State.isSolving = false; if (onDone) onDone(); return; }
    let cost0 = 0; for (let i = 0; i < m; i++) cost0 += r0[i] * r0[i];

    const J = Array.from({ length: n }, () => new Float64Array(m));
    for (let j = 0; j < n; j++) {
      const orig = vars[j].get(), eps = vars[j].eps;
      vars[j].set(orig + eps);
      const r1 = evalResiduals();
      vars[j].set(orig);
      for (let i = 0; i < m; i++) J[j][i] = (r1[i] - r0[i]) / eps;
    }

    const JTJ = Array.from({ length: n }, () => new Array(n).fill(0));
    const JTr = new Array(n).fill(0);
    for (let a = 0; a < n; a++) {
      let s = 0;
      for (let i = 0; i < m; i++) s += J[a][i] * r0[i];
      JTr[a] = -s;
      for (let b = a; b < n; b++) {
        let dot = 0;
        for (let i = 0; i < m; i++) dot += J[a][i] * J[b][i];
        JTJ[a][b] = JTJ[b][a] = dot;
      }
      JTJ[a][a] += lambda * (JTJ[a][a] + 1e-4);
    }

    const dx = solveLinearSystem(JTJ, JTr);
    const saved = vars.map(v => v.get());
    for (let j = 0; j < n; j++) vars[j].set(saved[j] + dx[j]);
    const rNew = evalResiduals();
    let costNew = 0; for (let i = 0; i < m; i++) costNew += rNew[i] * rNew[i];

    if (costNew < cost0) lambda = Math.max(1e-5, lambda * 0.4);
    else { for (let j = 0; j < n; j++) vars[j].set(saved[j]); lambda = Math.min(1e3, lambda * 4.0); }

    const { rms } = computeGlobalStats();
    State.rmsHistory.push(rms);
    if (State.rmsHistory.length > 50) State.rmsHistory.shift();
    drawSolverSparkline();
    refreshAllViews();

    iter++;
    if (iter < maxIters && rms > 0.03) {
      if (silent) step();
      else setTimeout(step, 28);
    } else {
      State.isSolving = false;
      if (onDone) onDone(rms);
    }
  };
  step();
}

function runStage1Rotations(onDone) {
  solverLog('Stage 1 (O1): Solving camera rotations in SO(3)...', 'info');
  runLMSolver('rot', 8, null, false, rms => {
    solverLog(`Stage 1 complete → RMS ${rms.toFixed(2)} px`, 'ok');
    if (onDone) onDone();
  });
}

function runStage2Linear(onDone) {
  solverLog('Stage 2 (O2): Solving camera positions & block symbols...', 'info');
  runLMSolver('lin', 8, null, false, rms => {
    solverLog(`Stage 2 complete → RMS ${rms.toFixed(2)} px`, 'ok');
    if (onDone) onDone();
  });
}

function runStage3LM(maxIters = 14, subtreeRootId = null, silent = false, onDone = null) {
  if (!silent) solverLog(`Stage 3 (LM): Nonlinear refinement${subtreeRootId ? ' [' + subtreeRootId + ']' : ''}...`, 'info');
  runLMSolver('all', maxIters, subtreeRootId, silent, rms => {
    if (!silent) solverLog(`Stage 3 converged → RMS ${rms.toFixed(2)} px`, 'ok');
    if (onDone) onDone(rms);
  });
}

function runFull3StageSolve() {
  if (State.isSolving) return;
  pushUndo('Full 3-Stage Solve');
  State.rmsHistory = [computeGlobalStats().rms];
  runStage1Rotations(() => runStage2Linear(() => runStage3LM(14, null, false, rms => {
    showToast(`3-Stage Solve converged (RMS: ${rms.toFixed(2)} px)`);
  })));
}

function triggerLiveSolver() {
  if (!State.liveSolver || State.isSolving) return;
  clearTimeout(State.liveSolverTimer);
  State.liveSolverTimer = setTimeout(() => {
    runStage3LM(5, null, true);
  }, 110);
}

function perturbScene(camsOnly = false) {
  pushUndo(camsOnly ? 'Perturb Cameras' : 'Perturb Model & Cameras');
  if (!camsOnly) {
    Object.values(State.symbols).forEach(s => { if (!s.isConst) s.value *= (0.82 + Math.random() * 0.36); });
  }
  State.cameras.forEach(cam => {
    if (!cam.locks.X) cam.ext.X += (Math.random() - 0.5) * 0.70;
    if (!cam.locks.Y) cam.ext.Y += (Math.random() - 0.5) * 0.38;
    if (!cam.locks.Z) cam.ext.Z += (Math.random() - 0.5) * 0.70;
    if (!cam.locks.RX) cam.ext.RX += (Math.random() - 0.5) * 7.0;
    if (!cam.locks.RY) cam.ext.RY += (Math.random() - 0.5) * 10.0;
  });
  const { rms } = computeGlobalStats();
  State.rmsHistory = [rms];
  drawSolverSparkline();
  refreshAllViews();
  solverLog(`Perturbed ${camsOnly ? 'cameras' : 'model & cameras'} → RMS ${rms.toFixed(2)} px`, 'warn');
  showToast(`Perturbed scene (RMS: ${rms.toFixed(2)} px)`);
}

