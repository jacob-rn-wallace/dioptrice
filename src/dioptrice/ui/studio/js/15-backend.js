/* ============================================================================
   14. BACKEND SOLVE (Python): dimensions with standard deviations and honest
       "not determined" flags, plus recovered cameras including focal length.
   Sends the project to POST /api/studio/solve (see dioptrice/studio_bridge.py).
   ============================================================================ */
function buildBackendPayload() {
  solveModelHierarchy();
  const world_edges = {};
  Object.entries(SolvedBlocks).forEach(([id, sb]) => {
    world_edges[id] = sb.localGeom.edges.map(([i, j]) => [sb.worldVerts[i], sb.worldVerts[j]]);
  });
  const dsel = document.getElementById('be-distortion');
  return {
    distortion: dsel ? dsel.value : 'none',
    distortion_min_marks: Math.max(1, Math.round(Number((document.getElementById('be-dist-min') || {}).value) || 15)),
    symbols: JSON.parse(JSON.stringify(State.symbols)),
    blocks: JSON.parse(JSON.stringify(State.blocks)),
    world_edges,
    cameras: State.cameras.map(c => {
      const e = getPhotoEntry(c);
      return {
        id: c.id, width: e.width, height: e.height, ext: c.ext, intr: c.intr, locks: c.locks,
        features: (c.features || []).map(f => ({ x1: f.x1, y1: f.y1, x2: f.x2, y2: f.y2, corr: f.corr || null })),
        limbs: (c.limbs || []).map(l => ({ blockId: l.blockId, points: l.points }))
      };
    })
  };
}

function escHtml(s) {
  return String(s).replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
}

function applyBackendResult(rep) {
  pushUndo('Backend solve');
  for (const [name, s] of Object.entries(rep.symbols)) {
    const sym = State.symbols[name];
    // keep the user's value for symbols the data cannot determine
    if (sym && !sym.isConst && (s.status === 'determined' || s.status === 'weak')) sym.value = s.value;
  }
  // twirl angles: keep the user's value for an angle the data cannot determine
  for (const [bid, a] of Object.entries(rep.angles || {})) {
    const blk = State.blocks[bid];
    if (blk && blk.relation.twirl && (a.status === 'determined' || a.status === 'weak')) blk.relation.twirl.angle = a.value;
  }
  for (const [id, c] of Object.entries(rep.cameras)) {
    const cam = State.cameras.find(x => x.id === id);
    if (!cam) continue;
    cam.ext = { ...c.ext };
    cam.intr.f = c.intr.f; cam.intr.u0 = c.intr.u0; cam.intr.v0 = c.intr.v0;
    if (c.intr.k1 !== undefined) { cam.intr.k1 = c.intr.k1; cam.intr.k2 = c.intr.k2 || 0; }
  }
  State.backendReport = rep;
  // links the audit found suspect (excluded from the solution or still fitting badly), drawn in red
  State.suspectLinks = new Set(((rep.audit && rep.audit.excluded) || []).concat((rep.audit && rep.audit.suspect) || [])
    .map(l => `${l.camera}|${l.feature_id}`));
  solveModelHierarchy();
  State.rmsHistory = [computeGlobalStats().rms];
  refreshAllViews();
  renderBackendReport(rep);
}

function auditHtml(rep) {
  const a = rep.audit; if (!a || !a.enabled) return '';
  const row = (l, kind) => `<li><button class="be-link" data-cam="${escHtml(l.camera)}" data-feat="${l.feature_id}">` +
    `${escHtml(l.camera)} · ${escHtml(l.block)} edge ${l.edge_index} · ${l.rms_px2000.toFixed(1)} px</button> ${kind}` +
    (l.fits_instead ? ` — fits ${escHtml(l.fits_instead.block)} edge ${l.fits_instead.edge_index} instead` : '') + '</li>';
  const items = a.excluded.map(l => row(l, 'left out')).concat(a.suspect.map(l => row(l, 'still suspect')));
  if (!items.length) return '<div class="be-sub">Link audit</div><div class="be-foot">No link fits much worse than the rest.</div>';
  return `<div class="be-sub">Link audit: check these links</div><ul class="be-list be-audit">${items.join('')}</ul>` +
    (a.warnings || []).map(w => `<div class="be-foot be-warn">${escHtml(w)}</div>`).join('');
}

function renderBackendReport(rep) {
  const el = document.getElementById('backend-report');
  if (!el) return;
  const fmt = v => (v === null || v === undefined) ? '—' : (Math.abs(v) >= 100 ? v.toFixed(1) : v.toFixed(4));
  const rows = Object.entries(rep.symbols).filter(([, s]) => s.status !== 'unused').map(([name, s]) =>
    `<tr><td class="mono">${escHtml(name)}</td><td class="mono">${fmt(s.value)}</td>` +
    `<td class="mono">${s.sd === null ? '—' : '± ' + fmt(s.sd)}</td>` +
    `<td><span class="be-chip be-${s.status.replace(' ', '-')}">${escHtml(s.status)}</span></td></tr>`).join('');
  const angRows = Object.entries(rep.angles || {}).map(([bid, a]) =>
    `<tr><td class="mono">${escHtml(bid)} twirl ${escHtml(a.axis)}</td><td class="mono">${a.value.toFixed(1)}°</td>` +
    `<td class="mono">${a.sd === null ? '—' : '± ' + a.sd.toFixed(1) + '°'}</td>` +
    `<td><span class="be-chip be-${a.status.replace(' ', '-')}">${escHtml(a.status)}</span></td></tr>`).join('');
  const camRows = Object.entries(rep.cameras).map(([id, c]) =>
    `<tr><td class="mono">${escHtml(id)}</td><td class="mono">f ${c.intr.f.toFixed(0)}</td>` +
    (c.intr.k1 === undefined ? '' : `<td class="mono">k1 ${c.intr.k1.toFixed(3)}${c.k_sd ? ' ± ' + c.k_sd[0].toFixed(3) : ''}</td>`) +
    `<td class="mono">${c.rms_px2000.toFixed(2)} px</td><td class="mono">${c.n_links} links</td></tr>`).join('');
  const list = (items, cls) => items.length
    ? `<ul class="be-list ${cls}">${items.map(t => `<li>${escHtml(t)}</li>`).join('')}</ul>` : '';
  el.innerHTML =
    `<div class="be-head mono">RMS ${rep.overall_rms_px2000 === null ? '—' : rep.overall_rms_px2000.toFixed(2)} px (2000 px scale) · ${rep.n_links} links · ${Object.keys(rep.cameras).length} cameras</div>` +
    `<table class="be-table"><thead><tr><th>Symbol</th><th>Value</th><th>sd</th><th>Status</th></tr></thead><tbody>${rows}</tbody></table>` +
    (angRows ? `<div class="be-sub">Twirl angles (degrees)</div><table class="be-table"><tbody>${angRows}</tbody></table>` : '') +
    `<div class="be-sub">Cameras (focal length solved)</div>` +
    `<table class="be-table"><tbody>${camRows}</tbody></table>` +
    auditHtml(rep) +
    list(rep.warnings, 'be-warn') + list(rep.notes, 'be-note') +
    `<div class="be-foot">sd is the statistical part only (Gauss-Newton); a symbol marked "not determined" has no data on it.</div>`;
  el.querySelectorAll('.be-link').forEach(b => b.addEventListener('click', () => {
    State.selectedCameraId = b.dataset.cam; State.selectedFeatureId = Number(b.dataset.feat);
    refreshAllViews();
  }));
}

let backendBusy = false;
async function solveOnBackend() {
  if (backendBusy || State.isSolving) return;
  const btn = document.getElementById('btn-solve-backend');
  backendBusy = true;
  if (btn) { btn.disabled = true; btn.textContent = 'Solving on backend…'; }
  const t0 = performance.now();
  try {
    showToast('Solving on the Python backend (can take about 30 s)…');
    solverLog('Backend solve started…', 'info');
    const r = await fetch('/api/studio/solve', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(buildBackendPayload())
    });
    let data = null;
    try { data = await r.json(); } catch (e) { /* not JSON: no backend behind this page */ }
    if (!data) throw new Error('no backend reachable (open the Studio through "dioptrice ui", at /studio/)');
    if (!r.ok) throw new Error(data.error || ('HTTP ' + r.status));
    applyBackendResult(data);
    const undet = Object.values(data.symbols).filter(s => s.status === 'not determined').length;
    solverLog(`Backend solve done in ${((performance.now() - t0) / 1000).toFixed(1)} s: ${undet} symbol(s) not determined`, undet ? 'warn' : 'ok');
    showToast('Backend solve complete');
  } catch (e) {
    solverLog('Backend solve failed: ' + e.message, 'warn');
    showToast('Backend solve failed: ' + e.message);
  } finally {
    backendBusy = false;
    if (btn) { btn.disabled = false; btn.textContent = 'Solve with uncertainties'; }
  }
}
