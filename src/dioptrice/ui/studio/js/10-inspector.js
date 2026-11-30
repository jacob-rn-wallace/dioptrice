function setInspectorTab(tab) {
  State.activeTab = tab;
  document.querySelectorAll('.inspector-tabs .tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
  document.querySelectorAll('.inspector-body .tab-pane').forEach(p => p.classList.toggle('active', p.id === 'tab-' + tab));
  if (tab === 'solver') drawSolverSparkline();
  if (tab === 'vdtm') renderVDTMMaskSummary();
}

function selectBlock(blockId) {
  if (!State.blocks[blockId]) return;
  State.selectedBlockId = blockId;
  renderOutliner();
  renderBlockInspector();
  render3DViewport();
}

function selectCamera(camId) {
  if (!State.cameras.some(c => c.id === camId)) return;
  State.selectedCameraId = camId;
  State.selectedFeatureId = null;
  State.view2D.zoom = 1; State.view2D.panX = 0; State.view2D.panY = 0;
  refreshAllViews();
}

function addChildBlock(type) {
  pushUndo(`Add ${type}`);
  const pid = State.blocks[State.selectedBlockId] ? State.selectedBlockId : 'ground_plane';
  const tmpl = BlockTemplates[type] || BlockTemplates.box;
  let name = `${type}_${Object.keys(State.blocks).length}`;
  while (State.blocks[name]) name += '_1';
  const params = {};
  Object.entries(tmpl.defaultParams).forEach(([k, v]) => {
    const sn = `${name}_${k}`;
    State.symbols[sn] = { name: sn, value: v, isConst: !!(tmpl.lockedParams && tmpl.lockedParams.includes(k)) };
    params[k] = sn;
  });
  State.blocks[name] = {
    id: name, name, type, parentId: pid, visible: true, params,
    relation: makeRel({ tx: { blockBound: 'CTR', parentBound: 'CTR' }, ty: { blockBound: 'MIN', parentBound: 'MAX' }, tz: { blockBound: 'CTR', parentBound: 'CTR' } })
  };
  State.selectedBlockId = name;
  refreshAllViews();
  showToast(`Added ${tmpl.label} "${name}" under ${pid}`);
}

function deleteSelectedBlock() {
  const id = State.selectedBlockId;
  if (!id || id === 'ground_plane') { showToast('Cannot delete root ground_plane'); return; }
  pushUndo(`Delete ${id}`);
  const pid = State.blocks[id].parentId || 'ground_plane';
  getChildBlocks(id).forEach(ch => ch.parentId = pid);
  delete State.blocks[id];
  cleanupUnusedSymbols();
  if (State.selectedEdge && State.selectedEdge.blockId === id) State.selectedEdge = null;
  State.selectedBlockId = pid;
  refreshAllViews();
  showToast(`Deleted "${id}"`);
}

function syncGlobalTelemetry() {
  const { rms, links } = computeGlobalStats();
  const pill = document.getElementById('global-rms-pill');
  if (pill) {
    pill.classList.remove('warn', 'bad');
    if (rms > 2.0) pill.classList.add('bad');
    else if (rms >= 0.5) pill.classList.add('warn');
  }
  const txt = document.getElementById('global-rms-text');
  if (txt) txt.textContent = `RMS: ${rms.toFixed(2)} px · ${links} links`;

  const freeCnt = collectFreeVariables('all', null).length;
  const elFree = document.getElementById('solver-free-params');
  const elCorr = document.getElementById('solver-corr-cnt');
  const elRms  = document.getElementById('solver-rms-val');
  if (elFree) elFree.textContent = freeCnt;
  if (elCorr) elCorr.textContent = links;
  if (elRms)  elRms.textContent  = rms.toFixed(2);
}

function renderOutliner() {
  const root = document.getElementById('outliner-tree');
  if (!root) return;
  root.innerHTML = '';

  const walk = (id, depth) => {
    const blk = State.blocks[id];
    if (!blk) return;
    const children = getChildBlocks(id);
    const collapsed = !!State.collapsedNodes[id];
    const shared = Object.values(blk.params).some(s => getSymbolRefCount(s) > 1);
    const isSymGlow = State.hoveredSymbol && blockUsesSymbol(id, State.hoveredSymbol);

    const row = document.createElement('div');
    row.className = 'tree-row'
      + (id === State.selectedBlockId ? ' selected' : '')
      + (isSymGlow ? ' sym-highlight' : '')
      + (blk.visible === false ? ' hidden-node' : '');
    row.style.paddingLeft = (6 + depth * 13) + 'px';

    const chev = document.createElement('span');
    chev.className = 'tree-chevron' + (collapsed ? ' collapsed' : '');
    if (children.length) {
      chev.innerHTML = '<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="6 9 12 15 18 9"/></svg>';
      chev.addEventListener('click', e => { e.stopPropagation(); State.collapsedNodes[id] = !collapsed; renderOutliner(); });
    }
    row.appendChild(chev);

    const ico = document.createElement('span');
    ico.className = 'tree-icon';
    ico.innerHTML = '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="12 2 22 7.5 22 16.5 12 22 2 16.5 2 7.5 12 2"/></svg>';
    row.appendChild(ico);

    const nm = document.createElement('span');
    nm.className = 'tree-name';
    nm.textContent = blk.name;
    row.appendChild(nm);

    if (shared) {
      const b = document.createElement('span');
      b.className = 'tree-badge';
      b.textContent = 'SYM';
      row.appendChild(b);
    }

    const eye = document.createElement('button');
    eye.className = 'tree-eye' + (blk.visible === false ? ' off' : '');
    eye.title = 'Toggle Visibility';
    eye.innerHTML = blk.visible === false ? '◌' : '◉';
    eye.addEventListener('click', e => { e.stopPropagation(); blk.visible = blk.visible === false ? true : false; renderOutliner(); render3DViewport(); render2DViewport(); });
    row.appendChild(eye);

    row.addEventListener('click', () => { selectBlock(id); setInspectorTab('block'); });
    root.appendChild(row);

    if (!collapsed) children.forEach(ch => walk(ch.id, depth + 1));
  };
  walk('ground_plane', 0);
}

function renderBlockInspector() {
  const blk = State.blocks[State.selectedBlockId];
  if (!blk) return;
  document.getElementById('insp-blk-type').textContent = (blk.type || 'box').toUpperCase();
  document.getElementById('insp-blk-name').value = blk.name;

  const pSel = document.getElementById('insp-blk-parent');
  pSel.innerHTML = '';
  if (blk.id === 'ground_plane') {
    pSel.add(new Option('(root)', ''));
    pSel.disabled = true;
  } else {
    pSel.disabled = false;
    Object.values(State.blocks).forEach(b => {
      if (b.id !== blk.id) pSel.add(new Option(b.name, b.id, false, b.id === blk.parentId));
    });
  }

  const chWrap = document.getElementById('insp-children-chips');
  chWrap.innerHTML = '';
  const chs = getChildBlocks(blk.id);
  if (!chs.length) {
    chWrap.innerHTML = '<span style="font-size:10px;color:var(--text-muted);">None</span>';
  } else {
    chs.forEach(ch => {
      const chip = document.createElement('span');
      chip.className = 'child-chip';
      chip.textContent = ch.name;
      chip.addEventListener('click', () => selectBlock(ch.id));
      chWrap.appendChild(chip);
    });
  }

  // Symbol datalist for autocomplete equating
  const dl = document.getElementById('symbol-datalist');
  dl.innerHTML = Object.keys(State.symbols).map(s => `<option value="${s}"></option>`).join('');

  // Visual Symbol Pills
  const pList = document.getElementById('insp-params-list');
  pList.innerHTML = '';
  const entries = Object.entries(blk.params);
  if (!entries.length) {
    pList.innerHTML = '<span style="font-size:10.5px;color:var(--text-muted);">Root reference plane (no scalar parameters)</span>';
  }
  entries.forEach(([slot, symName]) => {
    const sym = State.symbols[symName] || { name: symName, value: 1.0, isConst: false };
    const refs = getSymbolRefCount(symName);

    const card = document.createElement('div');
    card.className = 'sym-card' + (sym.isConst ? ' locked' : '');
    card.addEventListener('mouseenter', () => { State.hoveredSymbol = symName; renderOutliner(); render3DViewport(); });
    card.addEventListener('mouseleave', () => { State.hoveredSymbol = null; renderOutliner(); render3DViewport(); });

    const top = document.createElement('div');
    top.className = 'sym-card-top';
    top.innerHTML = `<span class="sym-slot">${slot}</span><span class="sym-token${refs > 1 ? ' shared' : ''}${sym.isConst ? ' locked' : ''}">${symName}${refs > 1 ? ' ×' + refs : ''}</span>`;
    card.appendChild(top);

    const ctrls = document.createElement('div');
    ctrls.className = 'sym-controls';

    const dec = document.createElement('button'); dec.className = 'step-btn'; dec.textContent = '−'; dec.title = '-10%';
    dec.addEventListener('click', () => { pushUndo(`Step ${symName}`); sym.value = Math.max(0.02, +(sym.value * 0.9).toFixed(4)); refreshAllViews(); triggerLiveSolver(); });

    const valIn = document.createElement('input');
    valIn.type = 'text'; valIn.className = 'input input-mono'; valIn.style.flex = '1'; valIn.value = sym.value.toFixed(4);
    valIn.addEventListener('change', () => {
      const v = parseFloat(valIn.value);
      if (!isNaN(v)) { pushUndo(`Edit ${symName}`); sym.value = Math.max(0.02, v); refreshAllViews(); triggerLiveSolver(); }
    });

    const inc = document.createElement('button'); inc.className = 'step-btn'; inc.textContent = '+'; inc.title = '+10%';
    inc.addEventListener('click', () => { pushUndo(`Step ${symName}`); sym.value = +(sym.value * 1.1).toFixed(4); refreshAllViews(); triggerLiveSolver(); });

    const lock = document.createElement('button');
    lock.className = 'lock-toggle' + (sym.isConst ? ' locked' : '');
    lock.title = sym.isConst ? 'Constant (Locked)' : 'Free Variable';
    lock.innerHTML = sym.isConst ? '🔒' : '🔓';
    lock.addEventListener('click', () => { sym.isConst = !sym.isConst; refreshAllViews(); });

    ctrls.append(dec, valIn, inc, lock);
    card.appendChild(ctrls);

    // Equate / Split row
    const eqRow = document.createElement('div');
    eqRow.className = 'sym-equate-row';
    const eqIn = document.createElement('input');
    eqIn.type = 'text'; eqIn.className = 'input input-mono'; eqIn.setAttribute('list', 'symbol-datalist');
    eqIn.style.flex = '1'; eqIn.style.height = '21px'; eqIn.value = symName; eqIn.title = 'Rename or equate to existing symbol';
    eqIn.addEventListener('change', () => {
      const nn = eqIn.value.trim().replace(/\s+/g, '_');
      if (!nn || nn === symName) return;
      pushUndo(`Equate ${slot} -> ${nn}`);
      if (State.symbols[nn]) { blk.params[slot] = nn; cleanupUnusedSymbols(); showToast(`Equated ${slot} = ${nn} (×${getSymbolRefCount(nn)})`); }
      else if (refs === 1) { State.symbols[nn] = { name: nn, value: sym.value, isConst: sym.isConst }; blk.params[slot] = nn; delete State.symbols[symName]; }
      else { State.symbols[nn] = { name: nn, value: sym.value, isConst: false }; blk.params[slot] = nn; }
      refreshAllViews();
    });
    eqRow.appendChild(eqIn);

    if (refs > 1) {
      const spl = document.createElement('button'); spl.className = 'btn btn-sm'; spl.textContent = 'Split';
      spl.addEventListener('click', () => {
        pushUndo(`Split ${slot}`);
        let nn = `${blk.name}_${slot}`;
        while (State.symbols[nn]) nn += '_1';
        State.symbols[nn] = { name: nn, value: sym.value, isConst: false };
        blk.params[slot] = nn;
        refreshAllViews();
        showToast(`Split ${slot} into unique symbol "${nn}"`);
      });
      eqRow.appendChild(spl);
    }
    card.appendChild(eqRow);
    pList.appendChild(card);
  });

  // Spatial Relations
  const rel = blk.relation;
  document.getElementById('insp-axis-aligned').classList.toggle('active-cyan', !!rel.axisAligned);
  const relList = document.getElementById('insp-relations-list');
  relList.innerHTML = '';
  [['X', 'tx'], ['Y', 'ty'], ['Z', 'tz']].forEach(([lbl, key]) => {
    const ax = rel[key];
    const row = document.createElement('div');
    row.className = 'constraint-row';

    const chip = document.createElement('button');
    chip.className = 'axis-chip' + (ax.constrained ? ' constrained' : '');
    chip.textContent = lbl;
    chip.title = ax.constrained ? 'Constrained to Parent BBox' : 'Free Translation Offset';
    chip.addEventListener('click', () => { ax.constrained = !ax.constrained; refreshAllViews(); });
    row.appendChild(chip);

    if (ax.constrained) {
      const ord = ['MIN', 'CTR', 'MAX'];
      const b1 = document.createElement('button'); b1.className = 'bound-pill';
      b1.innerHTML = `<span class="bound-sub">BLK</span> ${ax.blockBound}`;
      b1.addEventListener('click', () => { ax.blockBound = ord[(ord.indexOf(ax.blockBound) + 1) % 3]; refreshAllViews(); });
      const b2 = document.createElement('button'); b2.className = 'bound-pill';
      b2.innerHTML = `<span class="bound-sub">PAR</span> ${ax.parentBound}`;
      b2.addEventListener('click', () => { ax.parentBound = ord[(ord.indexOf(ax.parentBound) + 1) % 3]; refreshAllViews(); });
      row.append(b1, b2);
    } else {
      const inp = document.createElement('input');
      inp.type = 'text'; inp.className = 'input input-mono'; inp.style.flex = '1'; inp.style.height = '23px';
      inp.value = Number(ax.value || 0).toFixed(4);
      inp.addEventListener('change', () => { const v = parseFloat(inp.value); if (!isNaN(v)) { ax.value = v; refreshAllViews(); } });
      const lck = document.createElement('button');
      lck.className = 'lock-toggle' + (ax.isConst ? ' locked' : '');
      lck.innerHTML = ax.isConst ? '🔒' : '🔓';
      lck.addEventListener('click', () => { ax.isConst = !ax.isConst; renderBlockInspector(); });
      row.append(inp, lck);
    }
    relList.appendChild(row);
  });

  document.getElementById('insp-twirl-toggle').classList.toggle('constrained', !!rel.twirl.enabled);
  document.getElementById('insp-twirl-axis').textContent = rel.twirl.axis || 'Y';
  document.getElementById('insp-twirl-angle').value = Number(rel.twirl.angle || 0).toFixed(1);
  document.getElementById('insp-twirl-lock').classList.toggle('locked', !!rel.twirl.isConst);
}

function renderCameraInspector() {
  const cam = State.cameras.find(c => c.id === State.selectedCameraId);
  const extGrid = document.getElementById('cam-extrinsic-grid');
  const intrGrid = document.getElementById('cam-intrinsic-grid');
  if (!cam) {
    document.getElementById('insp-cam-name').textContent = 'No Camera';
    document.getElementById('insp-cam-res').textContent = '—';
    document.getElementById('cam-mask-pct').textContent = '0.0%';
    extGrid.innerHTML = '<div style="grid-column:1/-1;font-size:10.5px;color:var(--text-muted);">Import a photo to configure camera pose.</div>';
    intrGrid.innerHTML = '<div style="grid-column:1/-1;font-size:10.5px;color:var(--text-muted);">No intrinsics loaded.</div>';
    return;
  }
  const entry = getPhotoEntry(cam);
  document.getElementById('insp-cam-name').textContent = cam.id;
  document.getElementById('insp-cam-res').textContent = entry ? `${entry.width}×${entry.height}` : '768×512';
  document.getElementById('cam-mask-pct').textContent = (entry ? entry.maskPct : 0).toFixed(1) + '%';
  document.getElementById('cam-apply-dist').checked = State.applyDistToReproj;

  extGrid.innerHTML = '';
  ['X', 'RX', 'Y', 'RY', 'Z', 'RZ'].forEach(k => {
    const f = document.createElement('div'); f.className = 'cam-field';
    f.innerHTML = `<label>${k}</label>`;
    const wrap = document.createElement('div'); wrap.className = 'cam-input-wrap';
    const inp = document.createElement('input');
    inp.type = 'text'; inp.className = 'input input-mono'; inp.style.flex = '1';
    inp.value = Number(cam.ext[k]).toFixed(3);
    inp.addEventListener('change', () => { const v = parseFloat(inp.value); if (!isNaN(v)) { cam.ext[k] = v; refreshAllViews(); } });
    const lck = document.createElement('button');
    lck.className = 'lock-toggle' + (cam.locks[k] ? ' locked' : '');
    lck.innerHTML = cam.locks[k] ? '🔒' : '🔓';
    lck.addEventListener('click', () => { cam.locks[k] = !cam.locks[k]; renderCameraInspector(); syncGlobalTelemetry(); });
    wrap.append(inp, lck); f.appendChild(wrap); extGrid.appendChild(f);
  });

  intrGrid.innerHTML = '';
  ['u0', 'f', 'v0', 'a', 'k1', 'k2'].forEach(k => {
    const f = document.createElement('div'); f.className = 'cam-field';
    f.innerHTML = `<label>${k}</label>`;
    const inp = document.createElement('input');
    inp.type = 'text'; inp.className = 'input input-mono';
    inp.value = Number(cam.intr[k]).toFixed((k === 'k1' || k === 'k2') ? 4 : 2);
    inp.addEventListener('change', () => { const v = parseFloat(inp.value); if (!isNaN(v)) { cam.intr[k] = v; refreshAllViews(); } });
    f.appendChild(inp); intrGrid.appendChild(f);
  });
}

function renderEdgesInspector() {
  const cam = State.cameras.find(c => c.id === State.selectedCameraId);
  const list = document.getElementById('insp-edges-list');
  if (!cam) {
    document.getElementById('edges-cam-lbl').textContent = 'No Photo';
    document.getElementById('stat-total-edges').textContent = '0';
    document.getElementById('stat-linked-edges').textContent = '0';
    document.getElementById('stat-photo-rms').textContent = '0.00';
    list.innerHTML = '<div style="font-size:10.5px;color:var(--text-muted);padding:4px;">Import a photograph and mark edges with the Edge (E) tool.</div>';
    return;
  }
  const stats = computeCameraStats(cam);
  document.getElementById('edges-cam-lbl').textContent = cam.id;
  document.getElementById('stat-total-edges').textContent = stats.total;
  document.getElementById('stat-linked-edges').textContent = stats.linked;
  document.getElementById('stat-photo-rms').textContent = stats.rms.toFixed(2);

  list.innerHTML = '';
  (cam.features || []).forEach(feat => {
    const err = computeEdgeError(cam, feat);
    const row = document.createElement('div');
    row.className = 'edge-row' + (feat.id === State.selectedFeatureId ? ' selected' : '');
    const badgeCls = err ? ('err-' + getErrorClass(err.rms)) : 'err-none';
    const lbl = feat.corr ? `${feat.corr.blockId}#${feat.corr.edgeIndex}` : 'Unlinked';
    row.innerHTML = `<span class="mono">#${feat.id} · ${lbl}</span><span class="err-badge ${badgeCls}">${err ? err.rms.toFixed(2) + ' px' : '—'}</span>`;
    row.addEventListener('click', () => { State.selectedFeatureId = feat.id; render2DViewport(); renderEdgesInspector(); });
    list.appendChild(row);
  });
}

function renderVDTMMaskSummary() {
  const wrap = document.getElementById('vdtm-mask-summary');
  if (!wrap) return;
  wrap.innerHTML = '';
  if (!State.cameras.length) {
    wrap.innerHTML = '<div style="font-size:10.5px;color:var(--text-muted);">No photographs loaded.</div>';
    return;
  }
  State.cameras.forEach(cam => {
    const entry = getPhotoEntry(cam);
    const pct = entry ? entry.maskPct : 0;
    const row = document.createElement('div');
    row.className = 'mask-summary-row';
    row.innerHTML = `<span class="mono" style="color:var(--text-primary);">${cam.id}</span><span class="mask-pct-pill">${pct.toFixed(1)}%</span>`;
    wrap.appendChild(row);
  });
}

function renderFilmstrip() {
  const strip = document.getElementById('filmstrip-panel');
  if (!strip) return;
  strip.innerHTML = '';
  if (!State.cameras.length) {
    const empty = document.createElement('div');
    empty.className = 'film-empty-card';
    empty.innerHTML = '<span style="font-size:13px;font-weight:700;color:var(--cyan-bright);">+ Import Photos</span><span style="font-size:10px;">Load PNG/JPG images to start modeling</span>';
    empty.addEventListener('click', () => document.getElementById('file-import').click());
    strip.appendChild(empty);
    return;
  }
  State.cameras.forEach(cam => {
    const entry = getPhotoEntry(cam);
    const stats = computeCameraStats(cam);
    const card = document.createElement('div');
    card.className = 'film-card' + (cam.id === State.selectedCameraId ? ' active' : '');
    const cls = getErrorClass(stats.rms);
    card.innerHTML = `
      <div class="film-thumb-wrap">
        <img src="${entry ? entry.thumbUrl : ''}" alt="${cam.id}" />
        <div class="film-badges">
          <span class="film-chip">${stats.linked}L</span>
          <span class="film-chip ${cls}">${stats.rms.toFixed(2)}px</span>
        </div>
      </div>
      <div class="film-meta">
        <span class="film-name mono">${cam.id}</span>
        ${entry && entry.maskPct > 0.1 ? `<span class="mask-pct-pill" style="font-size:8.5px;padding:0 4px;">M</span>` : ''}
      </div>`;
    card.addEventListener('click', () => selectCamera(cam.id));
    strip.appendChild(card);
  });
}

function refreshAllViews() {
  solveModelHierarchy();
  syncGlobalTelemetry();
  renderOutliner();
  renderBlockInspector();
  renderCameraInspector();
  renderEdgesInspector();
  renderVDTMMaskSummary();
  renderFilmstrip();
  render3DViewport();
  render2DViewport();
}

