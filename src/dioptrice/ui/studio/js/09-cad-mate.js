/* ============================================================================
   9. UI SYNC, OUTLINER, CONTEXT INSPECTOR, FILMSTRIP & MODERN EXPORT
   ============================================================================ */
function setRenderMode(mode) {
  State.renderMode = mode;
  State.wireframe = mode === 'wire';
  document.getElementById('btn-3d-solid').classList.toggle('active', mode === 'solid');
  document.getElementById('btn-3d-wire').classList.toggle('active', mode === 'wire');
  document.getElementById('btn-3d-vdtm').classList.toggle('active-vdtm', mode === 'vdtm');
  const badge = document.getElementById('vdtm-mode-badge');
  if (badge) badge.textContent = mode === 'vdtm' ? 'LIVE' : 'STANDBY';
  const tog = document.getElementById('btn-vdtm-toggle');
  if (tog) tog.textContent = mode === 'vdtm' ? 'Return to Solid Viewport' : 'Enable Live VDTM Viewport';
  render3DViewport();
}

function setCADMateMode(on) {
  State.cadMateMode = !!on;
  if (on && State.renderMode === 'vdtm') setRenderMode('solid');
  if (!on) {
    State.cadHover = null;
    State.cadSelection = [];
    const hv = document.getElementById('hud-3d-hover');
    if (hv) hv.style.display = 'none';
  }
  const btn = document.getElementById('btn-3d-mate');
  if (btn) btn.classList.toggle('active-amber', State.cadMateMode);
  syncCADMateBar();
  render3DViewport();
  if (on) showToast('CAD Mate Mode ON — Click any 2 points, edges, or faces to constrain');
}

function axisFromVec(v) {
  const ax = Math.abs(v[0]), ay = Math.abs(v[1]), az = Math.abs(v[2]);
  if (ax >= ay && ax >= az) return { axis: 'X', key: 'tx', idx: 0, sign: v[0] >= 0 ? 1 : -1 };
  if (ay >= ax && ay >= az) return { axis: 'Y', key: 'ty', idx: 1, sign: v[1] >= 0 ? 1 : -1 };
  return { axis: 'Z', key: 'tz', idx: 2, sign: v[2] >= 0 ? 1 : -1 };
}

function getWorldBBox(blockId) {
  const sb = SolvedBlocks[blockId];
  if (!sb) return null;
  let minX=Infinity, maxX=-Infinity, minY=Infinity, maxY=-Infinity, minZ=Infinity, maxZ=-Infinity;
  sb.worldVerts.forEach(p => {
    if (p[0]<minX) minX=p[0]; if (p[0]>maxX) maxX=p[0];
    if (p[1]<minY) minY=p[1]; if (p[1]>maxY) maxY=p[1];
    if (p[2]<minZ) minZ=p[2]; if (p[2]>maxZ) maxZ=p[2];
  });
  return { minX, maxX, minY, maxY, minZ, maxZ };
}

function classifyBoundOnAxis(val, bbox, axis) {
  const mn = bbox['min' + axis], mx = bbox['max' + axis], span = Math.max(1e-4, mx - mn);
  const t = (val - mn) / span;
  if (t < 0.25) return 'MIN';
  if (t > 0.75) return 'MAX';
  return 'CTR';
}

function getCADEntityAnchorW(ent) {
  if (!ent) return null;
  const sb = SolvedBlocks[ent.blockId]; if (!sb) return null;
  if (ent.kind === 'vertex') return sb.worldVerts[ent.vertIndex] || null;
  if (ent.kind === 'edge') {
    const e = sb.localGeom.edges[ent.edgeIndex]; if (!e) return null;
    const a = sb.worldVerts[e[0]], b = sb.worldVerts[e[1]];
    return [0.5*(a[0]+b[0]), 0.5*(a[1]+b[1]), 0.5*(a[2]+b[2])];
  }
  return ent.pointW || null;
}

function pickCADEntity(mx, my) {
  // 1. Vertex priority (< 9px)
  let bestV = null, bestVD = 9;
  for (const v of World3D.hitVerts) {
    const d = Math.hypot(mx - v.x, my - v.y);
    if (d < bestVD && (!bestV || v.depth < bestV.depth + 0.15)) { bestVD = d; bestV = v; }
  }
  if (bestV) {
    return {
      kind: 'vertex', blockId: bestV.blockId, vertIndex: bestV.vertIndex,
      pointW: bestV.worldPt, label: `${bestV.blockId} · Pt #${bestV.vertIndex}`
    };
  }
  // 2. Edge priority (< 7px)
  let bestE = null, bestED = 7;
  for (const e of World3D.hitEdges) {
    const d = distToSeg2D(mx, my, e.x1, e.y1, e.x2, e.y2);
    if (d < bestED && (!bestE || e.depth < bestE.depth + 0.15)) { bestED = d; bestE = e; }
  }
  if (bestE) {
    const ax = axisFromVec(bestE.dirW);
    return {
      kind: 'edge', blockId: bestE.blockId, edgeIndex: bestE.edgeIndex,
      pointW: bestE.midW, dirW: bestE.dirW, lenW: bestE.lenW,
      label: `${bestE.blockId} · Edge #${bestE.edgeIndex} (${ax.axis})`
    };
  }
  // 3. Frontmost face
  for (let i = World3D.hitFaces.length - 1; i >= 0; i--) {
    const f = World3D.hitFaces[i];
    if (pointInPoly2D(mx, my, f.pts)) {
      const ax = axisFromVec(f.normalW);
      const sgn = ax.sign > 0 ? '+' : '-';
      return {
        kind: 'face', blockId: f.blockId, normalW: f.normalW, pointW: f.centerW,
        label: `${f.blockId} · Face (${sgn}${ax.axis})`
      };
    }
  }
  return null;
}

function syncCADMateBar() {
  const bar = document.getElementById('hud-3d-mate');
  if (!bar) return;
  if (!State.cadMateMode) { bar.classList.remove('show'); return; }
  bar.classList.add('show');

  const a = State.cadSelection[0], b = State.cadSelection[1];
  document.getElementById('mate-chip-a').textContent = a ? `A: ${a.label}` : 'A: Click point, edge, or face';
  document.getElementById('mate-chip-b').textContent = b ? `B: ${b.label}` : 'B: Click 2nd entity';

  const actions = document.getElementById('mate-actions');
  actions.innerHTML = '';
  if (!a || !b) return;
  if (a.blockId === b.blockId) {
    actions.innerHTML = '<span style="font-size:10px;color:#fda4af;padding:0 4px;">Pick entities on 2 different blocks</span>';
    return;
  }

  const pair = [a.kind, b.kind].sort().join('-');
  const btns = [];
  if (pair === 'face-face') {
    btns.push({ id: 'coplanar', label: 'Coplanar / Mate', cls: 'active' });
    btns.push({ id: 'center',   label: 'Center',          cls: 'active-cyan' });
    btns.push({ id: 'parallel', label: 'Parallel',        cls: '' });
    btns.push({ id: 'perp',     label: 'Perp 90°',        cls: '' });
  } else if (pair === 'vertex-vertex') {
    btns.push({ id: 'coincident', label: 'Coincident', cls: 'active' });
  } else if (pair === 'edge-edge') {
    btns.push({ id: 'coincident', label: 'Collinear / Snap', cls: 'active' });
    btns.push({ id: 'equal',      label: 'Equal (=)',        cls: 'active-emerald' });
    btns.push({ id: 'parallel',   label: 'Parallel',         cls: '' });
    btns.push({ id: 'perp',       label: 'Perp 90°',         cls: '' });
  } else if (pair === 'face-vertex' || pair === 'edge-face') {
    btns.push({ id: 'coplanar', label: 'On Plane (Coplanar)', cls: 'active' });
    btns.push({ id: 'center',   label: 'Center on Face',      cls: 'active-cyan' });
  } else {
    btns.push({ id: 'coincident', label: 'Coincident', cls: 'active' });
  }

  btns.forEach(item => {
    const bt = document.createElement('button');
    bt.className = 'hud-btn ' + item.cls;
    bt.textContent = item.label;
    bt.addEventListener('click', () => applyCADConstraint(item.id));
    actions.appendChild(bt);
  });
}

function isDescendantBlock(candidateId, ancestorId) {
  let cur = candidateId;
  while (cur) {
    if (cur === ancestorId) return true;
    cur = State.blocks[cur]?.parentId;
  }
  return false;
}

function getEdgePrimarySymbol(blockId, dirW) {
  const blk = State.blocks[blockId]; if (!blk) return null;
  const ax = axisFromVec(dirW).axis.toLowerCase();
  const map = { x: ['x', 'x0', 'x1', 'radius'], y: ['y', 'height'], z: ['z', 'z0', 'z1', 'radius'] };
  for (const slot of (map[ax] || [])) {
    if (blk.params[slot]) return { slot, sym: blk.params[slot] };
  }
  const first = Object.keys(blk.params)[0];
  return first ? { slot: first, sym: blk.params[first] } : null;
}

function applyCADConstraint(constraintType) {
  if (State.cadSelection.length < 2) return;
  let entA = State.cadSelection[0], entB = State.cadSelection[1];
  if (entA.blockId === entB.blockId) return;

  // Ensure entA is the child block and entB is the reference/parent block without creating hierarchy cycles
  if (entA.blockId === 'ground_plane' || isDescendantBlock(entB.blockId, entA.blockId)) {
    [entA, entB] = [entB, entA];
  }
  const child = State.blocks[entA.blockId];
  const refBlk = State.blocks[entB.blockId];
  if (!child || !refBlk || child.id === 'ground_plane') {
    showToast('Cannot constrain root ground_plane');
    return;
  }

  pushUndo(`CAD ${constraintType}: ${child.name} ↔ ${refBlk.name}`);
  solveModelHierarchy();

  // Equal Dimension Constraint (equates underlying parametric symbols!)
  if (constraintType === 'equal' && entA.kind === 'edge' && entB.kind === 'edge') {
    const sA = getEdgePrimarySymbol(child.id, entA.dirW);
    const sB = getEdgePrimarySymbol(refBlk.id, entB.dirW);
    if (sA && sB) {
      child.params[sA.slot] = sB.sym;
      cleanupUnusedSymbols();
      State.selectedBlockId = child.id;
      State.cadSelection = [];
      syncCADMateBar();
      refreshAllViews();
      triggerLiveSolver();
      showToast(`Equal constraint: ${child.name}.${sA.slot} = ${sB.sym} (×${getSymbolRefCount(sB.sym)})`);
      return;
    }
  }

  const childBB = getWorldBBox(child.id);
  const refBB = getWorldBBox(refBlk.id);
  const pA = getCADEntityAnchorW(entA);
  const pB = getCADEntityAnchorW(entB);

  // Re-parent child to refBlk if needed, preserving current world offsets on unconstrained axes
  if (child.parentId !== refBlk.id) {
    const childCtr = [(childBB.minX+childBB.maxX)/2, (childBB.minY+childBB.maxY)/2, (childBB.minZ+childBB.maxZ)/2];
    const refCtr = [(refBB.minX+refBB.maxX)/2, (refBB.minY+refBB.maxY)/2, (refBB.minZ+refBB.maxZ)/2];
    child.parentId = refBlk.id;
    [['X','tx',0],['Y','ty',1],['Z','tz',2]].forEach(([ax, key, i]) => {
      if (!child.relation[key].constrained) child.relation[key].value = +(childCtr[i] - refCtr[i]).toFixed(4);
    });
  }

  if (constraintType === 'parallel') {
    child.relation.axisAligned = true;
    child.relation.twirl.enabled = false;
    child.relation.twirl.angle = 0;
    showToast(`Parallel: ${child.name} aligned with ${refBlk.name}`);
  } else if (constraintType === 'perp') {
    child.relation.axisAligned = true;
    child.relation.twirl.enabled = true;
    child.relation.twirl.axis = 'Y';
    child.relation.twirl.angle = 90;
    showToast(`Perpendicular: ${child.name} rotated 90° about Y relative to ${refBlk.name}`);
  } else if (constraintType === 'coplanar') {
    const faceEnt = entB.kind === 'face' ? entB : (entA.kind === 'face' ? entA : null);
    if (faceEnt) {
      const ax = axisFromVec(faceEnt.normalW);
      const bA = classifyBoundOnAxis(pA[ax.idx], childBB, ax.axis);
      const bB = classifyBoundOnAxis(pB[ax.idx], refBB, ax.axis);
      child.relation.axisAligned = true;
      child.relation[ax.key] = { constrained: true, blockBound: bA, parentBound: bB, value: 0, isConst: false };
      showToast(`Coplanar (${ax.axis}): ${child.name} ${bA} ↔ ${refBlk.name} ${bB}`);
    }
  } else if (constraintType === 'center') {
    const faceEnt = entB.kind === 'face' ? entB : (entA.kind === 'face' ? entA : null);
    const normAxis = faceEnt ? axisFromVec(faceEnt.normalW).axis : 'Y';
    [['X','tx'],['Y','ty'],['Z','tz']].forEach(([ax, key]) => {
      if (ax !== normAxis) {
        child.relation[key] = { constrained: true, blockBound: 'CTR', parentBound: 'CTR', value: 0, isConst: false };
      }
    });
    showToast(`Centered ${child.name} on ${refBlk.name} (tangent to ${normAxis})`);
  } else if (constraintType === 'coincident') {
    const axes = [['X','tx',0],['Y','ty',1],['Z','tz',2]];
    const skipAxis = (entA.kind === 'edge' && entB.kind === 'edge') ? axisFromVec(entB.dirW).axis : null;
    axes.forEach(([ax, key, i]) => {
      if (ax === skipAxis) return;
      const bA = classifyBoundOnAxis(pA[i], childBB, ax);
      const bB = classifyBoundOnAxis(pB[i], refBB, ax);
      child.relation[key] = { constrained: true, blockBound: bA, parentBound: bB, value: 0, isConst: false };
    });
    showToast(`Coincident: snapped ${entA.label} ↔ ${entB.label}`);
  }

  State.selectedBlockId = child.id;
  State.cadSelection = [];
  syncCADMateBar();
  refreshAllViews();
  triggerLiveSolver();
}

