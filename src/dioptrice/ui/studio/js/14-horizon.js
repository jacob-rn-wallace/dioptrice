/* ============================================================================
   14. HORIZON (OUTLINE) MARKING for curved solids: dome, cylinder, cone.
   A curved solid has no straight edges to click. Its image shows an outline,
   the horizon where the surface turns away from the camera, and the user
   clicks several points along it (5 or more advised). The backend fits the
   solid so that its predicted outline passes through those points.
   - dome: a true half sphere; the horizon is the circle of tangent rays
   - cylinder / cone / frustum: the outline is the convex hull of the two
     projected circles (sides plus the visible rim arcs)
   Marks live in cam.limbs = [{ id, blockId, points: [{x, y}] }].
   ============================================================================ */
function curvedBlocks() {
  return Object.values(State.blocks).filter(b => (BlockTemplates[b.type] || {}).curved);
}

// World-space description of a curved block: kind, centre line and radii.
function curvedInfo(blockId) {
  const sb = SolvedBlocks[blockId];
  if (!sb) return null;
  const tm = BlockTemplates[sb.block.type];
  if (!tm || !tm.curved) return null;
  const pv = {};
  Object.entries(sb.block.params).forEach(([k, s]) => pv[k] = getSymbolValue(s));
  const o = Mat4.transformPoint(sb.worldMat, [0, 0, 0]);
  const u = Vec3.norm(Vec3.sub(Mat4.transformPoint(sb.worldMat, [0, 1, 0]), o));
  if (tm.curved === 'sphere') return { kind: 'sphere', centre: o, up: u, r: Math.max(0.04, pv.radius) };
  const h = Math.max(0.04, pv.height);
  return { kind: 'round', base: o, up: u, h, r0: Math.max(0, pv.radius), r1: Math.max(0, tm.curved === 'cone' ? pv.top_radius : pv.radius) };
}

function convexHull2D(pts) {
  const p = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p;
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], up = [];
  for (const q of p) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
  for (let i = p.length - 1; i >= 0; i--) { const q = p[i]; while (up.length >= 2 && cross(up[up.length - 2], up[up.length - 1], q) <= 0) up.pop(); up.push(q); }
  lo.pop(); up.pop();
  return lo.concat(up);
}

// Predicted outline of a curved block in a camera: an array of polylines in image pixels.
function predictedOutline(cam, blockId) {
  const info = curvedInfo(blockId);
  if (!info) return [];
  const C = [cam.ext.X, cam.ext.Y, cam.ext.Z];
  const proj = pts => { const q = pts.map(p => projectPointToCamera(cam, p, false)); return q.some(x => !x) ? null : q.map(x => [x[0], x[1], x[2]]); };  // [u, v, depth]
  const frame = n => { const a = Vec3.norm(Vec3.cross(n, Math.abs(n[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0])); return [a, Vec3.cross(n, a)]; };
  const ring = (c, r, a, b, n = 96) => Array.from({ length: n }, (_, i) => {
    const t = 2 * Math.PI * i / n; return Vec3.add(c, Vec3.add(Vec3.scale(a, r * Math.cos(t)), Vec3.scale(b, r * Math.sin(t))));
  });
  if (info.kind === 'sphere') {
    const v = Vec3.sub(C, info.centre), D = Math.hypot(v[0], v[1], v[2]);
    if (D <= info.r * 1.001) return [];
    const w = Vec3.scale(v, 1 / D), [a, b] = frame(w);
    const p0 = Vec3.add(info.centre, Vec3.scale(w, info.r * info.r / D)), rho = info.r * Math.sqrt(1 - info.r * info.r / (D * D));
    const pts = ring(p0, rho, a, b, 120);
    const ok = pts.map(p => Vec3.dot(Vec3.sub(p, info.centre), info.up) >= 0);   // curved part only
    const runs = []; let cur = [];
    const start = ok.indexOf(false);
    for (let k = 0; k < pts.length; k++) {
      const i = start < 0 ? k : (start + k) % pts.length;
      if (ok[i]) cur.push(pts[i]); else if (cur.length) { runs.push(cur); cur = []; }
    }
    if (cur.length) runs.push(cur);
    return runs.map(proj).filter(r => r && r.length > 1);
  }
  const [a, b] = frame(info.up);
  const bot = ring(info.base, info.r0, a, b), top = ring(Vec3.add(info.base, Vec3.scale(info.up, info.h)), info.r1, a, b);
  const uv = proj(bot.concat(top));
  if (!uv) return [];
  const hull = convexHull2D(uv);
  return hull.length > 2 ? [hull.concat([hull[0]])] : [];
}

function distToPolylines(x, y, polylines) {
  let best = Infinity;
  for (const pl of polylines) for (let i = 0; i + 1 < pl.length; i++) {
    const [x1, y1] = pl[i], [x2, y2] = pl[i + 1];
    const dx = x2 - x1, dy = y2 - y1, L2 = dx * dx + dy * dy || 1e-12;
    const t = Math.max(0, Math.min(1, ((x - x1) * dx + (y - y1) * dy) / L2));
    best = Math.min(best, Math.hypot(x - (x1 + t * dx), y - (y1 + t * dy)));
  }
  return best;
}

function limbError(cam, limb) {
  const pl = predictedOutline(cam, limb.blockId);
  if (!pl.length || !limb.points.length) return null;
  const d = limb.points.map(p => distToPolylines(p.x, p.y, pl));
  return { mean: d.reduce((s, v) => s + v, 0) / d.length, max: Math.max(...d) };
}

// ---- 2D viewport drawing -------------------------------------------------
function drawHorizonOverlay(ctx, cam, scale) {
  solveModelHierarchy();
  if (State.showReproj) {
    ctx.save();
    ctx.setLineDash([6 / scale, 4 / scale]); ctx.lineWidth = 1.6 / scale; ctx.strokeStyle = 'rgba(251, 146, 60, 0.9)';
    curvedBlocks().forEach(b => predictedOutline(cam, b.id).forEach(pl => {
      ctx.beginPath(); pl.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)); ctx.stroke();
    }));
    ctx.restore();
  }
  const draw = (limb, pending) => {
    const err = pending ? null : limbError(cam, limb);
    const col = pending ? '#facc15' : (err && State.showHeatmap ? getHeatmapColor(err.mean) : '#fb923c');
    ctx.lineWidth = 2 / scale; ctx.strokeStyle = col; ctx.fillStyle = col;
    ctx.beginPath(); limb.points.forEach((p, i) => i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)); ctx.stroke();
    limb.points.forEach(p => { ctx.beginPath(); ctx.arc(p.x, p.y, 3.5 / scale, 0, 2 * Math.PI); ctx.fill(); });
  };
  (cam.limbs || []).forEach(l => draw(l, false));
  const pend = State.pendingHorizon;
  if (pend && pend.camId === cam.id && pend.points.length) draw(pend, true);
}

// ---- tool ------------------------------------------------------------------
function horizonClick(cam, pt) {
  const b = State.blocks[State.selectedBlockId];
  if (!b || !(BlockTemplates[b.type] || {}).curved) {
    showToast('Select a dome, cylinder or cone block first, then mark its silhouette edge'); return;
  }
  if (!State.pendingHorizon || State.pendingHorizon.camId !== cam.id || State.pendingHorizon.blockId !== b.id) {
    State.pendingHorizon = { camId: cam.id, blockId: b.id, points: [] };
  }
  State.pendingHorizon.points.push({ x: pt.ix, y: pt.iy });
  showToast(`Silhouette edge of ${b.id}: ${State.pendingHorizon.points.length} point(s). Click along the outline (5+ advised); Enter or right-click finishes`);
  render2DViewport();
}

function finishHorizon() {
  const p = State.pendingHorizon;
  if (!p) return;
  if (p.points.length < 3) { showToast('A silhouette edge needs at least 3 points (5 or more advised)'); return; }
  const cam = State.cameras.find(c => c.id === p.camId);
  if (!cam) { State.pendingHorizon = null; return; }
  pushUndo(`Mark silhouette edge of ${p.blockId}`);
  cam.limbs = (cam.limbs || []).filter(l => l.blockId !== p.blockId);
  cam.limbs.push({ id: State.nextFeatureId++, blockId: p.blockId, points: p.points });
  State.pendingHorizon = null;
  refreshAllViews();
  showToast(`Horizon of ${p.blockId} saved (${p.points.length} points)`);
}

function cancelHorizon(lastOnly) {
  const p = State.pendingHorizon;
  if (!p) return false;
  if (lastOnly && p.points.length > 1) p.points.pop(); else State.pendingHorizon = null;
  render2DViewport();
  return true;
}

function deleteHorizonOfSelectedBlock() {
  const cam = State.cameras.find(c => c.id === State.selectedCameraId);
  if (!cam || !(cam.limbs || []).some(l => l.blockId === State.selectedBlockId)) return false;
  pushUndo(`Delete horizon of ${State.selectedBlockId}`);
  cam.limbs = cam.limbs.filter(l => l.blockId !== State.selectedBlockId);
  refreshAllViews();
  return true;
}

// Synthetic horizon clicks along the true outline (used by the demo project): n points by arc length.
// Only clicks a person could make: a click whose line of sight is blocked by another block is dropped.
function syntheticHorizon(cam, blockId, n = 8) {
  const pls = predictedOutline(cam, blockId);
  if (!pls.length) return null;
  const lens = pls.map(pl => pl.slice(1).reduce((s, q, i) => s + Math.hypot(q[0] - pl[i][0], q[1] - pl[i][1]), 0));
  const total = lens.reduce((a, b) => a + b, 0);
  const pts = [];
  for (let k = 0; k < n; k++) {
    let s = (k + 0.5) / n * total;
    for (let r = 0; r < pls.length; r++) {
      if (s <= lens[r]) {
        const pl = pls[r]; let acc = 0;
        for (let i = 0; i + 1 < pl.length; i++) {
          const L = Math.hypot(pl[i + 1][0] - pl[i][0], pl[i + 1][1] - pl[i][1]);
          if (acc + L >= s) {
            const t = (s - acc) / (L || 1);
            pts.push({ x: pl[i][0] + t * (pl[i + 1][0] - pl[i][0]), y: pl[i][1] + t * (pl[i + 1][1] - pl[i][1]), z: pl[i][2] + t * (pl[i + 1][2] - pl[i][2]) });
            break;
          }
          acc += L;
        }
        break;
      }
      s -= lens[r];
    }
  }
  const W = 768, H = 512;
  const tris = sceneTriangles(blockId);   // every other block
  const o = [cam.ext.X, cam.ext.Y, cam.ext.Z];
  const seen = pts.filter(p => p.x > 4 && p.x < W - 4 && p.y > 4 && p.y < H - 4 &&
    !segBlocked(o, Vec3.add(o, Vec3.scale(pixelRayWorld(cam, p.x, p.y), p.z)), tris, 0.01));
  return seen.length >= 4 ? seen.map(p => ({ x: p.x, y: p.y })) : null;
}
