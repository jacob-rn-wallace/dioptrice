/* ============================================================================
   5. PURE-JS 3D STUDIO ENGINE (World Viewer & Live PiP Preview)
   ============================================================================ */
const World3D = {
  target: [0, 0.95, 0],
  radius: 9.8,
  theta: -0.74,
  phi: 1.15,
  fovDeg: 42,
  hitFaces: [],
  hitEdges: [],
  hitVerts: [],
  hitCameras: []
};

function clipPolyNear(pts, near) {
  const out = [], n = pts.length;
  for (let i = 0; i < n; i++) {
    const a = pts[i], b = pts[(i + 1) % n];
    const aIn = a[2] <= -near, bIn = b[2] <= -near;
    if (aIn && bIn) out.push(b);
    else if (aIn && !bIn) {
      const t = (-near - a[2]) / (b[2] - a[2]);
      out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), -near]);
    } else if (!aIn && bIn) {
      const t = (-near - a[2]) / (b[2] - a[2]);
      out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), -near], b);
    }
  }
  return out;
}

function clipSegNear(a, b, near) {
  const aIn = a[2] <= -near, bIn = b[2] <= -near;
  if (!aIn && !bIn) return null;
  if (aIn && bIn) return [a, b];
  const t = (-near - a[2]) / (b[2] - a[2]);
  const mid = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), -near];
  return aIn ? [a, mid] : [mid, b];
}

function renderSceneToContext(ctx, W, H, viewMat, fovDeg, isPiP) {
  const near = 0.15;
  const focalPx = (H * 0.5) / Math.tan((fovDeg * Math.PI / 180) * 0.5);
  const proj = p => [W * 0.5 + (p[0] / (-p[2])) * focalPx, H * 0.5 - (p[1] / (-p[2])) * focalPx, -p[2]];

  // Dark Studio Gradient Backdrop
  const bg = ctx.createLinearGradient(0, 0, 0, H);
  bg.addColorStop(0, isPiP ? '#111827' : '#0b0e17');
  bg.addColorStop(1, isPiP ? '#182032' : '#121826');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  const drawLine3D = (wA, wB, col, lw = 1) => {
    const seg = clipSegNear(Mat4.transformPoint(viewMat, wA), Mat4.transformPoint(viewMat, wB), near);
    if (!seg) return;
    const p0 = proj(seg[0]), p1 = proj(seg[1]);
    ctx.strokeStyle = col;
    ctx.lineWidth = lw;
    ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
  };

  // Subtle Studio Floor Grid
  if (!isPiP) {
    for (let i = -8; i <= 8; i++) {
      const major = i === 0;
      drawLine3D([i, 0, -8], [i, 0, 8], major ? 'rgba(59,130,246,0.34)' : 'rgba(148,163,184,0.11)', major ? 1.2 : 0.8);
      drawLine3D([-8, 0, i], [8, 0, i], major ? 'rgba(244,63,94,0.34)' : 'rgba(148,163,184,0.11)', major ? 1.2 : 0.8);
    }
    World3D.hitFaces = [];
    World3D.hitEdges = [];
    World3D.hitVerts = [];
    World3D.hitCameras = [];
  } else {
    for (let i = -6; i <= 6; i += 2) {
      drawLine3D([i, 0, -6], [i, 0, 6], 'rgba(148,163,184,0.12)', 0.7);
      drawLine3D([-6, 0, i], [6, 0, i], 'rgba(148,163,184,0.12)', 0.7);
    }
  }

  // Build per-3D-edge worst heatmap error map for wireframe mode
  const edgeErrMap = {};
  if (!isPiP && State.showHeatmap) {
    State.cameras.forEach(cam => {
      (cam.features || []).forEach(f => {
        if (!f.corr) return;
        const e = computeEdgeError(cam, f);
        if (!e) return;
        const key = `${f.corr.blockId}#${f.corr.edgeIndex}`;
        if (edgeErrMap[key] === undefined || e.rms > edgeErrMap[key]) edgeErrMap[key] = e.rms;
      });
    });
  }

  // Collect & depth-sort block triangles
  const l1 = Vec3.norm([-0.55, 0.78, 0.48]), l2 = Vec3.norm([0.60, 0.35, -0.65]);
  const drawList = [];
  Object.values(SolvedBlocks).forEach(entry => {
    const { block, localGeom, worldVerts, visible } = entry;
    if (!visible || block.type === 'ground_plane') return;
    const isSel = block.id === State.selectedBlockId;
    const isSymGlow = !isPiP && State.hoveredSymbol && blockUsesSymbol(block.id, State.hoveredSymbol);
    let baseRGB = [108, 126, 152];
    if (block.type === 'wedge') baseRGB = [76, 94, 122];
    if (block.type === 'pyramid') baseRGB = [68, 138, 128];
    if (isSel) baseRGB = [96, 165, 250];
    if (isSymGlow) baseRGB = [34, 211, 238];

    const camVerts = worldVerts.map(v => Mat4.transformPoint(viewMat, v));
    if (!isPiP) {
      camVerts.forEach((cv, vIdx) => {
        if (cv[2] < -near) {
          const sp = proj(cv);
          World3D.hitVerts.push({
            blockId: block.id,
            vertIndex: vIdx,
            x: sp[0],
            y: sp[1],
            depth: sp[2],
            worldPt: worldVerts[vIdx]
          });
        }
      });
    }
    for (const [i0, i1, i2] of localGeom.faces) {
      const c0 = camVerts[i0], c1 = camVerts[i1], c2 = camVerts[i2];
      if (Vec3.dot(Vec3.cross(Vec3.sub(c1, c0), Vec3.sub(c2, c0)), c0) >= 0) continue;
      const cl = clipPolyNear([c0, c1, c2], near);
      if (cl.length < 3) continue;
      const pts = cl.map(proj);
      let d = 0; pts.forEach(p => d += p[2]); d /= pts.length;
      const w0 = worldVerts[i0], w1 = worldVerts[i1], w2 = worldVerts[i2];
      const nW = Vec3.norm(Vec3.cross(Vec3.sub(w1, w0), Vec3.sub(w2, w0)));
      const ctrW = [(w0[0]+w1[0]+w2[0])/3, (w0[1]+w1[1]+w2[1])/3, (w0[2]+w1[2]+w2[2])/3];
      const lum = Math.min(1.25, 0.38 + 0.64 * Math.max(0, Vec3.dot(nW, l1)) + 0.24 * Math.max(0, Vec3.dot(nW, l2)));
      const fill = `rgb(${Math.min(255, Math.round(baseRGB[0] * lum))},${Math.min(255, Math.round(baseRGB[1] * lum))},${Math.min(255, Math.round(baseRGB[2] * lum))})`;
      drawList.push({ blockId: block.id, isSel, isSymGlow, pts, depth: d, fill, normalW: nW, centerW: ctrW, worldTri: [w0, w1, w2] });
    }
  });
  drawList.sort((a, b) => b.depth - a.depth);

  const isWire = !isPiP && State.wireframe;
  for (const item of drawList) {
    ctx.beginPath();
    item.pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
    ctx.closePath();
    if (isWire) {
      ctx.fillStyle = item.isSymGlow ? 'rgba(34,211,238,0.16)' : (item.isSel ? 'rgba(59,130,246,0.14)' : 'rgba(148,163,184,0.05)');
      ctx.fill();
    } else {
      ctx.fillStyle = item.fill; ctx.fill();
      ctx.strokeStyle = item.fill; ctx.lineWidth = 0.5; ctx.stroke();
    }
    if (!isPiP) {
      World3D.hitFaces.push({
        blockId: item.blockId,
        pts: item.pts,
        depth: item.depth,
        normalW: item.normalW,
        centerW: item.centerW,
        worldTri: item.worldTri
      });
    }
  }

  // Edges (Wireframe, Selection Highlight, Symbol Glow, CAD Mate Picking)
  if (!isPiP) {
    Object.values(SolvedBlocks).forEach(entry => {
      const { block, localGeom, worldVerts, visible } = entry;
      if (!visible || block.type === 'ground_plane') return;
      const isSel = block.id === State.selectedBlockId;
      const isSymGlow = State.hoveredSymbol && blockUsesSymbol(block.id, State.hoveredSymbol);
      const camVerts = worldVerts.map(v => Mat4.transformPoint(viewMat, v));
      localGeom.edges.forEach(([i0, i1], eIdx) => {
        const seg = clipSegNear(camVerts[i0], camVerts[i1], near);
        if (!seg) return;
        const p0 = proj(seg[0]), p1 = proj(seg[1]);
        const isESel = State.selectedEdge && State.selectedEdge.blockId === block.id && State.selectedEdge.edgeIndex === eIdx;
        const errKey = `${block.id}#${eIdx}`;
        const w0 = worldVerts[i0], w1 = worldVerts[i1];
        const edgeRec = {
          blockId: block.id, edgeIndex: eIdx, v0: i0, v1: i1,
          x1: p0[0], y1: p0[1], x2: p1[0], y2: p1[1],
          depth: 0.5 * (p0[2] + p1[2]),
          p0W: w0, p1W: w1,
          midW: [0.5*(w0[0]+w1[0]), 0.5*(w0[1]+w1[1]), 0.5*(w0[2]+w1[2])],
          dirW: Vec3.norm(Vec3.sub(w1, w0)),
          lenW: Math.hypot(w1[0]-w0[0], w1[1]-w0[1], w1[2]-w0[2])
        };
        if (isWire || State.cadMateMode) World3D.hitEdges.push(edgeRec);
        if (isWire) {
          let col = isSymGlow ? '#22d3ee' : (isSel ? '#60a5fa' : '#475569');
          if (State.showHeatmap && edgeErrMap[errKey] !== undefined) col = getHeatmapColor(edgeErrMap[errKey]);
          if (isESel) col = '#ffffff';
          ctx.strokeStyle = col;
          ctx.lineWidth = isESel ? 3.0 : (isSel || isSymGlow || edgeErrMap[errKey] !== undefined ? 1.8 : 1.0);
          ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
        } else if (isSel || isSymGlow || State.cadMateMode) {
          ctx.strokeStyle = isSymGlow ? 'rgba(34,211,238,0.85)' : (isSel ? 'rgba(191,219,254,0.65)' : 'rgba(148,163,184,0.28)');
          ctx.lineWidth = isSymGlow ? 1.4 : 0.85;
          ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
        }
      });
    });

    // CAD Mate Mode Overlays (Hover & Selected Vertices / Edges / Faces + Connector)
    if (State.cadMateMode) {
      const drawCADEntity = (ent, col, fillCol, isSelected) => {
        if (!ent) return;
        const sb = SolvedBlocks[ent.blockId];
        if (!sb || !sb.visible) return;
        if (ent.kind === 'vertex') {
          const wPt = sb.worldVerts[ent.vertIndex]; if (!wPt) return;
          const cPt = Mat4.transformPoint(viewMat, wPt); if (cPt[2] >= -near) return;
          const sp = proj(cPt);
          ctx.beginPath(); ctx.arc(sp[0], sp[1], isSelected ? 6.5 : 5.5, 0, Math.PI * 2);
          ctx.fillStyle = fillCol; ctx.fill();
          ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.stroke();
        } else if (ent.kind === 'edge') {
          const ePair = sb.localGeom.edges[ent.edgeIndex]; if (!ePair) return;
          const seg = clipSegNear(Mat4.transformPoint(viewMat, sb.worldVerts[ePair[0]]), Mat4.transformPoint(viewMat, sb.worldVerts[ePair[1]]), near);
          if (!seg) return;
          const p0 = proj(seg[0]), p1 = proj(seg[1]);
          ctx.strokeStyle = 'rgba(0,0,0,0.75)'; ctx.lineWidth = isSelected ? 6 : 5;
          ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
          ctx.strokeStyle = col; ctx.lineWidth = isSelected ? 3.2 : 2.4;
          ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
        } else if (ent.kind === 'face') {
          const cVerts = sb.worldVerts.map(v => Mat4.transformPoint(viewMat, v));
          sb.localGeom.faces.forEach(([i0, i1, i2]) => {
            const w0 = sb.worldVerts[i0], w1 = sb.worldVerts[i1], w2 = sb.worldVerts[i2];
            const nW = Vec3.norm(Vec3.cross(Vec3.sub(w1, w0), Vec3.sub(w2, w0)));
            const ctrW = [(w0[0]+w1[0]+w2[0])/3, (w0[1]+w1[1]+w2[1])/3, (w0[2]+w1[2]+w2[2])/3];
            if (Vec3.dot(nW, ent.normalW) > 0.985 && Math.abs(Vec3.dot(Vec3.sub(ctrW, ent.pointW), ent.normalW)) < 0.03) {
              const cl = clipPolyNear([cVerts[i0], cVerts[i1], cVerts[i2]], near);
              if (cl.length < 3) return;
              const sp = cl.map(proj);
              ctx.beginPath(); sp.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.closePath();
              ctx.fillStyle = fillCol; ctx.fill();
              ctx.strokeStyle = col; ctx.lineWidth = isSelected ? 2.0 : 1.3; ctx.stroke();
            }
          });
        }
      };

      // Draw subtle snap dots on vertices of hovered block
      if (State.cadHover) {
        World3D.hitVerts.forEach(v => {
          if (v.blockId === State.cadHover.blockId) {
            ctx.beginPath(); ctx.arc(v.x, v.y, 2.8, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(226,232,240,0.65)'; ctx.fill();
          }
        });
      }

      drawCADEntity(State.cadHover, 'rgba(226,232,240,0.9)', 'rgba(226,232,240,0.18)', false);
      drawCADEntity(State.cadSelection[0], '#22d3ee', 'rgba(34,211,238,0.28)', true);
      drawCADEntity(State.cadSelection[1], '#f59e0b', 'rgba(245,158,11,0.28)', true);

      // Dashed connector line between Entity A and Entity B
      if (State.cadSelection.length === 2) {
        const pA = getCADEntityAnchorW(State.cadSelection[0]);
        const pB = getCADEntityAnchorW(State.cadSelection[1]);
        if (pA && pB) {
          const seg = clipSegNear(Mat4.transformPoint(viewMat, pA), Mat4.transformPoint(viewMat, pB), near);
          if (seg) {
            const s0 = proj(seg[0]), s1 = proj(seg[1]);
            ctx.save();
            ctx.setLineDash([5, 4]);
            ctx.strokeStyle = '#fbbf24';
            ctx.lineWidth = 1.8;
            ctx.beginPath(); ctx.moveTo(s0[0], s0[1]); ctx.lineTo(s1[0], s1[1]); ctx.stroke();
            ctx.restore();
          }
        }
      }
    }

    // 3D Project Camera Frustum Icons
    State.cameras.forEach(cam => {
      const posW = [cam.ext.X, cam.ext.Y, cam.ext.Z];
      const posC = Mat4.transformPoint(viewMat, posW);
      const isSel = cam.id === State.selectedCameraId;
      const cm = getCameraWorldMatrix(cam);
      const toW = pt => Mat4.transformPoint(cm, pt);

      drawLine3D(posW, [posW[0], 0, posW[2]], isSel ? 'rgba(244,63,94,0.85)' : 'rgba(244,63,94,0.35)', isSel ? 1.5 : 1.0);
      if (isSel) {
        drawLine3D(posW, toW([0, 0, -5.5]), 'rgba(34,211,238,0.65)', 1.2);
        const fr = [toW([-0.32, 0.21, -0.55]), toW([0.32, 0.21, -0.55]), toW([0.32, -0.21, -0.55]), toW([-0.32, -0.21, -0.55])];
        fr.forEach((fp, i) => {
          drawLine3D(posW, fp, '#22d3ee', 1.1);
          drawLine3D(fp, fr[(i + 1) % 4], '#22d3ee', 1.1);
        });
      }
      if (posC[2] < -near) {
        const sp = proj(posC);
        const r = Math.max(5, Math.min(11, (0.16 * focalPx) / sp[2]));
        ctx.beginPath(); ctx.arc(sp[0], sp[1], r, 0, Math.PI * 2);
        ctx.fillStyle = isSel ? '#3b82f6' : '#334155'; ctx.fill();
        ctx.strokeStyle = isSel ? '#22d3ee' : '#94a3b8'; ctx.lineWidth = isSel ? 2 : 1.2; ctx.stroke();
        World3D.hitCameras.push({ cameraId: cam.id, x: sp[0], y: sp[1], r: Math.max(12, r + 4), depth: sp[2] });
      }
    });
  }
}

function renderPiP() {
  const box = document.getElementById('pip-box');
  if (!box) return;
  const cam = State.cameras.find(c => c.id === State.selectedCameraId) || State.cameras[0];
  box.classList.toggle('hidden', !State.showPiP || !cam);
  if (!State.showPiP || !cam) return;
  const canvas = document.getElementById('pip-canvas');
  const dpr = window.devicePixelRatio || 1, W = box.clientWidth || 196, H = box.clientHeight || 132;
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const f = Math.max(120, cam.intr.f || 780);
  const fov = Math.max(14, Math.min(85, 2 * Math.atan(256 / f) * 180 / Math.PI));
  renderSceneToContext(ctx, W, H, getCameraViewMatrix(cam), fov, true);
  document.getElementById('pip-label').textContent = cam.id;
}

function render3DViewport() {
  const canvas = document.getElementById('canvas-3d'), pane = document.getElementById('pane-3d');
  if (!canvas || !pane || pane.clientWidth < 4 || pane.clientHeight < 4) return;
  const dpr = window.devicePixelRatio || 1, W = pane.clientWidth, H = pane.clientHeight;
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  solveModelHierarchy();

  const sp = Math.sin(World3D.phi);
  const eye = [
    World3D.target[0] + World3D.radius * sp * Math.sin(World3D.theta),
    World3D.target[1] + World3D.radius * Math.cos(World3D.phi),
    World3D.target[2] + World3D.radius * sp * Math.cos(World3D.theta)
  ];
  const viewMat = Mat4.lookAt(eye, World3D.target, [0, 1, 0]);
  if (State.renderMode === 'vdtm') {
    const q = State.vdtm.quality;
    const step = q === 'fast' ? 2 : (q === 'full' ? 1 : ((State.isDragging3D || State.orbitTurntable) ? 2 : 1));
    renderVDTMViewport(ctx, W, H, viewMat, eye, World3D.fovDeg, step);
  } else {
    renderSceneToContext(ctx, W, H, viewMat, World3D.fovDeg, false);
  }
  renderPiP();

  const cam = State.cameras.find(c => c.id === State.selectedCameraId);
  if (cam) {
    const e = cam.ext;
    let txt = `${cam.id} · (${e.X.toFixed(2)}, ${e.Y.toFixed(2)}, ${e.Z.toFixed(2)}) · Azim ${e.RY.toFixed(1)}° Inc ${e.RX.toFixed(1)}°`;
    if (State.renderMode === 'wire' && State.selectedEdge) txt += ` · Edge ${State.selectedEdge.blockId}#${State.selectedEdge.edgeIndex}`;
    if (State.renderMode === 'vdtm') txt = `VDTM (${State.vdtm.useMasks ? 'Alpha Masks ON' : 'Raw Photos'} · ${State.vdtm.holeFill ? 'Hole-Fill' : 'Raw Holes'}) · ` + txt;
    document.getElementById('hud-3d-telemetry').textContent = txt;
  } else {
    document.getElementById('hud-3d-telemetry').textContent = 'Blank Project · Click "+ Add" for blocks and "Load / Import" for photos';
  }
}

/* ============================================================================
   5B. REAL-TIME VIEW-DEPENDENT TEXTURE MAPPING (THESIS CHAPTER 6)
   ============================================================================ */
function renderVDTMViewport(ctx, W, H, viewMat, eyeW, fovDeg, pixelStep) {
  const rw = Math.max(8, Math.floor(W / pixelStep));
  const rh = Math.max(8, Math.floor(H / pixelStep));
  const imgData = ctx.createImageData(rw, rh);
  const data = imgData.data;
  const zbuf = new Float32Array(rw * rh).fill(Infinity);
  const filled = new Uint8Array(rw * rh); // 0=bg, 1=unseen(hole), 2=textured

  // Clean studio sky-slate backdrop
  for (let y = 0; y < rh; y++) {
    const t = y / rh;
    const r = Math.round(16 + t * 14), g = Math.round(21 + t * 17), b = Math.round(33 + t * 22);
    for (let x = 0; x < rw; x++) {
      const o = (y * rw + x) * 4;
      data[o] = r; data[o+1] = g; data[o+2] = b; data[o+3] = 255;
    }
  }

  const cams = State.cameras.map(cam => {
    const entry = getPhotoEntry(cam);
    return {
      cam, vm: getCameraViewMatrix(cam),
      pos: [cam.ext.X, cam.ext.Y, cam.ext.Z],
      f: cam.intr.f || 780, a: cam.intr.a || 1.0,
      u0: cam.intr.u0, v0: cam.intr.v0,
      w: entry.width, h: entry.height,
      pd: entry.photoData.data,
      ma: entry.maskAlpha
    };
  });

  const focalPx = (rh * 0.5) / Math.tan((fovDeg * Math.PI / 180) * 0.5);
  const cx = rw * 0.5, cy = rh * 0.5;
  const useMasks = State.vdtm.useMasks;
  const useFeather = State.vdtm.feather;
  const near = 0.2;

  Object.values(SolvedBlocks).forEach(entry => {
    const { block, localGeom, worldVerts, visible } = entry;
    if (!visible || block.type === 'ground_plane') return;
    const camVerts = worldVerts.map(v => Mat4.transformPoint(viewMat, v));

    for (const [i0, i1, i2] of localGeom.faces) {
      const w0 = worldVerts[i0], w1 = worldVerts[i1], w2 = worldVerts[i2];
      const c0 = camVerts[i0], c1 = camVerts[i1], c2 = camVerts[i2];
      if (c0[2] > -near || c1[2] > -near || c2[2] > -near) continue;
      if (Vec3.dot(Vec3.cross(Vec3.sub(c1, c0), Vec3.sub(c2, c0)), c0) >= 0) continue;

      const nW = Vec3.norm(Vec3.cross(Vec3.sub(w1, w0), Vec3.sub(w2, w0)));
      const invZ0 = 1 / (-c0[2]), invZ1 = 1 / (-c1[2]), invZ2 = 1 / (-c2[2]);
      const x0 = cx + c0[0] * focalPx * invZ0, y0 = cy - c0[1] * focalPx * invZ0;
      const x1 = cx + c1[0] * focalPx * invZ1, y1 = cy - c1[1] * focalPx * invZ1;
      const x2 = cx + c2[0] * focalPx * invZ2, y2 = cy - c2[1] * focalPx * invZ2;

      const minX = Math.max(0, Math.floor(Math.min(x0, x1, x2)));
      const maxX = Math.min(rw - 1, Math.ceil(Math.max(x0, x1, x2)));
      const minY = Math.max(0, Math.floor(Math.min(y0, y1, y2)));
      const maxY = Math.min(rh - 1, Math.ceil(Math.max(y0, y1, y2)));
      const area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
      if (Math.abs(area) < 1e-4) continue;
      const invArea = 1 / area;

      // Rank calibrated cameras by view-angle fitness cos^4(theta) for this face
      const fCtr = [(w0[0]+w1[0]+w2[0])/3, (w0[1]+w1[1]+w2[1])/3, (w0[2]+w1[2]+w2[2])/3];
      const vRay = Vec3.norm(Vec3.sub(eyeW, fCtr));
      const ranked = [];
      for (let ci = 0; ci < cams.length; ci++) {
        const cm = cams[ci];
        const cRay = Vec3.norm(Vec3.sub(cm.pos, fCtr));
        if (Vec3.dot(nW, cRay) <= 0.05) continue;
        const cosA = Math.max(0, Vec3.dot(vRay, cRay));
        ranked.push({ cm, angW: Math.pow(cosA, 4) + 0.002 });
      }
      ranked.sort((a, b) => b.angW - a.angW);
      const topCams = ranked.slice(0, 3);

      for (let py = minY; py <= maxY; py++) {
        for (let px = minX; px <= maxX; px++) {
          const sx = px + 0.5, sy = py + 0.5;
          const b0 = ((x1 - sx) * (y2 - sy) - (y1 - sy) * (x2 - sx)) * invArea;
          const b1 = ((x2 - sx) * (y0 - sy) - (y2 - sy) * (x0 - sx)) * invArea;
          const b2 = 1 - b0 - b1;
          if (b0 < -1e-4 || b1 < -1e-4 || b2 < -1e-4) continue;

          const invZ = b0 * invZ0 + b1 * invZ1 + b2 * invZ2;
          const depth = 1 / invZ;
          const pIdx = py * rw + px;
          if (depth >= zbuf[pIdx]) continue;
          zbuf[pIdx] = depth;

          const wx = (b0 * w0[0] * invZ0 + b1 * w1[0] * invZ1 + b2 * w2[0] * invZ2) * depth;
          const wy = (b0 * w0[1] * invZ0 + b1 * w1[1] * invZ1 + b2 * w2[1] * invZ2) * depth;
          const wz = (b0 * w0[2] * invZ0 + b1 * w1[2] * invZ1 + b2 * w2[2] * invZ2) * depth;

          let accR = 0, accG = 0, accB = 0, accW = 0;
          for (let ti = 0; ti < topCams.length; ti++) {
            const { cm, angW } = topCams[ti];
            const vm = cm.vm;
            const cz = vm[2] * wx + vm[6] * wy + vm[10] * wz + vm[14];
            if (cz >= -0.2) continue;
            const cxp = vm[0] * wx + vm[4] * wy + vm[8] * wz + vm[12];
            const cyp = vm[1] * wx + vm[5] * wy + vm[9] * wz + vm[13];
            const u = Math.round(cm.u0 + (cxp / (-cz)) * cm.f);
            const v = Math.round(cm.v0 - (cyp / (-cz)) * (cm.f * cm.a));
            if (u < 0 || u >= cm.w || v < 0 || v >= cm.h) continue;

            const idxImg = v * cm.w + u;
            let w = angW;
            // Soft feathered alpha-mask exclusion (Stage 3 -> Stage 4 integration)
            if (useMasks) {
              const maskW = 1 - (cm.ma[idxImg] / 255);
              if (maskW <= 0.04) continue;
              w *= maskW;
            }
            if (useFeather) {
              const bd = Math.min(u, v, cm.w - 1 - u, cm.h - 1 - v);
              if (bd < 24) w *= (bd + 1) / 25;
            }
            const off = idxImg * 4;
            accR += cm.pd[off] * w;
            accG += cm.pd[off + 1] * w;
            accB += cm.pd[off + 2] * w;
            accW += w;
          }

          const dIdx = pIdx * 4;
          if (accW > 0) {
            data[dIdx]     = Math.round(accR / accW);
            data[dIdx + 1] = Math.round(accG / accW);
            data[dIdx + 2] = Math.round(accB / accW);
            filled[pIdx] = 2;
          } else {
            data[dIdx] = 34; data[dIdx + 1] = 51; data[dIdx + 2] = 170; // Unseen hole
            filled[pIdx] = 1;
          }
        }
      }
    }
  });

  // Iterative Neighbor-Average Hole Filling (Sec. 6.5.3)
  if (State.vdtm.holeFill) {
    for (let iter = 0; iter < 8; iter++) {
      let changed = false;
      const nextFilled = new Uint8Array(filled);
      for (let y = 1; y < rh - 1; y++) {
        for (let x = 1; x < rw - 1; x++) {
          const i = y * rw + x;
          if (filled[i] !== 1) continue;
          let sr = 0, sg = 0, sb = 0, cnt = 0;
          for (const ni of [i - 1, i + 1, i - rw, i + rw]) {
            if (filled[ni] === 2) {
              const o = ni * 4; sr += data[o]; sg += data[o + 1]; sb += data[o + 2]; cnt++;
            }
          }
          if (cnt > 0) {
            const o = i * 4;
            data[o] = Math.round(sr / cnt); data[o + 1] = Math.round(sg / cnt); data[o + 2] = Math.round(sb / cnt);
            nextFilled[i] = 2; changed = true;
          }
        }
      }
      filled.set(nextFilled);
      if (!changed) break;
    }
  }

  const tmp = document.createElement('canvas');
  tmp.width = rw; tmp.height = rh;
  tmp.getContext('2d').putImageData(imgData, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(tmp, 0, 0, W, H);
}

/* ============================================================================
   5C. MODEL-BASED STEREO LAB (THESIS CHAPTER 7 — FIG. 7.2)
   ============================================================================ */
function populateStereoSelects() {
  const kSel = document.getElementById('stereo-key');
  const oSel = document.getElementById('stereo-offset');
  if (!kSel || !oSel) return;
  const prevK = kSel.value, prevO = oSel.value;
  kSel.innerHTML = ''; oSel.innerHTML = '';
  State.cameras.forEach((cam, idx) => {
    kSel.add(new Option(cam.id, cam.id, false, prevK ? cam.id === prevK : idx === 0));
    oSel.add(new Option(cam.id, cam.id, false, prevO ? cam.id === prevO : idx === 1));
  });
}

function runModelBasedStereo() {
  const keyId = document.getElementById('stereo-key').value;
  const offId = document.getElementById('stereo-offset').value;
  const winSz = parseInt(document.getElementById('stereo-win').value, 10) || 7;
  const doSmooth = document.getElementById('stereo-smooth').checked;
  const keyCam = State.cameras.find(c => c.id === keyId);
  const offCam = State.cameras.find(c => c.id === offId);
  if (!keyCam || !offCam || keyId === offId) { showToast('Choose two different cameras for Model-Based Stereo'); return; }

  const t0 = performance.now();
  const keyEntry = getPhotoEntry(keyCam), offEntry = getPhotoEntry(offCam);
  const SW = 280, SH = 186;

  // (a) Key Image & (c) Offset Image
  const kCtx = document.getElementById('stereo-c-key').getContext('2d', { willReadFrequently: true });
  kCtx.drawImage(keyEntry.photoCanvas, 0, 0, SW, SH);
  const oCtx = document.getElementById('stereo-c-off').getContext('2d', { willReadFrequently: true });
  oCtx.drawImage(offEntry.photoCanvas, 0, 0, SW, SH);

  document.getElementById('stereo-lbl-key').textContent = keyId;
  document.getElementById('stereo-lbl-off').textContent = offId;

  // (b) Warped Offset Image: project Offset onto 3D model, view from Key camera
  const wCtx = document.getElementById('stereo-c-warp').getContext('2d', { willReadFrequently: true });
  const wImg = wCtx.createImageData(SW, SH);
  const wData = wImg.data;
  const zbuf = new Float32Array(SW * SH).fill(Infinity);
  const onModel = new Uint8Array(SW * SH);
  for (let i = 0; i < SW * SH * 4; i += 4) { wData[i] = 18; wData[i+1] = 22; wData[i+2] = 32; wData[i+3] = 255; }

  const keyVM = getCameraViewMatrix(keyCam);
  const offVM = getCameraViewMatrix(offCam);
  const kf = (keyCam.intr.f || 780) * (SW / keyEntry.width);
  const ka = keyCam.intr.a || 1.0;
  const ku0 = keyCam.intr.u0 * (SW / keyEntry.width);
  const kv0 = keyCam.intr.v0 * (SH / keyEntry.height);
  const of = offCam.intr.f || 780, oa = offCam.intr.a || 1.0, ou0 = offCam.intr.u0, ov0 = offCam.intr.v0;
  const ow = offEntry.width, oh = offEntry.height, opd = offEntry.photoData.data;

  solveModelHierarchy();
  Object.values(SolvedBlocks).forEach(entry => {
    const { block, localGeom, worldVerts, visible } = entry;
    if (!visible || block.type === 'ground_plane') return;
    const cVerts = worldVerts.map(v => Mat4.transformPoint(keyVM, v));
    for (const [i0, i1, i2] of localGeom.faces) {
      const w0 = worldVerts[i0], w1 = worldVerts[i1], w2 = worldVerts[i2];
      const c0 = cVerts[i0], c1 = cVerts[i1], c2 = cVerts[i2];
      if (c0[2] > -0.2 || c1[2] > -0.2 || c2[2] > -0.2) continue;
      if (Vec3.dot(Vec3.cross(Vec3.sub(c1, c0), Vec3.sub(c2, c0)), c0) >= 0) continue;
      const iz0 = 1/(-c0[2]), iz1 = 1/(-c1[2]), iz2 = 1/(-c2[2]);
      const x0 = ku0 + c0[0]*kf*iz0, y0 = kv0 - c0[1]*(kf*ka)*iz0;
      const x1 = ku0 + c1[0]*kf*iz1, y1 = kv0 - c1[1]*(kf*ka)*iz1;
      const x2 = ku0 + c2[0]*kf*iz2, y2 = kv0 - c2[1]*(kf*ka)*iz2;
      const minX = Math.max(0, Math.floor(Math.min(x0,x1,x2))), maxX = Math.min(SW-1, Math.ceil(Math.max(x0,x1,x2)));
      const minY = Math.max(0, Math.floor(Math.min(y0,y1,y2))), maxY = Math.min(SH-1, Math.ceil(Math.max(y0,y1,y2)));
      const area = (x1-x0)*(y2-y0) - (y1-y0)*(x2-x0); if (Math.abs(area) < 1e-4) continue;
      const invA = 1 / area;
      for (let py = minY; py <= maxY; py++) {
        for (let px = minX; px <= maxX; px++) {
          const sx = px + 0.5, sy = py + 0.5;
          const b0 = ((x1-sx)*(y2-sy) - (y1-sy)*(x2-sx)) * invA;
          const b1 = ((x2-sx)*(y0-sy) - (y2-sy)*(x0-sx)) * invA;
          const b2 = 1 - b0 - b1;
          if (b0 < -1e-4 || b1 < -1e-4 || b2 < -1e-4) continue;
          const depth = 1 / (b0*iz0 + b1*iz1 + b2*iz2);
          const idx = py * SW + px;
          if (depth >= zbuf[idx]) continue;
          zbuf[idx] = depth; onModel[idx] = 1;
          const wx = (b0*w0[0]*iz0 + b1*w1[0]*iz1 + b2*w2[0]*iz2) * depth;
          const wy = (b0*w0[1]*iz0 + b1*w1[1]*iz1 + b2*w2[1]*iz2) * depth;
          const wz = (b0*w0[2]*iz0 + b1*w1[2]*iz1 + b2*w2[2]*iz2) * depth;
          const oz = offVM[2]*wx + offVM[6]*wy + offVM[10]*wz + offVM[14];
          if (oz >= -0.2) continue;
          const oxp = offVM[0]*wx + offVM[4]*wy + offVM[8]*wz + offVM[12];
          const oyp = offVM[1]*wx + offVM[5]*wy + offVM[9]*wz + offVM[13];
          const u = Math.round(ou0 + (oxp/(-oz))*of), v = Math.round(ov0 - (oyp/(-oz))*(of*oa));
          if (u >= 0 && u < ow && v >= 0 && v < oh) {
            const so = (v * ow + u) * 4, di = idx * 4;
            wData[di] = opd[so]; wData[di+1] = opd[so+1]; wData[di+2] = opd[so+2];
          }
        }
      }
    }
  });
  wCtx.putImageData(wImg, 0, 0);

  // (d) Computed Disparity Map via Normalized Cross-Correlation (NCC)
  const kGray = new Float32Array(SW * SH), wGray = new Float32Array(SW * SH);
  const kd = kCtx.getImageData(0, 0, SW, SH).data;
  for (let i = 0; i < SW * SH; i++) {
    const o = i * 4;
    kGray[i] = 0.299*kd[o] + 0.587*kd[o+1] + 0.114*kd[o+2];
    wGray[i] = 0.299*wData[o] + 0.587*wData[o+1] + 0.114*wData[o+2];
  }

  const disp = new Float32Array(SW * SH);
  const rad = Math.floor(winSz / 2), maxD = 5;
  for (let y = rad; y < SH - rad; y++) {
    for (let x = rad + maxD; x < SW - rad - maxD; x++) {
      const idx = y * SW + x;
      if (!onModel[idx]) continue;
      let bestD = 0, bestNCC = -2;
      for (let d = -maxD; d <= maxD; d++) {
        let sumK = 0, sumW = 0, cnt = 0;
        for (let dy = -rad; dy <= rad; dy += 2) {
          for (let dx = -rad; dx <= rad; dx += 2) {
            sumK += kGray[(y+dy)*SW + (x+dx)];
            sumW += wGray[(y+dy)*SW + (x+dx+d)];
            cnt++;
          }
        }
        const mK = sumK / cnt, mW = sumW / cnt;
        let num = 0, dK = 0, dW = 0;
        for (let dy = -rad; dy <= rad; dy += 2) {
          for (let dx = -rad; dx <= rad; dx += 2) {
            const a = kGray[(y+dy)*SW + (x+dx)] - mK;
            const b = wGray[(y+dy)*SW + (x+dx+d)] - mW;
            num += a*b; dK += a*a; dW += b*b;
          }
        }
        const ncc = (dK > 1 && dW > 1) ? num / Math.sqrt(dK * dW) : 0;
        if (ncc > bestNCC) { bestNCC = ncc; bestD = d; }
      }
      disp[idx] = 128 + bestD * 14 + (kGray[idx] - 140) * 0.22;
    }
  }

  if (doSmooth) {
    const tmp = new Float32Array(disp);
    for (let y = 1; y < SH - 1; y++) {
      for (let x = 1; x < SW - 1; x++) {
        const i = y * SW + x; if (!onModel[i]) continue;
        let s = 0, c = 0;
        for (const ni of [i, i-1, i+1, i-SW, i+SW]) { if (onModel[ni]) { s += tmp[ni]; c++; } }
        disp[i] = s / (c || 1);
      }
    }
  }

  const dCtx = document.getElementById('stereo-c-disp').getContext('2d');
  const dImg = dCtx.createImageData(SW, SH);
  for (let i = 0; i < SW * SH; i++) {
    const o = i * 4;
    if (!onModel[i]) { dImg.data[o] = 8; dImg.data[o+1] = 10; dImg.data[o+2] = 16; dImg.data[o+3] = 255; }
    else {
      const v = Math.max(20, Math.min(245, Math.round(disp[i])));
      dImg.data[o] = v; dImg.data[o+1] = v; dImg.data[o+2] = v; dImg.data[o+3] = 255;
    }
  }
  dCtx.putImageData(dImg, 0, 0);
  const dt = Math.round(performance.now() - t0);
  document.getElementById('stereo-lbl-ms').textContent = `${winSz}×${winSz} NCC · ${dt}ms`;
  showToast(`Model-Based Stereo complete (${dt} ms)`);
}

function openStereoModal() {
  populateStereoSelects();
  document.getElementById('stereo-modal-backdrop').classList.add('open');
  runModelBasedStereo();
}
function closeStereoModal() {
  document.getElementById('stereo-modal-backdrop').classList.remove('open');
}

