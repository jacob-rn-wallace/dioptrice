/* ============================================================================
   6. PROCEDURAL ARCHITECTURAL PHOTOGRAPHS, FEATHERED MASKS & CORRESPONDENCES
   ============================================================================ */
const DEMO_PALETTE = {
  main: [212, 198, 174], roof: [92, 104, 116], bay_front: [204, 188, 160], tower: [188, 172, 148],
  spire: [68, 138, 114], west_wing: [198, 184, 158], dome: [172, 92, 72]
};

function generateProceduralPhoto(cam) {
  const W = 768, H = 512;
  const photoCanvas = document.createElement('canvas');
  photoCanvas.width = W; photoCanvas.height = H;
  const ctx = photoCanvas.getContext('2d', { willReadFrequently: true });

  // Daylight sky
  const sky = ctx.createLinearGradient(0, 0, 0, H * 0.72);
  sky.addColorStop(0, '#bfd0e2');
  sky.addColorStop(1, '#e2e8f0');
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, W, H);

  const vm = getCameraViewMatrix(cam);
  const f = cam.intr.f || 780, a = cam.intr.a || 1.0, u0 = cam.intr.u0, v0 = cam.intr.v0;
  const proj = p => [u0 + (p[0] / (-p[2])) * f, v0 - (p[1] / (-p[2])) * (f * a), -p[2]];

  // Ground lawn plane
  const gPts = [[-14, -0.01, -14], [14, -0.01, -14], [14, -0.01, 14], [-14, -0.01, 14]].map(p => Mat4.transformPoint(vm, p));
  const gCl = clipPolyNear(gPts, 0.2);
  if (gCl.length >= 3) {
    const sp = gCl.map(proj);
    ctx.beginPath(); sp.forEach((pt, i) => i ? ctx.lineTo(pt[0], pt[1]) : ctx.moveTo(pt[0], pt[1])); ctx.closePath();
    ctx.fillStyle = '#586647'; ctx.fill();
  }

  // Depth-sorted building faces
  const tris = [];
  Object.values(SolvedBlocks).forEach(entry => {
    const { block, localGeom, worldVerts } = entry;
    if (block.type === 'ground_plane') return;
    const cVerts = worldVerts.map(v => Mat4.transformPoint(vm, v));
    localGeom.faces.forEach(([i0, i1, i2]) => {
      const c0 = cVerts[i0], c1 = cVerts[i1], c2 = cVerts[i2];
      if (Vec3.dot(Vec3.cross(Vec3.sub(c1, c0), Vec3.sub(c2, c0)), c0) >= 0) return;
      const cl = clipPolyNear([c0, c1, c2], 0.2);
      if (cl.length < 3) return;
      const pts = cl.map(proj);
      let d = 0; pts.forEach(p => d += p[2]); d /= pts.length;
      const nW = Vec3.norm(Vec3.cross(Vec3.sub(worldVerts[i1], worldVerts[i0]), Vec3.sub(worldVerts[i2], worldVerts[i0])));
      const baseRGB = DEMO_PALETTE[block.id] || [196, 186, 168];
      tris.push({ pts, d, nW, baseRGB });
    });
  });
  tris.sort((a, b) => b.d - a.d);

  const lDir = Vec3.norm([-0.45, 0.78, 0.52]);
  tris.forEach(t => {
    const lum = 0.52 + 0.50 * Math.max(0, Vec3.dot(t.nW, lDir));
    const r = Math.min(255, Math.round(t.baseRGB[0] * lum));
    const g = Math.min(255, Math.round(t.baseRGB[1] * lum));
    const b = Math.min(255, Math.round(t.baseRGB[2] * lum));
    ctx.beginPath(); t.pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.closePath();
    ctx.fillStyle = `rgb(${r},${g},${b})`; ctx.fill();
    ctx.strokeStyle = `rgba(${Math.max(0, r - 24)},${Math.max(0, g - 24)},${Math.max(0, b - 24)},0.32)`;
    ctx.lineWidth = 0.8; ctx.stroke();
  });

  // Windows, door and louvers of the demo pavilion (drawn in 3D so they obey the camera exactly)
  const drawQuad3D = (wPts, fill, stroke) => {
    const cPts = wPts.map(p => Mat4.transformPoint(vm, p));
    if (cPts.some(p => p[2] > -0.25)) return;
    if (Vec3.dot(Vec3.cross(Vec3.sub(cPts[1], cPts[0]), Vec3.sub(cPts[2], cPts[0])), cPts[0]) >= 0) return;
    const sp = cPts.map(proj);
    ctx.beginPath(); sp.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.closePath();
    ctx.fillStyle = fill; ctx.fill();
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.stroke(); }
  };
  if (State.blocks.main && State.symbols.main_z && State.symbols.main_x) {
    const mx = getSymbolValue('main_x'), mz = getSymbolValue('main_z');
    for (const side of [1, -1]) {
      const zPos = side * (mz + 0.008);
      const xs = side > 0 ? [-0.7 * mx, 0.7 * mx] : [-0.7 * mx, -0.23 * mx, 0.23 * mx, 0.7 * mx];
      for (const xc of xs) {
        for (const y0 of [0.22, 0.72]) {
          const y1 = y0 + 0.34, w = 0.18;
          const q = side > 0
            ? [[xc - w, y0, zPos], [xc + w, y0, zPos], [xc + w, y1, zPos], [xc - w, y1, zPos]]
            : [[xc + w, y0, zPos], [xc - w, y0, zPos], [xc - w, y1, zPos], [xc + w, y1, zPos]];
          drawQuad3D(q, '#465056', '#7b7264');
          const qi = side > 0
            ? [[xc - w + 0.03, y0 + 0.03, zPos], [xc + w - 0.03, y0 + 0.03, zPos], [xc + w - 0.03, y1 - 0.03, zPos], [xc - w + 0.03, y1 - 0.03, zPos]]
            : [[xc + w - 0.03, y0 + 0.03, zPos], [xc - w + 0.03, y0 + 0.03, zPos], [xc - w + 0.03, y1 - 0.03, zPos], [xc + w - 0.03, y1 - 0.03, zPos]];
          drawQuad3D(qi, '#9cb5c4', '#4d565e');
        }
      }
    }
    if (State.blocks.bay_front) {
      const ez = mz + getSymbolValue('bay_z0') + getSymbolValue('bay_z1') + 0.008;
      drawQuad3D([[-0.19, 0.02, ez], [0.19, 0.02, ez], [0.19, 0.72, ez], [-0.19, 0.72, ez]], '#4a3425', '#7e715e');
      drawQuad3D([[-0.16, 0.82, ez], [0.16, 0.82, ez], [0.16, 1.08, ez], [-0.16, 1.08, ez]], '#9cb5c4', '#5c5244');
    }
    if (State.blocks.tower) {
      const tw = getSymbolValue('tower_w'), tc = mx + tw;
      drawQuad3D([[tc - 0.16, 1.35, tw + 0.008], [tc + 0.16, 1.35, tw + 0.008], [tc + 0.16, 1.76, tw + 0.008], [tc - 0.16, 1.76, tw + 0.008]], '#3b4248', '#786d5c');
      drawQuad3D([[tc + 0.16, 1.35, -tw - 0.008], [tc - 0.16, 1.35, -tw - 0.008], [tc - 0.16, 1.76, -tw - 0.008], [tc + 0.16, 1.76, -tw - 0.008]], '#3b4248', '#786d5c');
    }
  }

  // Foreground winter tree obstructions on select views
  const drawTree = (tx, ty, sc) => {
    ctx.save();
    ctx.strokeStyle = '#3b2d22';
    ctx.fillStyle = 'rgba(58, 44, 32, 0.90)';
    ctx.lineCap = 'round';
    ctx.lineWidth = 11 * sc;
    ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(tx - 6 * sc, ty - 145 * sc); ctx.stroke();
    ctx.lineWidth = 5.5 * sc;
    [[-58, -175], [52, -168], [-78, -120], [72, -130], [-42, -218], [38, -210]].forEach(([bx, by]) => {
      ctx.beginPath(); ctx.moveTo(tx - 4 * sc, ty - 95 * sc); ctx.lineTo(tx + bx * sc, ty + by * sc); ctx.stroke();
      ctx.beginPath(); ctx.arc(tx + bx * sc, ty + by * sc, 26 * sc, 0, Math.PI * 2); ctx.fill();
    });
    ctx.restore();
  };
  if (cam.id === 'Demo-01_SW.png') drawTree(635, 475, 1.05);
  else if (cam.id === 'Demo-03_SE.png') drawTree(128, 485, 0.95);

  const maskCanvas = document.createElement('canvas');
  maskCanvas.width = W; maskCanvas.height = H;
  const maskAlpha = new Uint8Array(W * H);

  return {
    photoCanvas,
    maskCanvas,
    maskAlpha,
    photoData: ctx.getImageData(0, 0, W, H),
    width: W,
    height: H,
    thumbUrl: photoCanvas.toDataURL('image/jpeg', 0.72),
    maskPct: 0
  };
}

function getPhotoEntry(cam) {
  if (!cam) return null;
  if (!State.photoCache[cam.id]) {
    if (cam.customImage) {
      const W = cam.customImage.naturalWidth || 768, H = cam.customImage.naturalHeight || 512;
      const pC = document.createElement('canvas'); pC.width = W; pC.height = H;
      const pCtx = pC.getContext('2d', { willReadFrequently: true });
      pCtx.drawImage(cam.customImage, 0, 0);
      const mC = document.createElement('canvas'); mC.width = W; mC.height = H;
      State.photoCache[cam.id] = {
        photoCanvas: pC, maskCanvas: mC, maskAlpha: new Uint8Array(W * H),
        photoData: pCtx.getImageData(0, 0, W, H), width: W, height: H,
        thumbUrl: pC.toDataURL('image/jpeg', 0.72), maskPct: 0
      };
    } else {
      State.photoCache[cam.id] = generateProceduralPhoto(cam);
    }
  }
  return State.photoCache[cam.id];
}

function rebuildMaskCanvas(entry) {
  const W = entry.width, H = entry.height, ma = entry.maskAlpha;
  const ctx = entry.maskCanvas.getContext('2d');
  const img = ctx.createImageData(W, H);
  const d = img.data;
  const legacy = State.maskLegacyBlue;
  let maskedCnt = 0;
  for (let i = 0; i < W * H; i++) {
    const a = ma[i];
    if (a > 0) {
      maskedCnt++;
      const o = i * 4;
      if (legacy) {
        d[o] = 0; d[o + 1] = 0; d[o + 2] = 255; d[o + 3] = a > 90 ? 255 : 0;
      } else {
        d[o] = 217; d[o + 1] = 70; d[o + 2] = 239; d[o + 3] = a;
      }
    }
  }
  ctx.putImageData(img, 0, 0);
  entry.maskPct = (maskedCnt / (W * H)) * 100;
}

function paintFeatheredMask(entry, ix, iy, erase) {
  const W = entry.width, H = entry.height, ma = entry.maskAlpha;
  const r = State.brushSize;
  const fth = Math.max(0.05, State.brushFeather / 100);
  const x0 = Math.max(0, Math.floor(ix - r)), x1 = Math.min(W - 1, Math.ceil(ix + r));
  const y0 = Math.max(0, Math.floor(iy - r)), y1 = Math.min(H - 1, Math.ceil(iy + r));
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const dist = Math.hypot(x - ix, y - iy);
      if (dist > r) continue;
      const normD = dist / r;
      const inner = 1 - fth;
      const falloff = normD <= inner ? 1 : Math.max(0, 1 - (normD - inner) / fth);
      const smooth = falloff * falloff * (3 - 2 * falloff);
      const idx = y * W + x;
      if (erase) {
        ma[idx] = Math.max(0, Math.round(ma[idx] * (1 - smooth)));
      } else {
        ma[idx] = Math.max(ma[idx], Math.round(smooth * 255));
      }
    }
  }
  rebuildMaskCanvas(entry);
}

function autoMaskTrees(cam, silent = false) {
  const entry = getPhotoEntry(cam);
  if (!entry) return;
  const W = entry.width, H = entry.height, pd = entry.photoData.data;
  const bin = new Uint8Array(W * H);

  // Detect dark warm-brown tree pixels (low luminance, R >= G >= B)
  for (let i = 0; i < W * H; i++) {
    const o = i * 4, r = pd[o], g = pd[o + 1], b = pd[o + 2];
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    if (lum < 78 && r > b + 6 && r < 110 && g < 92) bin[i] = 1;
  }

  // Morphological dilation (radius 5) to cover fine twigs cleanly
  const dil = new Uint8Array(W * H);
  const rad = 5;
  for (let y = rad; y < H - rad; y++) {
    for (let x = rad; x < W - rad; x++) {
      if (!bin[y * W + x]) continue;
      for (let dy = -rad; dy <= rad; dy += 2) {
        for (let dx = -rad; dx <= rad; dx += 2) dil[(y + dy) * W + (x + dx)] = 255;
      }
    }
  }

  // Separable 5-tap box blur for smooth feathered alpha boundary
  const tmp = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 2; x < W - 2; x++) {
      const i = y * W + x;
      tmp[i] = (dil[i - 2] + dil[i - 1] + dil[i] + dil[i + 1] + dil[i + 2]) / 5;
    }
  }
  for (let y = 2; y < H - 2; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      const v = (tmp[i - 2 * W] + tmp[i - W] + tmp[i] + tmp[i + W] + tmp[i + 2 * W]) / 5;
      entry.maskAlpha[i] = Math.max(entry.maskAlpha[i], Math.round(v));
    }
  }

  rebuildMaskCanvas(entry);
  if (!silent) {
    render2DViewport();
    if (State.renderMode === 'vdtm') render3DViewport();
    renderCameraInspector();
    renderFilmstrip();
    renderVDTMMaskSummary();
    showToast(`Auto-masked trees on ${cam.id} (${entry.maskPct.toFixed(1)}% coverage)`);
  }
}

// ---- Occlusion: a real photograph shows only the visible part of an edge ----------------
function sceneTriangles(excludeBlockId) {
  const tris = [];
  Object.values(SolvedBlocks).forEach(sb => {
    if (!sb.visible || sb.block.type === 'ground_plane' || sb.block.id === excludeBlockId) return;
    sb.localGeom.faces.forEach(([i, j, k]) => tris.push([sb.worldVerts[i], sb.worldVerts[j], sb.worldVerts[k]]));
  });
  return tris;
}

// True when a triangle crosses the segment origin -> target clearly before the target (Moller-Trumbore).
function segBlocked(o, tg, tris, tol = 1e-3) {
  const dx = tg[0] - o[0], dy = tg[1] - o[1], dz = tg[2] - o[2];
  for (let n = 0; n < tris.length; n++) {
    const a = tris[n][0], b = tris[n][1], c = tris[n][2];
    const e1x = b[0] - a[0], e1y = b[1] - a[1], e1z = b[2] - a[2], e2x = c[0] - a[0], e2y = c[1] - a[1], e2z = c[2] - a[2];
    const px = dy * e2z - dz * e2y, py = dz * e2x - dx * e2z, pz = dx * e2y - dy * e2x;
    const det = e1x * px + e1y * py + e1z * pz;
    if (Math.abs(det) < 1e-12) continue;
    const inv = 1 / det, tx = o[0] - a[0], ty = o[1] - a[1], tz = o[2] - a[2];
    const u = (tx * px + ty * py + tz * pz) * inv;
    if (u < 0 || u > 1) continue;
    const qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x;
    const v = (dx * qx + dy * qy + dz * qz) * inv;
    if (v < 0 || u + v > 1) continue;
    const t = (e2x * qx + e2y * qy + e2z * qz) * inv;
    if (t > 1e-6 && t < 1 - tol) return true;
  }
  return false;
}

// World direction (z-depth normalised to 1) of the viewing ray through image pixel (x, y).
function pixelRayWorld(cam, x, y) {
  const i = cam.intr, dc = [(x - i.u0) / i.f, -(y - i.v0) / (i.f * (i.a || 1)), -1];
  const M = getCameraWorldMatrix(cam), o = Mat4.transformPoint(M, [0, 0, 0]);
  return Vec3.sub(Mat4.transformPoint(M, dc), o);
}

// Longest part of the 3D segment that is in front of the camera, in frame and not hidden. Pixel endpoints or null.
function visibleEdgeRun(cam, P0, P1, tris, n = 40, margin = 6) {
  const o = [cam.ext.X, cam.ext.Y, cam.ext.Z], W = 768, H = 512;
  const ok = [], uv = [];
  for (let i = 0; i < n; i++) {
    const s = i / (n - 1), P = [P0[0] + s * (P1[0] - P0[0]), P0[1] + s * (P1[1] - P0[1]), P0[2] + s * (P1[2] - P0[2])];
    const q = projectPointToCamera(cam, P, false);
    uv.push(q);
    ok.push(!!q && q[0] > margin && q[0] < W - margin && q[1] > margin && q[1] < H - margin && !segBlocked(o, P, tris));
  }
  let best = 0, bestStart = -1, start = -1;
  for (let i = 0; i <= n; i++) {
    if (i < n && ok[i]) { if (start < 0) start = i; }
    else if (start >= 0) { if (i - start > best) { best = i - start; bestStart = start; } start = -1; }
  }
  if (best < 3) return null;
  return [uv[bestStart], uv[bestStart + best - 1]];
}

function populateDefaultCorrespondences() {
  solveModelHierarchy();
  const tris = sceneTriangles(null);
  const keyBlocks = ['main', 'roof', 'bay_front', 'tower', 'west_wing', 'spire'];
  State.cameras.forEach(cam => {
    cam.features = [];
    keyBlocks.forEach(bid => {
      const sb = SolvedBlocks[bid];
      if (!sb) return;
      sb.localGeom.edges.forEach(([i0, i1], eIdx) => {
        if (eIdx % 2 !== 0 && bid !== 'main') return;
        const run = visibleEdgeRun(cam, sb.worldVerts[i0], sb.worldVerts[i1], tris);
        if (!run || Math.hypot(run[1][0] - run[0][0], run[1][1] - run[0][1]) < 30) return;
        cam.features.push({
          id: State.nextFeatureId++,
          x1: run[0][0], y1: run[0][1], x2: run[1][0], y2: run[1][1],
          corr: { blockId: bid, edgeIndex: eIdx }
        });
      });
    });
  });
}

function populateDefaultHorizons() {
  solveModelHierarchy();
  State.cameras.forEach(cam => {
    cam.limbs = [];
    curvedBlocks().forEach(b => {
      const pts = syntheticHorizon(cam, b.id, 8);
      if (pts) cam.limbs.push({ id: State.nextFeatureId++, blockId: b.id, points: pts });
    });
  });
}

function sobelSnapPoint(cam, ix, iy) {
  if (!State.sobelSnap) return [ix, iy];
  const entry = getPhotoEntry(cam);
  if (!entry) return [ix, iy];
  const W = entry.width, H = entry.height, d = entry.photoData.data;
  const cx = Math.round(ix), cy = Math.round(iy), r = 4;
  let bestX = ix, bestY = iy, bestG = 24;
  const lum = (x, y) => {
    const o = (Math.max(0, Math.min(H - 1, y)) * W + Math.max(0, Math.min(W - 1, x))) * 4;
    return 0.299 * d[o] + 0.587 * d[o + 1] + 0.114 * d[o + 2];
  };
  for (let y = cy - r; y <= cy + r; y++) {
    for (let x = cx - r; x <= cx + r; x++) {
      const g = Math.hypot(lum(x + 1, y) - lum(x - 1, y), lum(x, y + 1) - lum(x, y - 1));
      if (g > bestG) { bestG = g; bestX = x; bestY = y; }
    }
  }
  return [bestX, bestY];
}

