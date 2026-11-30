/* ============================================================================
   7. 2D PHOTO VIEWER, ERROR HEATMAP & CONTEXT ACTION BAR
   ============================================================================ */
function sync2DContextBar() {
  const bar = document.getElementById('hud-2d-context');
  const cam = State.cameras.find(c => c.id === State.selectedCameraId);
  const feat = cam && (cam.features || []).find(f => f.id === State.selectedFeatureId);
  if (!bar) return;
  if (!feat) { bar.classList.remove('show'); return; }
  bar.classList.add('show');
  const err = computeEdgeError(cam, feat);
  document.getElementById('ctx-edge-label').textContent = feat.corr
    ? `Edge #${feat.id} ↔ ${feat.corr.blockId}#${feat.corr.edgeIndex} (${err ? err.rms.toFixed(2) : '0.00'} px)`
    : `Edge #${feat.id} (Unlinked)`;
  document.getElementById('ctx-btn-link').style.display = State.selectedEdge ? 'inline-flex' : 'none';
  document.getElementById('ctx-btn-locate').style.display = feat.corr ? 'inline-flex' : 'none';
  document.getElementById('ctx-btn-unlink').style.display = feat.corr ? 'inline-flex' : 'none';
}

function setActiveTool(tool) {
  if (tool !== 'horizon') State.pendingHorizon = null;
  State.activeTool = tool;
  document.querySelectorAll('#hud-2d-tools [data-tool]').forEach(b => b.classList.toggle('active', b.dataset.tool === tool));
  document.getElementById('hud-2d-brush').classList.toggle('show', tool === 'mask' || tool === 'eraser');
  const c2 = document.getElementById('canvas-2d');
  if (c2) c2.style.cursor = tool === 'pan' ? 'grab' : (tool === 'select' ? 'default' : 'crosshair');
}

function render2DViewport() {
  const canvas = document.getElementById('canvas-2d'), pane = document.getElementById('pane-2d');
  if (!canvas || !pane || pane.clientWidth < 4 || pane.clientHeight < 4) return;
  const dpr = window.devicePixelRatio || 1, W = pane.clientWidth, H = pane.clientHeight;
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#0b0e17';
  ctx.fillRect(0, 0, W, H);

  const cam = State.cameras.find(c => c.id === State.selectedCameraId) || State.cameras[0];
  if (!cam) {
    ctx.fillStyle = '#94a3b8';
    ctx.font = '600 13px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('No photographs in project yet', W * 0.5, H * 0.5 - 8);
    ctx.fillStyle = '#64748b';
    ctx.font = '11px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
    ctx.fillText('Click "Load / Import" in the top bar or "+ Import Photos" below to begin', W * 0.5, H * 0.5 + 14);
    ctx.textAlign = 'start';
    document.getElementById('px-xy').textContent = 'X — Y —';
    document.getElementById('px-rgb').textContent = 'RGB —';
    document.getElementById('px-lum').textContent = 'L —';
    document.getElementById('px-mask').textContent = 'Mask —';
    sync2DContextBar();
    return;
  }
  const entry = getPhotoEntry(cam);
  if (!entry) return;

  const scale = Math.min((W - 24) / entry.width, (H - 24) / entry.height) * State.view2D.zoom;
  const ox = (W - entry.width * scale) * 0.5 + State.view2D.panX;
  const oy = (H - entry.height * scale) * 0.5 + State.view2D.panY;
  State.view2D.transform = { ox, oy, scale, width: entry.width, height: entry.height };

  ctx.save();
  ctx.translate(ox, oy);
  ctx.scale(scale, scale);

  ctx.drawImage(entry.photoCanvas, 0, 0);
  ctx.save();
  ctx.globalAlpha = State.maskLegacyBlue ? 0.92 : State.maskOpacity;
  ctx.drawImage(entry.maskCanvas, 0, 0);
  ctx.restore();

  // Reproject 3D Wireframe Overlay
  if (State.showReproj) {
    solveModelHierarchy();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.72)';
    ctx.lineWidth = 1.5 / scale;
    Object.values(SolvedBlocks).forEach(sb => {
      if (!sb.visible || sb.block.type === 'ground_plane') return;
      sb.localGeom.edges.forEach(([i0, i1]) => {
        const p0 = projectPointToCamera(cam, sb.worldVerts[i0], State.applyDistToReproj);
        const p1 = projectPointToCamera(cam, sb.worldVerts[i1], State.applyDistToReproj);
        if (!p0 || !p1) return;
        ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
      });
    });
  }

  drawHorizonOverlay(ctx, cam, scale);

  // Marked 2D Edges with Per-Edge Equation 5.4 Error Heatmap
  ctx.lineCap = 'round';
  (cam.features || []).forEach(feat => {
    const isSel = feat.id === State.selectedFeatureId;
    const err = computeEdgeError(cam, feat);
    let col = '#94a3b8';
    if (err) col = State.showHeatmap ? getHeatmapColor(err.rms) : '#fbbf24';
    const suspect = State.suspectLinks && State.suspectLinks.has(`${cam.id}|${feat.id}`);
    if (suspect) col = '#f43f5e';
    if (isSel) col = '#22d3ee';

    ctx.strokeStyle = 'rgba(0, 0, 0, 0.85)';
    ctx.lineWidth = (isSel ? 5.2 : 4.0) / scale;
    ctx.beginPath(); ctx.moveTo(feat.x1, feat.y1); ctx.lineTo(feat.x2, feat.y2); ctx.stroke();

    ctx.strokeStyle = col;
    ctx.lineWidth = (isSel ? 2.8 : 2.0) / scale;
    ctx.beginPath(); ctx.moveTo(feat.x1, feat.y1); ctx.lineTo(feat.x2, feat.y2); ctx.stroke();

    if (isSel) {
      [[feat.x1, feat.y1], [feat.x2, feat.y2]].forEach(([hx, hy]) => {
        ctx.beginPath(); ctx.arc(hx, hy, 5.5 / scale, 0, Math.PI * 2);
        ctx.fillStyle = '#0f172a'; ctx.fill();
        ctx.strokeStyle = '#22d3ee'; ctx.lineWidth = 2 / scale; ctx.stroke();
      });
    }
  });

  // Marked Feature Points
  (cam.points || []).forEach(pt => {
    ctx.strokeStyle = '#fbbf24';
    ctx.lineWidth = 1.6 / scale;
    ctx.beginPath();
    ctx.moveTo(pt.x - 6 / scale, pt.y); ctx.lineTo(pt.x + 6 / scale, pt.y);
    ctx.moveTo(pt.x, pt.y - 6 / scale); ctx.lineTo(pt.x, pt.y + 6 / scale);
    ctx.stroke();
  });

  ctx.restore();
  document.getElementById('px-zoom').textContent = Math.round(State.view2D.zoom * 100) + '%';
  sync2DContextBar();
}

