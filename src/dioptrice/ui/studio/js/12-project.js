function openNewModal() {
  document.getElementById('new-modal-backdrop').classList.add('open');
}
function closeNewModal() {
  document.getElementById('new-modal-backdrop').classList.remove('open');
}

function newEmptyProject() {
  pushUndo('New Empty Project');
  if (State.orbitTurntable) {
    State.orbitTurntable = false;
    document.getElementById('btn-3d-orbit').classList.remove('active');
    document.getElementById('btn-vdtm-fly').classList.remove('btn-primary');
  }
  if (State.cadMateMode) setCADMateMode(false);
  if (State.renderMode !== 'solid') setRenderMode('solid');

  State.symbols = {};
  State.blocks = {
    ground_plane: { id: 'ground_plane', name: 'ground_plane', type: 'ground_plane', parentId: null, visible: true, params: {}, relation: makeRel() }
  };
  State.cameras = [];
  State.photoCache = {};
  State.selectedBlockId = 'ground_plane';
  State.selectedEdge = null;
  State.selectedFeatureId = null;
  State.selectedCameraId = '';
  State.rmsHistory = [0];
  State.view2D.zoom = 1; State.view2D.panX = 0; State.view2D.panY = 0;
  World3D.target = [0, 0.7, 0]; World3D.radius = 8.5; World3D.theta = -0.74; World3D.phi = 1.15;

  closeNewModal();
  solverLog('Started new empty project from scratch.', 'info');
  drawSolverSparkline();
  refreshAllViews();
  showToast('New blank project ready — Import photos & add blocks to begin');
}

function resetDemoProject() {
  pushUndo('Load Demo Project');
  if (State.cadMateMode) setCADMateMode(false);
  if (State.renderMode !== 'solid') setRenderMode('solid');
  State.photoCache = {};
  initDefaultModelAndCameras();
  solveModelHierarchy();
  populateDefaultCorrespondences();
  populateDefaultHorizons();
  State.selectedBlockId = 'main';
  State.selectedCameraId = State.cameras[0].id;
  State.selectedEdge = null;
  State.selectedFeatureId = null;
  State.rmsHistory = [0];
  State.groundTruth = captureSnapshot();
  closeNewModal();
  solverLog('Loaded demo pavilion project (0.00 px RMS).', 'ok');
  drawSolverSparkline();
  refreshAllViews();
  showToast('Loaded demo pavilion project');
}

let toastTimer = null;
function showToast(msg) {
  const el = document.getElementById('toast');
  if (!el) return;
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 2400);
}

function pointInPoly2D(px, py, pts) {
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const xi = pts[i][0], yi = pts[i][1], xj = pts[j][0], yj = pts[j][1];
    if (((yi > py) !== (yj > py)) && (px < (xj - xi) * (py - yi) / ((yj - yi) || 1e-9) + xi)) inside = !inside;
  }
  return inside;
}
function distToSeg2D(px, py, x1, y1, x2, y2) {
  const dx=x2-x1, dy=y2-y1, l2=dx*dx+dy*dy;
  const t = Math.max(0, Math.min(1, l2>0 ? ((px-x1)*dx+(py-y1)*dy)/l2 : 0));
  return Math.hypot(px-(x1+t*dx), py-(y1+t*dy));
}

function pick3D(mx, my) {
  for (const c of World3D.hitCameras) {
    if (Math.hypot(mx-c.x, my-c.y) <= c.r) {
      selectCamera(c.cameraId); setInspectorTab('camera'); showToast(`Selected camera: ${c.cameraId}`); return;
    }
  }
  if (State.wireframe) {
    let best = null, bestD = 8;
    for (const e of World3D.hitEdges) {
      const d = distToSeg2D(mx, my, e.x1, e.y1, e.x2, e.y2);
      if (d < bestD) { bestD = d; best = e; }
    }
    if (best) {
      State.selectedEdge = { blockId: best.blockId, edgeIndex: best.edgeIndex };
      selectBlock(best.blockId);
      sync2DContextBar();
      showToast(`Selected 3D edge: ${best.blockId}#${best.edgeIndex} (Shift+Click 2D edge to link)`);
      return;
    }
  }
  for (let i = World3D.hitFaces.length - 1; i >= 0; i--) {
    if (pointInPoly2D(mx, my, World3D.hitFaces[i].pts)) {
      selectBlock(World3D.hitFaces[i].blockId);
      setInspectorTab('block');
      return;
    }
  }
}

