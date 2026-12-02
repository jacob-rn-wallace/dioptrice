function bindEvents() {
  // Topbar: Outliner Toggle & Split/3D/2D Layout Switcher
  document.getElementById('btn-toggle-outliner').addEventListener('click', () => {
    document.getElementById('outliner-panel').classList.toggle('collapsed');
    setTimeout(() => { render3DViewport(); render2DViewport(); }, 180);
  });
  document.querySelectorAll('.segmented-ctrl [data-layout]').forEach(btn => {
    btn.addEventListener('click', () => {
      State.layout = btn.dataset.layout;
      document.querySelectorAll('.segmented-ctrl [data-layout]').forEach(b => b.classList.toggle('active', b === btn));
      const sv = document.getElementById('split-viewport');
      sv.classList.remove('mode-3d', 'mode-2d');
      if (State.layout === '3d') sv.classList.add('mode-3d');
      if (State.layout === '2d') sv.classList.add('mode-2d');
      render3DViewport(); render2DViewport();
    });
  });

  // Import / Export & Project I/O
  document.getElementById('btn-new-project').addEventListener('click', openNewModal);
  document.getElementById('btn-close-new').addEventListener('click', closeNewModal);
  document.getElementById('btn-cancel-new').addEventListener('click', closeNewModal);
  document.getElementById('btn-confirm-blank').addEventListener('click', newEmptyProject);
  document.getElementById('btn-confirm-demo').addEventListener('click', resetDemoProject);
  document.getElementById('new-modal-backdrop').addEventListener('click', e => { if (e.target.id === 'new-modal-backdrop') closeNewModal(); });

  const expMenu = document.getElementById('export-dropdown');
  document.getElementById('btn-export-menu').addEventListener('click', e => { e.stopPropagation(); expMenu.classList.toggle('open'); });
  document.getElementById('btn-export-gltf').addEventListener('click', () => { expMenu.classList.remove('open'); exportGLTF(); });
  document.getElementById('btn-export-vrml').addEventListener('click', () => { expMenu.classList.remove('open'); exportVRML(); });
  document.getElementById('btn-export-obj').addEventListener('click', () => { expMenu.classList.remove('open'); exportOBJ(); });
  document.getElementById('btn-save-project').addEventListener('click', saveFacadeProject);
  document.getElementById('btn-open-stereo').addEventListener('click', openStereoModal);
  document.getElementById('btn-vdtm-open-stereo').addEventListener('click', openStereoModal);
  document.getElementById('btn-close-stereo').addEventListener('click', closeStereoModal);
  document.getElementById('btn-run-stereo').addEventListener('click', runModelBasedStereo);
  document.getElementById('stereo-modal-backdrop').addEventListener('click', e => { if (e.target.id === 'stereo-modal-backdrop') closeStereoModal(); });

  const fileIn = document.getElementById('file-import');
  document.getElementById('btn-import-photo').addEventListener('click', () => fileIn.click());
  fileIn.addEventListener('change', e => {
    Array.from(e.target.files || []).forEach(file => {
      if (file.name.endsWith('.facade') || file.name.endsWith('.json')) {
        const r = new FileReader();
        r.onload = ev => {
          try {
            const data = JSON.parse(ev.target.result);
            const cams = data.cameras || data.images;
            if (data.symbols && data.blocks && cams) {
              pushUndo(`Load ${file.name}`);
              State.symbols = data.symbols;
              State.blocks = data.blocks;
              State.cameras = cams.map(c => ({
                id: c.id, ext: c.ext, defaultExt: c.defaultExt || { ...c.ext },
                locks: c.locks || { X:false, Y:false, Z:false, RX:false, RY:false, RZ:false },
                intr: c.intr, features: c.features || [], points: c.points || [], limbs: c.limbs || []
              }));
              State.photoCache = {};
              State.selectedCameraId = State.cameras[0]?.id || '';
              State.selectedBlockId = State.blocks.main ? 'main' : (Object.keys(State.blocks)[1] || 'ground_plane');
              refreshAllViews();
              showToast(`Loaded project "${file.name}"`);
            } else {
              showToast('Unrecognized .facade project structure');
            }
          } catch (err) { showToast('Failed to parse .facade project file'); }
        };
        r.readAsText(file);
      } else {
        const r = new FileReader();
        r.onload = ev => {
          const im = new Image();
          im.onload = () => {
            const ext = { X:0, Y:0.9, Z:5.2, RX:6, RY:0, RZ:0 };
            const cam = {
              id: file.name, customImage: im, ext: { ...ext }, defaultExt: { ...ext },
              locks: { X:false, Y:false, Z:false, RX:false, RY:false, RZ:false },
              intr: { u0:im.naturalWidth/2, v0:im.naturalHeight/2, f:Math.round(im.naturalWidth*1.15), a:1, cx:im.naturalWidth/2, cy:im.naturalHeight/2, k1:0, k2:0 },
              features: [], points: [], limbs: []
            };
            State.cameras.push(cam); selectCamera(cam.id); showToast(`Imported "${file.name}"`);
          };
          im.src = ev.target.result;
        };
        r.readAsDataURL(file);
      }
    });
    fileIn.value = '';
  });

  // Add / Delete Block
  const addMenu = document.getElementById('add-block-menu');
  document.getElementById('btn-add-block').addEventListener('click', e => { e.stopPropagation(); addMenu.classList.toggle('open'); });
  addMenu.querySelectorAll('[data-add-type]').forEach(b => b.addEventListener('click', () => { addMenu.classList.remove('open'); addChildBlock(b.dataset.addType); }));
  document.addEventListener('click', () => { addMenu.classList.remove('open'); expMenu.classList.remove('open'); });
  document.getElementById('btn-del-block').addEventListener('click', deleteSelectedBlock);

  // Splitter
  const splitter = document.getElementById('viewport-splitter'), sv = document.getElementById('split-viewport');
  const p3 = document.getElementById('pane-3d'), p2 = document.getElementById('pane-2d');
  splitter.addEventListener('mousedown', e => {
    e.preventDefault(); splitter.classList.add('dragging');
    const onM = me => {
      const rect = sv.getBoundingClientRect();
      const pct = Math.max(20, Math.min(80, ((me.clientX - rect.left)/rect.width)*100));
      p3.style.flex = `1 1 ${pct}%`; p2.style.flex = `1 1 ${100-pct}%`;
      render3DViewport(); render2DViewport();
    };
    const onU = () => { splitter.classList.remove('dragging'); window.removeEventListener('mousemove', onM); window.removeEventListener('mouseup', onU); };
    window.addEventListener('mousemove', onM); window.addEventListener('mouseup', onU);
  });

  // 3D HUD & Canvas
  document.getElementById('btn-3d-solid').addEventListener('click', () => setRenderMode('solid'));
  document.getElementById('btn-3d-wire').addEventListener('click', () => setRenderMode('wire'));
  document.getElementById('btn-3d-vdtm').addEventListener('click', () => setRenderMode('vdtm'));
  document.getElementById('btn-3d-mate').addEventListener('click', () => setCADMateMode(!State.cadMateMode));
  document.getElementById('btn-mate-clear').addEventListener('click', () => { State.cadSelection = []; syncCADMateBar(); render3DViewport(); });
  document.getElementById('btn-3d-pip').addEventListener('click', e => { State.showPiP = !State.showPiP; e.currentTarget.classList.toggle('active-cyan', State.showPiP); render3DViewport(); });
  const toggleOrbitTurntable = () => {
    State.orbitTurntable = !State.orbitTurntable;
    document.getElementById('btn-3d-orbit').classList.toggle('active', State.orbitTurntable);
    document.getElementById('btn-vdtm-fly').classList.toggle('btn-primary', State.orbitTurntable);
    if (!State.orbitTurntable && State.renderMode === 'vdtm') render3DViewport(); // crisp full-res on stop
  };
  document.getElementById('btn-3d-orbit').addEventListener('click', toggleOrbitTurntable);
  document.getElementById('btn-3d-reset').addEventListener('click', () => { World3D.target=[0,0.95,0]; World3D.radius=9.8; World3D.theta=-0.74; World3D.phi=1.15; render3DViewport(); });

  // VDTM Inspector Tab Controls
  document.getElementById('btn-vdtm-toggle').addEventListener('click', () => setRenderMode(State.renderMode === 'vdtm' ? 'solid' : 'vdtm'));
  document.getElementById('btn-vdtm-fly').addEventListener('click', () => {
    if (State.renderMode !== 'vdtm') setRenderMode('vdtm');
    toggleOrbitTurntable();
  });
  document.getElementById('btn-vdtm-snap').addEventListener('click', () => {
    if (State.renderMode !== 'vdtm') setRenderMode('vdtm');
    const prevQ = State.vdtm.quality; State.vdtm.quality = 'full';
    render3DViewport();
    State.vdtm.quality = prevQ;
    const a = document.createElement('a');
    a.href = document.getElementById('canvas-3d').toDataURL('image/png');
    a.download = 'Dioptrice_VDTM_Render.png'; a.click();
    showToast('Saved full-res VDTM snapshot (Dioptrice_VDTM_Render.png)');
  });
  document.getElementById('vdtm-use-masks').addEventListener('change', e => { State.vdtm.useMasks = e.target.checked; if (State.renderMode === 'vdtm') render3DViewport(); });
  document.getElementById('vdtm-hole-fill').addEventListener('change', e => { State.vdtm.holeFill = e.target.checked; if (State.renderMode === 'vdtm') render3DViewport(); });
  document.getElementById('vdtm-feather').addEventListener('change', e => { State.vdtm.feather = e.target.checked; if (State.renderMode === 'vdtm') render3DViewport(); });
  document.getElementById('vdtm-quality').addEventListener('change', e => { State.vdtm.quality = e.target.value; if (State.renderMode === 'vdtm') render3DViewport(); });

  const c3 = document.getElementById('canvas-3d');
  let drag3=false, mode3='orbit', lx3=0, ly3=0, mv3=0;
  c3.addEventListener('mousedown', e => {
    if (e.button === 1 || e.button === 2) e.preventDefault();
    drag3=true; State.isDragging3D=true; mode3=(e.button===2||e.button===1||e.shiftKey)?'pan':'orbit'; lx3=e.clientX; ly3=e.clientY; mv3=0;
  });
  c3.addEventListener('auxclick', e => { if (e.button === 1) e.preventDefault(); });
  c3.addEventListener('contextmenu', e => e.preventDefault());
  c3.addEventListener('wheel', e => {
    e.preventDefault();
    World3D.radius = Math.max(2.0, Math.min(28.0, World3D.radius * (e.deltaY > 0 ? 1.1 : 0.91)));
    render3DViewport();
  }, { passive: false });
  c3.addEventListener('mousemove', e => {
    if (drag3 || !State.cadMateMode || State.renderMode === 'vdtm') return;
    const r = c3.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    State.cadHover = pickCADEntity(mx, my);
    const hv = document.getElementById('hud-3d-hover');
    if (State.cadHover) {
      hv.textContent = State.cadHover.label;
      hv.style.left = Math.min(r.width - 150, mx + 14) + 'px';
      hv.style.top  = Math.max(8, my - 26) + 'px';
      hv.style.display = 'block';
      c3.style.cursor = 'crosshair';
    } else {
      hv.style.display = 'none';
      c3.style.cursor = 'default';
    }
    render3DViewport();
  });
  c3.addEventListener('mouseleave', () => {
    if (State.cadHover) {
      State.cadHover = null;
      const hv = document.getElementById('hud-3d-hover');
      if (hv) hv.style.display = 'none';
      render3DViewport();
    }
  });
  window.addEventListener('mousemove', e => {
    if (!drag3) return;
    const dx=e.clientX-lx3, dy=e.clientY-ly3; mv3+=Math.hypot(dx,dy); lx3=e.clientX; ly3=e.clientY;
    if (mode3 === 'orbit') { World3D.theta -= dx*0.008; World3D.phi = Math.max(0.12, Math.min(Math.PI*0.49, World3D.phi - dy*0.008)); }
    else {
      const sp=Math.sin(World3D.phi), eye=[World3D.target[0]+World3D.radius*sp*Math.sin(World3D.theta), World3D.target[1]+World3D.radius*Math.cos(World3D.phi), World3D.target[2]+World3D.radius*sp*Math.cos(World3D.theta)];
      const fwd=Vec3.norm(Vec3.sub(World3D.target, eye)), right=Vec3.norm(Vec3.cross(fwd,[0,1,0])), up=Vec3.cross(right,fwd), s=World3D.radius*0.0014;
      World3D.target = Vec3.add(World3D.target, Vec3.add(Vec3.scale(right,-dx*s), Vec3.scale(up,dy*s)));
    }
    render3DViewport();
  });
  window.addEventListener('mouseup', e => {
    if (!drag3) return;
    const click = mv3 < 5; drag3 = false; State.isDragging3D = false;
    if (State.renderMode === 'vdtm') render3DViewport(); // crisp full-res VDTM pass on drag release
    if (click && e.target === c3 && e.button === 0 && State.renderMode !== 'vdtm') {
      const r = c3.getBoundingClientRect();
      const mx = e.clientX - r.left, my = e.clientY - r.top;
      if (State.cadMateMode) {
        const picked = pickCADEntity(mx, my);
        if (picked) {
          if (State.cadSelection.length >= 2) State.cadSelection = [picked];
          else State.cadSelection.push(picked);
          selectBlock(picked.blockId);
          syncCADMateBar();
          render3DViewport();
        }
      } else {
        pick3D(mx, my);
      }
    }
  });

  // Inspector Tabs & Controls
  document.querySelectorAll('.inspector-tabs .tab-btn').forEach(b => b.addEventListener('click', () => setInspectorTab(b.dataset.tab)));

  document.getElementById('insp-blk-name').addEventListener('change', e => {
    const blk = State.blocks[State.selectedBlockId], nn = e.target.value.trim().replace(/\s+/g, '_');
    if (!blk || !nn || blk.id === 'ground_plane' || State.blocks[nn]) { renderBlockInspector(); return; }
    const oid = blk.id; blk.id = blk.name = nn; State.blocks[nn] = blk; delete State.blocks[oid];
    Object.values(State.blocks).forEach(b => { if (b.parentId === oid) b.parentId = nn; });
    State.cameras.forEach(c => c.features.forEach(f => { if (f.corr && f.corr.blockId === oid) f.corr.blockId = nn; }));
    State.selectedBlockId = nn; refreshAllViews();
  });
  document.getElementById('insp-blk-parent').addEventListener('change', e => {
    const blk = State.blocks[State.selectedBlockId], pn = e.target.value;
    if (!blk || !pn || !State.blocks[pn] || pn === blk.id) { renderBlockInspector(); return; }
    let c = pn; while (c) { if (c === blk.id) { renderBlockInspector(); return; } c = State.blocks[c]?.parentId; }
    blk.parentId = pn; refreshAllViews();
  });
  document.getElementById('insp-axis-aligned').addEventListener('click', () => { const b = State.blocks[State.selectedBlockId]; if (b) { b.relation.axisAligned = !b.relation.axisAligned; refreshAllViews(); } });
  document.getElementById('insp-twirl-toggle').addEventListener('click', () => { const tw = State.blocks[State.selectedBlockId]?.relation.twirl; if (tw) { tw.enabled = !tw.enabled; refreshAllViews(); } });
  document.getElementById('insp-twirl-axis').addEventListener('click', () => { const tw = State.blocks[State.selectedBlockId]?.relation.twirl; if (tw) { const o=['X','Y','Z']; tw.axis = o[(o.indexOf(tw.axis)+1)%3]; refreshAllViews(); } });
  document.getElementById('insp-twirl-angle').addEventListener('change', e => { const tw = State.blocks[State.selectedBlockId]?.relation.twirl, v = parseFloat(e.target.value); if (tw && !isNaN(v)) { tw.angle = v; refreshAllViews(); } });
  document.getElementById('insp-twirl-lock').addEventListener('click', () => { const tw = State.blocks[State.selectedBlockId]?.relation.twirl; if (tw) { tw.isConst = !tw.isConst; renderBlockInspector(); } });

  // Camera Quick Nudge & Reset (instant heatmap test!)
  document.getElementById('btn-cam-nudge').addEventListener('click', () => {
    const cam = State.cameras.find(c => c.id === State.selectedCameraId); if (!cam) return;
    cam.ext.RY = +(cam.ext.RY + 2.0).toFixed(2);
    cam.ext.RX = +(cam.ext.RX + 0.5).toFixed(2);
    refreshAllViews();
    showToast(`Nudged ${cam.id} (+2° Azim) — watch Error Heatmap!`);
  });
  document.getElementById('btn-cam-reset').addEventListener('click', () => {
    const cam = State.cameras.find(c => c.id === State.selectedCameraId); if (!cam || !cam.defaultExt) return;
    cam.ext = { ...cam.defaultExt };
    refreshAllViews();
    showToast(`Reset ${cam.id} to calibrated pose`);
  });
  document.getElementById('cam-apply-dist').addEventListener('change', e => {
    State.applyDistToReproj = e.target.checked; render2DViewport();
  });

  // 2D Photo Viewer: Wheel Zoom, Middle-Mouse Pan, Pixel Telemetry, Feature Marking & Masking
  const c2 = document.getElementById('canvas-2d');
  const toImg2D = (clientX, clientY) => {
    const r = c2.getBoundingClientRect();
    const cx = clientX - r.left, cy = clientY - r.top;
    const tr = State.view2D.transform || { ox: 0, oy: 0, scale: 1, width: 768, height: 512 };
    return { cx, cy, ix: (cx - tr.ox) / tr.scale, iy: (cy - tr.oy) / tr.scale, scale: tr.scale };
  };

  c2.addEventListener('contextmenu', e => { e.preventDefault(); if (State.activeTool === 'horizon') finishHorizon(); });
  c2.addEventListener('auxclick', e => { if (e.button === 1) e.preventDefault(); });
  c2.addEventListener('wheel', e => {
    e.preventDefault();
    const r = c2.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    const prevZ = State.view2D.zoom;
    const nextZ = Math.max(0.4, Math.min(10.0, prevZ * (e.deltaY < 0 ? 1.15 : 0.87)));
    const ratio = nextZ / prevZ;
    // Zoom smoothly toward cursor position
    const cx = r.width * 0.5, cy = r.height * 0.5;
    State.view2D.panX = (mx - cx) - ((mx - cx) - State.view2D.panX) * ratio;
    State.view2D.panY = (my - cy) - ((my - cy) - State.view2D.panY) * ratio;
    State.view2D.zoom = nextZ;
    render2DViewport();
  }, { passive: false });

  c2.addEventListener('mousemove', e => {
    const cam = State.cameras.find(c => c.id === State.selectedCameraId);
    if (!cam) return;
    const entry = getPhotoEntry(cam);
    if (!entry) return;
    const { ix, iy } = toImg2D(e.clientX, e.clientY);
    if (ix >= 0 && iy >= 0 && ix < entry.width && iy < entry.height) {
      const x = Math.floor(ix), y = Math.floor(iy), idx = y * entry.width + x, off = idx * 4;
      const pd = entry.photoData.data;
      const r = pd[off], g = pd[off + 1], b = pd[off + 2];
      const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
      const mPct = Math.round((entry.maskAlpha[idx] / 255) * 100);
      document.getElementById('px-xy').textContent = `X ${ix.toFixed(1)} Y ${iy.toFixed(1)}`;
      document.getElementById('px-swatch').style.background = `rgb(${r},${g},${b})`;
      document.getElementById('px-rgb').textContent = `RGB ${r},${g},${b}`;
      document.getElementById('px-lum').textContent = `L ${lum.toFixed(2)}`;
      document.getElementById('px-mask').textContent = `Mask ${mPct}%`;
    }
  });

  c2.addEventListener('mousedown', e => {
    const cam = State.cameras.find(c => c.id === State.selectedCameraId);
    if (!cam) return;

    // Middle-mouse drag OR Pan tool left-drag
    if (e.button === 1 || (e.button === 0 && State.activeTool === 'pan')) {
      e.preventDefault();
      const sx = e.clientX, sy = e.clientY, ox = State.view2D.panX, oy = State.view2D.panY;
      c2.style.cursor = 'grabbing';
      const onM = me => {
        State.view2D.panX = ox + (me.clientX - sx);
        State.view2D.panY = oy + (me.clientY - sy);
        render2DViewport();
      };
      const onU = () => {
        c2.style.cursor = State.activeTool === 'pan' ? 'grab' : (State.activeTool === 'select' ? 'default' : 'crosshair');
        window.removeEventListener('mousemove', onM);
        window.removeEventListener('mouseup', onU);
      };
      window.addEventListener('mousemove', onM);
      window.addEventListener('mouseup', onU);
      return;
    }
    if (e.button !== 0) return;

    const pt = toImg2D(e.clientX, e.clientY);
    const entry = getPhotoEntry(cam);

    if (State.activeTool === 'mask' || State.activeTool === 'eraser') {
      const erase = State.activeTool === 'eraser';
      paintFeatheredMask(entry, pt.ix, pt.iy, erase);
      render2DViewport();
      const onM = me => {
        const p = toImg2D(me.clientX, me.clientY);
        paintFeatheredMask(entry, p.ix, p.iy, erase);
        render2DViewport();
      };
      const onU = () => {
        window.removeEventListener('mousemove', onM);
        window.removeEventListener('mouseup', onU);
        renderCameraInspector();
        renderFilmstrip();
        renderVDTMMaskSummary();
        if (State.renderMode === 'vdtm') render3DViewport();
      };
      window.addEventListener('mousemove', onM);
      window.addEventListener('mouseup', onU);
      return;
    }

    if (State.activeTool === 'horizon') { horizonClick(cam, pt); return; }

    if (State.activeTool === 'point') {
      pushUndo('Add Feature Point');
      const [sx, sy] = sobelSnapPoint(cam, pt.ix, pt.iy);
      cam.points.push({ x: sx, y: sy });
      render2DViewport();
      return;
    }

    if (State.activeTool === 'edge') {
      pushUndo('Mark 2D Edge');
      const [sx, sy] = sobelSnapPoint(cam, pt.ix, pt.iy);
      const feat = { id: State.nextFeatureId++, x1: sx, y1: sy, x2: sx, y2: sy, corr: null };
      cam.features.push(feat);
      State.selectedFeatureId = feat.id;
      const onM = me => {
        const p = toImg2D(me.clientX, me.clientY);
        const [ex, ey] = sobelSnapPoint(cam, p.ix, p.iy);
        feat.x2 = ex; feat.y2 = ey;
        render2DViewport();
      };
      const onU = () => {
        window.removeEventListener('mousemove', onM);
        window.removeEventListener('mouseup', onU);
        if (Math.hypot(feat.x2 - feat.x1, feat.y2 - feat.y1) < 4) {
          cam.features.pop();
          State.selectedFeatureId = null;
        }
        refreshAllViews();
      };
      window.addEventListener('mousemove', onM);
      window.addEventListener('mouseup', onU);
      return;
    }

    if (State.activeTool === 'select') {
      // Check endpoint drag on currently selected feature first
      const curFeat = (cam.features || []).find(f => f.id === State.selectedFeatureId);
      if (curFeat) {
        const hitR = 10 / pt.scale;
        let which = null;
        if (Math.hypot(pt.ix - curFeat.x1, pt.iy - curFeat.y1) < hitR) which = 1;
        else if (Math.hypot(pt.ix - curFeat.x2, pt.iy - curFeat.y2) < hitR) which = 2;
        if (which) {
          pushUndo(`Drag Edge #${curFeat.id}`);
          const onM = me => {
            const p = toImg2D(me.clientX, me.clientY);
            const [nx, ny] = sobelSnapPoint(cam, p.ix, p.iy);
            if (which === 1) { curFeat.x1 = nx; curFeat.y1 = ny; }
            else { curFeat.x2 = nx; curFeat.y2 = ny; }
            syncGlobalTelemetry();
            render2DViewport();
            renderEdgesInspector();
            renderFilmstrip();
          };
          const onU = () => {
            window.removeEventListener('mousemove', onM);
            window.removeEventListener('mouseup', onU);
            triggerLiveSolver();
          };
          window.addEventListener('mousemove', onM);
          window.addEventListener('mouseup', onU);
          return;
        }
      }

      // Otherwise hit-test edge segments
      let bestF = null, bestD = 11 / pt.scale;
      (cam.features || []).forEach(f => {
        const d = distToSeg2D(pt.ix, pt.iy, f.x1, f.y1, f.x2, f.y2);
        if (d < bestD) { bestD = d; bestF = f; }
      });
      State.selectedFeatureId = bestF ? bestF.id : null;
      if (bestF && e.shiftKey && State.selectedEdge) {
        pushUndo(`Link Edge #${bestF.id}`);
        bestF.corr = { blockId: State.selectedEdge.blockId, edgeIndex: State.selectedEdge.edgeIndex };
        showToast(`Linked Edge #${bestF.id} ↔ ${bestF.corr.blockId}#${bestF.corr.edgeIndex}`);
        refreshAllViews();
        triggerLiveSolver();
      } else {
        render2DViewport();
        renderEdgesInspector();
      }
    }
  });

  // 2D Floating Toolbar & Context Action Bar
  document.querySelectorAll('#hud-2d-tools [data-tool]').forEach(btn => {
    btn.addEventListener('click', () => setActiveTool(btn.dataset.tool));
  });
  document.getElementById('btn-brush-dec').addEventListener('click', () => {
    State.brushSize = Math.max(4, State.brushSize - 4);
    document.getElementById('lbl-brush-sz').textContent = State.brushSize;
  });
  document.getElementById('btn-brush-inc').addEventListener('click', () => {
    State.brushSize = Math.min(64, State.brushSize + 4);
    document.getElementById('lbl-brush-sz').textContent = State.brushSize;
  });
  document.getElementById('hud-brush-feather').addEventListener('input', e => {
    State.brushFeather = parseInt(e.target.value, 10) || 0;
    document.getElementById('lbl-brush-fth').textContent = State.brushFeather + '%';
  });
  document.getElementById('btn-2d-snap').addEventListener('click', e => {
    State.sobelSnap = !State.sobelSnap;
    e.currentTarget.classList.toggle('active-cyan', State.sobelSnap);
  });
  document.getElementById('btn-2d-reproj').addEventListener('click', e => {
    State.showReproj = !State.showReproj;
    e.currentTarget.classList.toggle('active-cyan', State.showReproj);
    render2DViewport();
  });
  document.getElementById('btn-2d-heatmap').addEventListener('click', e => {
    State.showHeatmap = !State.showHeatmap;
    e.currentTarget.classList.toggle('active-emerald', State.showHeatmap);
    render2DViewport();
    render3DViewport();
  });
  document.getElementById('btn-2d-automask').addEventListener('click', () => {
    const cam = State.cameras.find(c => c.id === State.selectedCameraId);
    if (cam) autoMaskTrees(cam);
  });

  document.getElementById('ctx-btn-link').addEventListener('click', () => {
    const cam = State.cameras.find(c => c.id === State.selectedCameraId);
    const feat = cam && cam.features.find(f => f.id === State.selectedFeatureId);
    if (feat && State.selectedEdge) {
      pushUndo(`Link Edge #${feat.id}`);
      feat.corr = { blockId: State.selectedEdge.blockId, edgeIndex: State.selectedEdge.edgeIndex };
      refreshAllViews();
      triggerLiveSolver();
      showToast(`Linked Edge #${feat.id} ↔ ${feat.corr.blockId}#${feat.corr.edgeIndex}`);
    }
  });
  document.getElementById('ctx-btn-locate').addEventListener('click', () => {
    const cam = State.cameras.find(c => c.id === State.selectedCameraId);
    const feat = cam && cam.features.find(f => f.id === State.selectedFeatureId);
    if (feat && feat.corr) {
      setRenderMode('wire');
      State.selectedEdge = { ...feat.corr };
      selectBlock(feat.corr.blockId);
    }
  });
  document.getElementById('ctx-btn-unlink').addEventListener('click', () => {
    const cam = State.cameras.find(c => c.id === State.selectedCameraId);
    const feat = cam && cam.features.find(f => f.id === State.selectedFeatureId);
    if (feat) { pushUndo(`Unlink Edge #${feat.id}`); feat.corr = null; refreshAllViews(); }
  });
  document.getElementById('ctx-btn-delete').addEventListener('click', deleteSelected2DFeature);

  // Smart Obstruction Masking (Camera & VDTM Tabs)
  document.getElementById('btn-mask-auto-one').addEventListener('click', () => {
    const cam = State.cameras.find(c => c.id === State.selectedCameraId);
    if (cam) autoMaskTrees(cam);
  });
  const maskAllCameras = () => {
    State.cameras.forEach(c => autoMaskTrees(c, true));
    refreshAllViews();
    showToast('Auto-masked foreground trees across all cameras');
  };
  document.getElementById('btn-mask-auto-all').addEventListener('click', maskAllCameras);
  document.getElementById('btn-vdtm-automask-all').addEventListener('click', maskAllCameras);
  document.getElementById('mask-opacity-slider').addEventListener('input', e => {
    const pct = parseInt(e.target.value, 10) || 58;
    State.maskOpacity = pct / 100;
    document.getElementById('mask-opacity-val').textContent = pct + '%';
    render2DViewport();
  });
  document.getElementById('mask-legacy-blue').addEventListener('change', e => {
    State.maskLegacyBlue = e.target.checked;
    State.cameras.forEach(c => { const en = State.photoCache[c.id]; if (en) rebuildMaskCanvas(en); });
    render2DViewport();
  });
  document.getElementById('btn-mask-clear').addEventListener('click', () => {
    const cam = State.cameras.find(c => c.id === State.selectedCameraId);
    const en = cam && getPhotoEntry(cam);
    if (!en) return;
    en.maskAlpha.fill(0);
    rebuildMaskCanvas(en);
    refreshAllViews();
    showToast(`Cleared mask on ${cam.id}`);
  });

  // Topbar & Solver Tab Controls
  const toggleLiveSolver = (force) => {
    State.liveSolver = force !== undefined ? !!force : !State.liveSolver;
    document.getElementById('btn-live-solver').classList.toggle('on', State.liveSolver);
    document.getElementById('chk-live-solver').checked = State.liveSolver;
    showToast(`Live Background Solver: ${State.liveSolver ? 'ON' : 'OFF'}`);
    if (State.liveSolver) triggerLiveSolver();
  };
  document.getElementById('btn-live-solver').addEventListener('click', () => toggleLiveSolver());
  document.getElementById('chk-live-solver').addEventListener('change', e => toggleLiveSolver(e.target.checked));
  document.getElementById('btn-quick-solve').addEventListener('click', runFull3StageSolve);
  document.getElementById('btn-undo').addEventListener('click', performUndo);
  document.getElementById('btn-redo').addEventListener('click', performRedo);
  document.getElementById('btn-solve-full').addEventListener('click', runFull3StageSolve);
  document.getElementById('btn-solve-backend').addEventListener('click', solveOnBackend);
  document.getElementById('btn-solve-s1').addEventListener('click', () => { pushUndo('Stage 1 Rotations'); runStage1Rotations(); });
  document.getElementById('btn-solve-s2').addEventListener('click', () => { pushUndo('Stage 2 Linear'); runStage2Linear(); });
  document.getElementById('btn-solve-s3').addEventListener('click', () => { pushUndo('Stage 3 LM'); runStage3LM(14, null, false); });
  document.getElementById('btn-solve-subtree').addEventListener('click', () => { pushUndo(`Solve Subtree ${State.selectedBlockId}`); runStage3LM(14, State.selectedBlockId, false); });
  document.getElementById('btn-perturb-all').addEventListener('click', () => perturbScene(false));
  document.getElementById('btn-perturb-cams').addEventListener('click', () => perturbScene(true));
  document.getElementById('btn-reset-gt').addEventListener('click', () => {
    if (!State.groundTruth) return;
    pushUndo('Reset Ground Truth');
    restoreSnapshot(State.groundTruth);
    State.rmsHistory = [0];
    drawSolverSparkline();
    solverLog('Reset to ground truth (0.00 px RMS).', 'ok');
    showToast('Reset model & cameras to ground truth');
  });
  document.getElementById('btn-clear-log').addEventListener('click', () => {
    State.solverLogs = [];
    document.getElementById('solver-log').innerHTML = '';
  });

  // Keyboard zoom: '=' or '+' in, '-' out, on the viewport the pointer last entered (2D by default).
  let hoverView = '2d';
  c2.addEventListener('mouseenter', () => { hoverView = '2d'; });
  c3.addEventListener('mouseenter', () => { hoverView = '3d'; });
  function keyboardZoom(zoomIn) {
    if (hoverView === '3d') {
      World3D.radius = Math.max(2.0, Math.min(28.0, World3D.radius * (zoomIn ? 0.91 : 1.1)));
      render3DViewport();
      return;
    }
    const v = State.view2D, prevZ = v.zoom;
    const nextZ = Math.max(0.4, Math.min(10.0, prevZ * (zoomIn ? 1.15 : 0.87)));
    const ratio = nextZ / prevZ;  // about the viewport centre, so pan scales with zoom
    v.panX *= ratio; v.panY *= ratio; v.zoom = nextZ;
    render2DViewport();
  }

  // Keyboard shortcuts
  window.addEventListener('keydown', e => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      if (e.shiftKey) performRedo(); else performUndo();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
      e.preventDefault(); performRedo(); return;
    }
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
    if (!e.ctrlKey && !e.metaKey && !e.altKey) {
      if (e.key === '=' || e.key === '+') { e.preventDefault(); keyboardZoom(true); return; }
      if (e.key === '-' || e.key === '_') { e.preventDefault(); keyboardZoom(false); return; }
    }
    const k = e.key.toLowerCase();
    if (State.activeTool === 'horizon') {
      if (e.key === 'Enter') { e.preventDefault(); finishHorizon(); return; }
      if (e.key === 'Escape' && cancelHorizon(false)) return;
      if (e.key === 'Backspace' && cancelHorizon(true)) { e.preventDefault(); return; }
      if (e.key === 'Delete' && deleteHorizonOfSelectedBlock()) return;
    }
    if (k === 'h') setActiveTool('horizon');
    else if (k === 'v') setActiveTool('select');
    else if (k === 'e') setActiveTool('edge');
    else if (k === 'p') setActiveTool('point');
    else if (k === 'b') setActiveTool('mask');
    else if (k === 'x') setActiveTool('eraser');
    else if (k === 'z') setActiveTool('pan');
    else if (k === 'g') document.getElementById('btn-2d-snap').click();
    else if (k === 'w') setRenderMode(State.renderMode === 'wire' ? 'solid' : 'wire');
    else if (k === 't') setRenderMode(State.renderMode === 'vdtm' ? 'solid' : 'vdtm');
    else if (k === 'm') setCADMateMode(!State.cadMateMode);
    else if (e.key === 'Escape') {
      closeStereoModal();
      closeNewModal();
      if (State.cadSelection.length) { State.cadSelection = []; syncCADMateBar(); render3DViewport(); }
      else if (State.cadMateMode) setCADMateMode(false);
    }
    else if (e.key === 'Delete' || e.key === 'Backspace') deleteSelected2DFeature();
  });

  const ro = new ResizeObserver(() => { render3DViewport(); render2DViewport(); });
  ro.observe(document.getElementById('pane-3d'));
  ro.observe(document.getElementById('pane-2d'));
}

function deleteSelected2DFeature() {
  const cam = State.cameras.find(c => c.id === State.selectedCameraId);
  if (!cam || !State.selectedFeatureId) return;
  const idx = cam.features.findIndex(f => f.id === State.selectedFeatureId);
  if (idx >= 0) {
    cam.features.splice(idx, 1);
    State.selectedFeatureId = null;
    refreshAllViews();
    showToast('Deleted selected 2D edge');
  }
}

