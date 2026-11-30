/* ============================================================================
   3. PARAMETRIC BLOCK TEMPLATES & HIERARCHY SOLVER
   ============================================================================ */
// Upright round solid standing on y = 0 (display mesh only; no pickable edges, see 14-horizon.js).
function buildRoundSolid(r0, r1, h, segs = 32) {
  const vertices = [], faces = [];
  for (let i = 0; i < segs; i++) { const t = 2 * Math.PI * i / segs; vertices.push([r0 * Math.cos(t), 0, r0 * Math.sin(t)]); }
  for (let i = 0; i < segs; i++) { const t = 2 * Math.PI * i / segs; vertices.push([r1 * Math.cos(t), h, r1 * Math.sin(t)]); }
  const bc = vertices.length; vertices.push([0, 0, 0]);
  const tc = vertices.length; vertices.push([0, h, 0]);
  for (let i = 0; i < segs; i++) {
    const j = (i + 1) % segs;
    faces.push([bc, j, i]);                                     // bottom cap (faces down)
    if (r1 > 1e-9) { faces.push([i, j, segs + j], [i, segs + j, segs + i], [tc, segs + i, segs + j]); }
    else faces.push([i, j, tc]);                                // full cone: one triangle to the apex
  }
  const r = Math.max(r0, r1);
  return { vertices, faces, quads: [], edges: [], bbox: { minX:-r,maxX:r,minY:0,maxY:h,minZ:-r,maxZ:r } };
}

const BlockTemplates = {
  ground_plane: {
    label: 'Ground', defaultParams: {},
    build() {
      const vertices = [[-12,0,-12],[12,0,-12],[12,0,12],[-12,0,12]];
      return { vertices, faces: [[0,3,2],[0,2,1]], quads: [[0,3,2,1]], edges: [[0,1],[1,2],[2,3],[3,0]], bbox: { minX:-12,maxX:12,minY:0,maxY:0,minZ:-12,maxZ:12 } };
    }
  },
  box: {
    label: 'Box', defaultParams: { x: 0.55, y: 0.9, z: 0.55 },
    build(p) {
      const x = Math.max(0.02, p.x), y = Math.max(0.02, p.y), z = Math.max(0.02, p.z);
      const vertices = [[-x,0,-z],[x,0,-z],[x,0,z],[-x,0,z],[-x,y,-z],[x,y,-z],[x,y,z],[-x,y,z]];
      const quads = [[3,2,6,7],[1,0,4,5],[0,3,7,4],[2,1,5,6],[4,7,6,5],[0,1,2,3]];
      const faces = []; quads.forEach(([a,b,c,d]) => faces.push([a,b,c],[a,c,d]));
      const edges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
      return { vertices, faces, quads, edges, bbox: { minX:-x,maxX:x,minY:0,maxY:y,minZ:-z,maxZ:z } };
    }
  },
  wedge: {
    label: 'Wedge', defaultParams: { x: 0.9, y: 0.55, z: 0.7 },
    build(p) {
      const x = Math.max(0.02, p.x), y = Math.max(0.02, p.y), z = Math.max(0.02, p.z);
      const vertices = [[-x,0,-z],[x,0,-z],[x,0,z],[-x,0,z],[-x,y,0],[x,y,0]];
      const quads = [[3,2,5,4],[1,0,4,5],[0,1,2,3]];
      const faces = [[0,1,2],[0,2,3],[3,2,5],[3,5,4],[1,0,4],[1,4,5],[0,3,4],[2,1,5]];
      const edges = [[0,1],[1,2],[2,3],[3,0],[4,5],[0,4],[3,4],[1,5],[2,5]];
      return { vertices, faces, quads, tris: [[0,3,4],[2,1,5]], edges, bbox: { minX:-x,maxX:x,minY:0,maxY:y,minZ:-z,maxZ:z } };
    }
  },
  bay: {
    label: 'Bay Prism', defaultParams: { z0: 0.22, z1: 0.16, x0: 0.52, x1: 0.34, y: 1.2 },
    build(p) {
      const z0 = Math.max(0.01, p.z0), z1 = Math.max(0.01, p.z1);
      const x0 = Math.max(0.02, p.x0), x1 = Math.max(0.01, Math.min(x0, p.x1));
      const y  = Math.max(0.02, p.y), zf = z0 + z1;
      const vertices = [
        [-x0,0,0],[x0,0,0],[x0,0,z0],[x1,0,zf],[-x1,0,zf],[-x0,0,z0],
        [-x0,y,0],[x0,y,0],[x0,y,z0],[x1,y,zf],[-x1,y,zf],[-x0,y,z0]
      ];
      const quads = [[1,0,6,7],[2,1,7,8],[3,2,8,9],[4,3,9,10],[5,4,10,11],[0,5,11,6]];
      const faces = [[0,1,2],[0,2,3],[0,3,4],[0,4,5],[6,8,7],[6,9,8],[6,10,9],[6,11,10]];
      quads.forEach(([a,b,c,d]) => faces.push([a,b,c],[a,c,d]));
      const edges = [[0,1],[1,2],[2,3],[3,4],[4,5],[5,0],[6,7],[7,8],[8,9],[9,10],[10,11],[11,6],[0,6],[1,7],[2,8],[3,9],[4,10],[5,11]];
      return { vertices, faces, quads, edges, bbox: { minX:-x0,maxX:x0,minY:0,maxY:y,minZ:0,maxZ:zf } };
    }
  },
  pyramid: {
    label: 'Pyramid', defaultParams: { x: 0.35, y: 0.8, z: 0.35 },
    build(p) {
      const x = Math.max(0.02, p.x), y = Math.max(0.02, p.y), z = Math.max(0.02, p.z);
      const vertices = [[-x,0,-z],[x,0,-z],[x,0,z],[-x,0,z],[0,y,0]];
      const faces = [[0,1,2],[0,2,3],[3,2,4],[2,1,4],[1,0,4],[0,3,4]];
      const edges = [[0,1],[1,2],[2,3],[3,0],[0,4],[1,4],[2,4],[3,4]];
      return { vertices, faces, quads: [], tris: [[3,2,4],[2,1,4],[1,0,4],[0,3,4]], edges, bbox: { minX:-x,maxX:x,minY:0,maxY:y,minZ:-z,maxZ:z } };
    }
  },
  dome: {
    label: 'Dome (Half Sphere)', defaultParams: { radius: 0.45 }, curved: 'sphere',
    // A true half sphere. The mesh is for display only: a dome has no straight edges to mark,
    // so it has no pickable edges; it is observed through its horizon (see 14-horizon.js).
    build(p) {
      const r = Math.max(0.04, p.radius), segs = 24, rings = 8, vertices = [], faces = [];
      for (let ri = 0; ri < rings; ri++) {
        const phi = (ri / rings) * (Math.PI / 2), y = Math.sin(phi) * r, rr = Math.cos(phi) * r;
        for (let si = 0; si < segs; si++) { const th = (si / segs) * Math.PI * 2; vertices.push([Math.cos(th) * rr, y, Math.sin(th) * rr]); }
      }
      const apex = vertices.length; vertices.push([0, r, 0]);
      for (let ri = 0; ri < rings; ri++) {
        for (let si = 0; si < segs; si++) {
          const ns = (si + 1) % segs, a = ri * segs + si, b = ri * segs + ns;
          if (ri < rings - 1) { const c = (ri + 1) * segs + ns, d = (ri + 1) * segs + si; faces.push([a, d, c], [a, c, b]); }
          else faces.push([a, apex, b]);
        }
      }
      return { vertices, faces, quads: [], edges: [], bbox: { minX:-r,maxX:r,minY:0,maxY:r,minZ:-r,maxZ:r } };
    }
  },
  cylinder: {
    label: 'Cylinder', defaultParams: { radius: 0.35, height: 0.9 }, curved: 'cylinder',
    build(p) { return buildRoundSolid(Math.max(0.04, p.radius), Math.max(0.04, p.radius), Math.max(0.04, p.height)); }
  },
  cone: {
    label: 'Cone / Frustum', defaultParams: { radius: 0.35, top_radius: 0, height: 0.8 }, lockedParams: ['top_radius'], curved: 'cone',
    build(p) { return buildRoundSolid(Math.max(0.04, p.radius), Math.max(0, p.top_radius), Math.max(0.04, p.height)); }
  }
};

function getSymbolValue(sym) { return State.symbols[sym] ? State.symbols[sym].value : 1.0; }
function getSymbolRefCount(sym) {
  let c = 0;
  Object.values(State.blocks).forEach(b => Object.values(b.params).forEach(s => { if (s === sym) c++; }));
  return c;
}
function blockUsesSymbol(blockId, symName) {
  if (!symName || !State.blocks[blockId]) return false;
  return Object.values(State.blocks[blockId].params).includes(symName);
}
function getChildBlocks(parentId) {
  return Object.values(State.blocks).filter(b => b.parentId === parentId);
}
function cleanupUnusedSymbols() {
  Object.keys(State.symbols).forEach(s => { if (getSymbolRefCount(s) === 0) delete State.symbols[s]; });
}
function getLocalRotMat(rel) {
  if (rel.twirl && rel.twirl.enabled) {
    const rad = (rel.twirl.angle || 0) * Math.PI / 180;
    if (rel.twirl.axis === 'X') return Mat4.rotX(rad);
    if (rel.twirl.axis === 'Z') return Mat4.rotZ(rad);
    return Mat4.rotY(rad);
  }
  return Mat4.identity();
}
function getRotatedBBox(verts, rotMat) {
  let minX=Infinity, maxX=-Infinity, minY=Infinity, maxY=-Infinity, minZ=Infinity, maxZ=-Infinity;
  for (const v of verts) {
    const p = Mat4.transformPoint(rotMat, v);
    if (p[0]<minX) minX=p[0]; if (p[0]>maxX) maxX=p[0];
    if (p[1]<minY) minY=p[1]; if (p[1]>maxY) maxY=p[1];
    if (p[2]<minZ) minZ=p[2]; if (p[2]>maxZ) maxZ=p[2];
  }
  return { minX, maxX, minY, maxY, minZ, maxZ };
}
function boundVal(bbox, axis, which) {
  const mn = bbox['min'+axis], mx = bbox['max'+axis];
  return which === 'MIN' ? mn : (which === 'MAX' ? mx : 0.5*(mn+mx));
}

const SolvedBlocks = {};
function solveModelHierarchy() {
  Object.keys(SolvedBlocks).forEach(k => delete SolvedBlocks[k]);
  function visit(blockId, parentMat, parentBBox, parentVisible) {
    const blk = State.blocks[blockId];
    if (!blk) return;
    const tmpl = BlockTemplates[blk.type] || BlockTemplates.box;
    const pVals = {};
    Object.entries(blk.params).forEach(([k, s]) => pVals[k] = getSymbolValue(s));
    const localGeom = tmpl.build(pVals);
    const rotMat = getLocalRotMat(blk.relation);
    const rotBBox = getRotatedBBox(localGeom.vertices, rotMat);

    let tx = 0, ty = 0, tz = 0;
    if (blk.parentId && parentBBox) {
      const r = blk.relation;
      tx = r.tx.constrained ? boundVal(parentBBox,'X',r.tx.parentBound) - boundVal(rotBBox,'X',r.tx.blockBound) : (r.tx.value || 0);
      ty = r.ty.constrained ? boundVal(parentBBox,'Y',r.ty.parentBound) - boundVal(rotBBox,'Y',r.ty.blockBound) : (r.ty.value || 0);
      tz = r.tz.constrained ? boundVal(parentBBox,'Z',r.tz.parentBound) - boundVal(rotBBox,'Z',r.tz.blockBound) : (r.tz.value || 0);
    }

    const worldMat = parentMat ? Mat4.multiply(parentMat, Mat4.multiply(Mat4.translate(tx,ty,tz), rotMat)) : Mat4.identity();
    const worldVerts = localGeom.vertices.map(v => Mat4.transformPoint(worldMat, v));
    const effectiveVisible = parentVisible && blk.visible !== false;

    SolvedBlocks[blockId] = { block: blk, localGeom, worldMat, worldVerts, visible: effectiveVisible };
    getChildBlocks(blockId).forEach(ch => visit(ch.id, worldMat, localGeom.bbox, effectiveVisible));
  }
  visit('ground_plane', Mat4.identity(), null, true);
}

