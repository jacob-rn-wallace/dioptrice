/* ============================================================================
   9B. MODERN GEOMETRY & PROJECT EXPORT (glTF 2.0, OBJ, VRML 2.0, .facade)
   ============================================================================ */
function downloadTextFile(filename, content, mime = 'text/plain') {
  const blob = new Blob([content], { type: mime });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
}

function exportOBJ() {
  solveModelHierarchy();
  const lines = ['# Wavefront OBJ exported from Dioptrice Studio', ''];
  let vOff = 1;
  Object.values(SolvedBlocks).forEach(e => {
    if (!e.visible || e.block.type === 'ground_plane') return;
    lines.push(`o ${e.block.name}`);
    e.worldVerts.forEach(v => lines.push(`v ${v[0].toFixed(5)} ${v[1].toFixed(5)} ${v[2].toFixed(5)}`));
    e.localGeom.faces.forEach(f => lines.push(`f ${f[0] + vOff} ${f[1] + vOff} ${f[2] + vOff}`));
    vOff += e.worldVerts.length;
  });
  downloadTextFile('facade_2026_model.obj', lines.join('\n'), 'text/plain');
  showToast('Exported Wavefront OBJ (facade_2026_model.obj)');
}

function exportVRML() {
  solveModelHierarchy();
  const lines = ['#VRML V2.0 utf8', '# Exported from Dioptrice Studio', ''];
  Object.values(SolvedBlocks).forEach(e => {
    if (!e.visible || e.block.type === 'ground_plane') return;
    lines.push(`DEF ${e.block.name} Shape { appearance Appearance { material Material { diffuseColor 0.65 0.68 0.72 } } geometry IndexedFaceSet { solid FALSE coord Coordinate { point [`);
    lines.push(e.worldVerts.map(v => `  ${v[0].toFixed(5)} ${v[1].toFixed(5)} ${v[2].toFixed(5)}`).join(',\n'));
    lines.push('] } coordIndex [');
    lines.push(e.localGeom.faces.map(f => `  ${f[0]}, ${f[1]}, ${f[2]}, -1`).join('\n'));
    lines.push('] } }\n');
  });
  downloadTextFile('facade_2026_model.wrl', lines.join('\n'), 'model/vrml');
  showToast('Exported VRML 2.0 (facade_2026_model.wrl)');
}

function exportGLTF() {
  solveModelHierarchy();
  const pos = [], idx = [];
  let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  let vOff = 0;
  Object.values(SolvedBlocks).forEach(e => {
    if (!e.visible || e.block.type === 'ground_plane') return;
    e.worldVerts.forEach(v => {
      pos.push(v[0], v[1], v[2]);
      if (v[0] < minX) minX = v[0]; if (v[0] > maxX) maxX = v[0];
      if (v[1] < minY) minY = v[1]; if (v[1] > maxY) maxY = v[1];
      if (v[2] < minZ) minZ = v[2]; if (v[2] > maxZ) maxZ = v[2];
    });
    e.localGeom.faces.forEach(f => idx.push(f[0] + vOff, f[1] + vOff, f[2] + vOff));
    vOff += e.worldVerts.length;
  });
  const posF32 = new Float32Array(pos);
  const idxU16 = new Uint16Array(idx);
  const totalBytes = posF32.byteLength + idxU16.byteLength;
  const bin = new Uint8Array(totalBytes);
  bin.set(new Uint8Array(posF32.buffer), 0);
  bin.set(new Uint8Array(idxU16.buffer), posF32.byteLength);
  let b64 = '';
  for (let i = 0; i < bin.length; i++) b64 += String.fromCharCode(bin[i]);
  const gltf = {
    asset: { version: '2.0', generator: 'Dioptrice Studio' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0, name: 'DioptriceModel' }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, indices: 1 }] }],
    buffers: [{ uri: 'data:application/octet-stream;base64,' + btoa(b64), byteLength: totalBytes }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: posF32.byteLength, target: 34962 },
      { buffer: 0, byteOffset: posF32.byteLength, byteLength: idxU16.byteLength, target: 34963 }
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: pos.length / 3, type: 'VEC3', min: [minX, minY, minZ], max: [maxX, maxY, maxZ] },
      { bufferView: 1, componentType: 5123, count: idx.length, type: 'SCALAR' }
    ]
  };
  downloadTextFile('facade_2026_model.gltf', JSON.stringify(gltf, null, 2), 'model/gltf+json');
  showToast('Exported glTF 2.0 (facade_2026_model.gltf)');
}

function buildFacadeProject() {
  return {
    format: 'FacadeProject-2026',
    savedAt: new Date().toISOString(),
    symbols: State.symbols,
    blocks: State.blocks,
    cameras: State.cameras.map(c => {
      const e = getPhotoEntry(c);   // photograph size, needed by the Python tools
      return {
        id: c.id, width: e.width, height: e.height, ext: c.ext, defaultExt: c.defaultExt, locks: c.locks, intr: c.intr,
        features: c.features || [], points: c.points || [], limbs: c.limbs || []
      };
    })
  };
}

function saveFacadeProject() {
  downloadTextFile('project.facade', JSON.stringify(buildFacadeProject(), null, 2), 'application/json');
  showToast('Saved project.facade');
}

