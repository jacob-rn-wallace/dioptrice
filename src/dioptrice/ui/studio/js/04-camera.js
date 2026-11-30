/* ============================================================================
   4. CAMERA PROJECTION & THESIS EQUATION 5.4 PER-EDGE REPROJECTION ERROR
   ============================================================================ */
function getCameraWorldMatrix(cam) {
  const e = cam.ext;
  return Mat4.multiply(Mat4.translate(e.X, e.Y, e.Z), Mat4.fromEulerYXZ(e.RX, e.RY, e.RZ));
}
function getCameraViewMatrix(cam) {
  return Mat4.invertRigid(getCameraWorldMatrix(cam));
}

function projectPointToCamera(cam, worldPt, applyDist = false) {
  const c = Mat4.transformPoint(getCameraViewMatrix(cam), worldPt);
  if (c[2] >= -0.15) return null;
  const f = cam.intr.f || 780, a = cam.intr.a || 1.0;
  let u = cam.intr.u0 + (c[0] / (-c[2])) * f;
  let v = cam.intr.v0 - (c[1] / (-c[2])) * (f * a);
  if (applyDist && (cam.intr.k1 || cam.intr.k2)) {
    const dx = (u - cam.intr.cx) / 768, dy = (v - cam.intr.cy) / 768;
    const r2 = dx*dx + dy*dy;
    const fac = 1 + cam.intr.k1 * r2 + cam.intr.k2 * r2 * r2;
    u = cam.intr.cx + (u - cam.intr.cx) * fac;
    v = cam.intr.cy + (v - cam.intr.cy) * fac;
  }
  return [u, v, -c[2]];
}

// Exact Thesis Equation 5.4:
// m = R * (v x (d - t)), predicted line: m_x*x + m_y*y - m_z*f = 0
// Err = (l/3)*(h1^2 + h1*h2 + h2^2), RMS = sqrt((h1^2 + h1*h2 + h2^2)/3)
function computeEdgeError(cam, feat) {
  if (!feat || !feat.corr) return null;
  const sb = SolvedBlocks[feat.corr.blockId];
  if (!sb) return null;
  const edge = sb.localGeom.edges[feat.corr.edgeIndex];
  if (!edge) return null;
  const P = sb.worldVerts[edge[0]], Q = sb.worldVerts[edge[1]];
  const vm = getCameraViewMatrix(cam);
  const pC = Mat4.transformPoint(vm, P);
  const qC = Mat4.transformPoint(vm, Q);
  const v = Vec3.sub(qC, pC);
  const m = Vec3.cross(v, pC); // equivalent to R * (v_w x (d_w - t))

  const f = cam.intr.f || 780, a = cam.intr.a || 1.0;
  const u0 = cam.intr.u0, v0 = cam.intr.v0;
  const x1 = feat.x1 - u0, y1 = -(feat.y1 - v0) / a;
  const x2 = feat.x2 - u0, y2 = -(feat.y2 - v0) / a;
  const den = Math.hypot(m[0], m[1]) || 1e-9;
  const h1 = (m[0]*x1 + m[1]*y1 - m[2]*f) / den;
  const h2 = (m[0]*x2 + m[1]*y2 - m[2]*f) / den;
  const l = Math.hypot(x2 - x1, y2 - y1);
  const quad = Math.max(0, h1*h1 + h1*h2 + h2*h2);
  const err = (l / 3) * quad;
  const rms = Math.sqrt(quad / 3);
  // Exact 2-residual decomposition: r1^2 + r2^2 = (l/3)(h1^2 + h1*h2 + h2^2)
  const r1 = Math.sqrt(Math.max(1, l) / 4) * (h1 + h2);
  const r2 = Math.sqrt(Math.max(1, l) / 12) * (h1 - h2);
  return { h1, h2, err, rms, r1, r2 };
}

function getHeatmapColor(rms) {
  if (rms < 0.5) return '#10b981';
  if (rms <= 2.0) return '#f59e0b';
  return '#f43f5e';
}

function getErrorClass(rms) {
  if (rms < 0.5) return 'good';
  if (rms <= 2.0) return 'warn';
  return 'bad';
}

function computeCameraStats(cam) {
  const feats = cam.features || [];
  let sumSq = 0, linked = 0;
  feats.forEach(f => {
    const e = computeEdgeError(cam, f);
    if (e) { sumSq += e.rms * e.rms; linked++; }
  });
  return { total: feats.length, linked, rms: linked > 0 ? Math.sqrt(sumSq / linked) : 0 };
}

function computeGlobalStats() {
  solveModelHierarchy();
  let sumSq = 0, links = 0;
  State.cameras.forEach(cam => {
    (cam.features || []).forEach(f => {
      const e = computeEdgeError(cam, f);
      if (e) { sumSq += e.rms * e.rms; links++; }
    });
  });
  return { rms: links > 0 ? Math.sqrt(sumSq / links) : 0, links };
}

