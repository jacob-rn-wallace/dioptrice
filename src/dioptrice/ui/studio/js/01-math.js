/* ============================================================================
   1. PURE-JS 3D LINEAR ALGEBRA (Vec3 & Column-Major 4x4 Matrices)
   ============================================================================ */
const Vec3 = {
  add: (a, b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]],
  sub: (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]],
  scale: (a, s) => [a[0]*s, a[1]*s, a[2]*s],
  dot: (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2],
  cross: (a, b) => [
    a[1]*b[2] - a[2]*b[1],
    a[2]*b[0] - a[0]*b[2],
    a[0]*b[1] - a[1]*b[0]
  ],
  norm: (a) => {
    const l = Math.hypot(a[0], a[1], a[2]) || 1;
    return [a[0]/l, a[1]/l, a[2]/l];
  }
};

const Mat4 = {
  identity: () => [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
  multiply: (a, b) => {
    const o = new Array(16);
    for (let c = 0; c < 4; c++) {
      const b0=b[c*4], b1=b[c*4+1], b2=b[c*4+2], b3=b[c*4+3];
      o[c*4]   = a[0]*b0 + a[4]*b1 + a[8]*b2  + a[12]*b3;
      o[c*4+1] = a[1]*b0 + a[5]*b1 + a[9]*b2  + a[13]*b3;
      o[c*4+2] = a[2]*b0 + a[6]*b1 + a[10]*b2 + a[14]*b3;
      o[c*4+3] = a[3]*b0 + a[7]*b1 + a[11]*b2 + a[15]*b3;
    }
    return o;
  },
  translate: (x, y, z) => [1,0,0,0, 0,1,0,0, 0,0,1,0, x,y,z,1],
  rotX: (r) => { const c=Math.cos(r), s=Math.sin(r); return [1,0,0,0, 0,c,s,0, 0,-s,c,0, 0,0,0,1]; },
  rotY: (r) => { const c=Math.cos(r), s=Math.sin(r); return [c,0,-s,0, 0,1,0,0, s,0,c,0, 0,0,0,1]; },
  rotZ: (r) => { const c=Math.cos(r), s=Math.sin(r); return [c,s,0,0, -s,c,0,0, 0,0,1,0, 0,0,0,1]; },
  fromEulerYXZ: (rxDeg, ryDeg, rzDeg) => {
    const d = Math.PI / 180;
    return Mat4.multiply(Mat4.multiply(Mat4.rotY(ryDeg*d), Mat4.rotX(rxDeg*d)), Mat4.rotZ(rzDeg*d));
  },
  transformPoint: (m, p) => [
    m[0]*p[0] + m[4]*p[1] + m[8]*p[2]  + m[12],
    m[1]*p[0] + m[5]*p[1] + m[9]*p[2]  + m[13],
    m[2]*p[0] + m[6]*p[1] + m[10]*p[2] + m[14]
  ],
  transformDir: (m, v) => [
    m[0]*v[0] + m[4]*v[1] + m[8]*v[2],
    m[1]*v[0] + m[5]*v[1] + m[9]*v[2],
    m[2]*v[0] + m[6]*v[1] + m[10]*v[2]
  ],
  lookAt: (eye, target, up) => {
    const z = Vec3.norm(Vec3.sub(eye, target));
    const x = Vec3.norm(Vec3.cross(up, z));
    const y = Vec3.cross(z, x);
    return [
      x[0], y[0], z[0], 0,
      x[1], y[1], z[1], 0,
      x[2], y[2], z[2], 0,
      -Vec3.dot(x, eye), -Vec3.dot(y, eye), -Vec3.dot(z, eye), 1
    ];
  },
  invertRigid: (m) => {
    const r00=m[0], r01=m[4], r02=m[8], r10=m[1], r11=m[5], r12=m[9], r20=m[2], r21=m[6], r22=m[10];
    const tx=m[12], ty=m[13], tz=m[14];
    return [
      r00, r01, r02, 0, r10, r11, r12, 0, r20, r21, r22, 0,
      -(r00*tx+r10*ty+r20*tz), -(r01*tx+r11*ty+r21*tz), -(r02*tx+r12*ty+r22*tz), 1
    ];
  }
};

