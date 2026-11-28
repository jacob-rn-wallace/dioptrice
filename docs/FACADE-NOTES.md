# Notes on the Facade thesis (Debevec, PhD thesis, UC Berkeley 1996; page numbers are the thesis's own)
Fetch the PDF into `refs/` (see `refs/README.md`); the SIGGRAPH paper is Debevec, Taylor and Malik 1996. READ SO FAR (2026-11-28): sections 4.6 (pages 39 to 41), 5.2 (pages 47 to 54), and 5.3.7 to 5.4.3 (pages 67 to 72; eq. 5.4 verified visually on page 69). NOT READ YET: chapters 6 and 7 (rendering and stereo: not needed).

## What 4.6 says: working with uncalibrated images (pages 39 to 41)
- Historical/archival photographs lack calibration objects; straight lines in architectural scenes can recover radial distortion (Sec. 4.4; Becker [4]).
- If unit aspect ratio and orthogonal image axes are assumed, the principal point and focal length can be recovered from the vanishing points of three mutually orthogonal sets of parallel lines (constructing the cube corner above the vanishing-point triangle; [51]).
- Historic views that include surviving structures can be calibrated from measurements of the surviving geometry.
- Projective SfM alone [14] only recovers structure up to an arbitrary projective transformation and cannot directly solve radial distortion.
- Including intrinsic parameters and radial distortion directly in the nonlinear optimization is possible, though the thesis flags ill-conditioned or ambiguous solutions when camera intrinsics and scene structure are both unconstrained, and notes its initial-estimate procedure assumes calibrated cameras (hence Dioptrice's external metric reference features and focal/principal-point priors).

## What 5.2 says: model representation (pages 47 to 54)
- **Parameter reduction (5.2.1, pp. 47 to 48):** Represent the scene as a constrained hierarchy of parametric polyhedral primitives (*blocks*) rather than point clouds or independent edges; this reduces the Campanile from 2,896 independent edge parameters (or 240 unconstrained block parameters) to 33 free parameters (5.2.6, p. 54).
- **Blocks (5.2.2, pp. 48 to 49):** Each block has scalar size/shape parameters; every vertex coordinate and its axis-aligned bounding box extents (`MIN_x`, `MAX_x`, etc.) are linear combinations of the block's parameters in the block's local frame (e.g., wedge block, Fig. 5.3, p. 49). Block classes specify parameters, vertex/bounding-box coefficients, and vertex/edge/face connectivity.
- **Relations / hierarchy (5.2.3, pp. 51 to 52):** Blocks form a tree (`ground_plane` at root; Fig. 5.5, p. 50) whose links hold relative rigid transforms `(R, t)`. Rotation `R` is constrained to: (1) full 3-DOF, (2) 1-DOF rotation about a coordinate axis, or (3) fixed/zero rotation (0-DOF). Translation `t` is constrained component-wise by aligning bounding-box extents (e.g., `t_y = first_storey.MAX_y - roof.MIN_y`).
- **Symbol references (5.2.4, p. 52, Fig. 5.6, p. 53):** Block dimensions reference named symbolic variables so shared symbols enforce equality/symmetry across blocks or within a block (e.g., square cross-sections, identical pinnacles).
- **World edge positions (5.2.5, pp. 52 to 53):** Walking the tree from root to block gives `P_w(X) = g_1(X) ... g_n(X) P(X)` (eq. 5.1) and `v_w(X) = g_1(X) ... g_n(X) v(X)` (eq. 5.2) in homogeneous coordinates.

## What 5.4 says: reconstruction algorithm (pages 67 to 72)
- **Objective (5.4.1, pp. 67 to 69):** Minimize `O = sum_i Err_i` over model parameters and camera poses.
- A model line is `<v, d>` (direction and point in world coordinates). In Debevec's `-z` forward camera frame with camera center `t_j` and rotation `R_j` (Fig. 5.10(a), p. 68), the plane normal in camera coordinates is `m = R_j (v x (d - t_j))` (eq. 5.3, p. 68), and the image line on `z = -f` is `m_x x + m_y y - m_z f = 0` (p. 69).
- **Verified eq. (5.4) on page 69:** For an observed segment `{(x1, y1), (x2, y2)}` of length `l = sqrt((x1 - x2)^2 + (y1 - y2)^2)` with endpoint-to-line distances `h1, h2`:
  `Err_i = integral_0^l h^2(s) ds = (l / 3) (h1^2 + h1 h2 + h2^2) = m^T (A^T B A) m`,
  where `m = (m_x, m_y, m_z)^T`, `A = [[x1, y1, 1], [x2, y2, 1]]`, and `B = (l / (3 (m_x^2 + m_y^2))) [[1, 0.5], [0.5, 1]]`.
  Note the units/homogenization in eq. (5.4): as printed with `1` in the third column of `A`, `(x1, y1)` and `(x2, y2)` are normalized image-plane coordinates (`x_norm = x / (-f)` so `m_x x_norm + m_y y_norm + m_z = 0`). When `(u, v)` are pixel coordinates relative to principal point `(cx, cy)` in Dioptrice's `+Z` forward convention (`X_cam = R X + t`, camera center `C = -R^T t`, `m = R (v x (d - C))`), the image line is `m_x (u - cx) + m_y (v - cy) + m_z f = 0`, so using `A_px = [[u1 - cx, v1 - cy, f], [u2 - cx, v2 - cy, f]]` evaluates `Err_i` directly in squared pixels (`m^T (A_px^T B A_px) m`), with an equivalent 2-residual least-squares form `r = (sqrt(l) * (h1 + h2) / 2, sqrt(l / 12) * (h1 - h2))`.
- **Minimization (5.4.2, pp. 69 to 70):** Newton-Raphson with symbolic gradient and Hessian; SO(3) rotations (cameras and internal model rotations) are locally reparameterized to R^3 at each iteration ([46]).
- **Two-step initial estimate (5.4.3, pp. 70 to 72):**
  From `m = R_j (v x (d - t_j))`, two constraints hold: `m^T R_j v = 0` (eq. 5.5) and `m^T R_j (d - t_j) = 0` (eq. 5.6). From observed segment endpoints, the measured plane normal is `m_0 = [x1, y1, -f]^T x [x2, y2, -f]^T` (eq. 5.7, p. 71; `[u1 - cx, v1 - cy, f]^T x [u2 - cx, v2 - cy, f]^T` in `+Z` pixel convention).
  1. **Rotations first:** Minimize `O_1 = sum_i (m_0^T R_j v_i)^2` (eq. 5.8, p. 71) over `R_j` using edges of known world orientation `v_i` (e.g., `x_hat, y_hat, z_hat`), independent of model dimensions and camera translations.
  2. **Translations and model parameters:** With `R_j` fixed, minimize `O_2 = sum_i ((m_0^T R_j (P_i(X) - t_j))^2 + (m_0^T R_j (Q_i(X) - t_j))^2)` (eq. 5.9, p. 72) over camera translations `t_j` and model parameters `X` (a linear system when internal block rotations are fixed). Typically converges in fewer than 10 nonlinear iterations afterwards.

## Differences to keep in mind
Facade has no external metric reference (a model is up to scale; its calibrated cameras come from separate calibration, chapter 4); Dioptrice anchors scale with reference features and uses points as well as edges, fits focal length and principal-point offset with priors, and adds state tracking, duplicate detection and held-out checks.
