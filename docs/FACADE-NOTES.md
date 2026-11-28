# Notes on the Facade thesis (Debevec, PhD thesis, UC Berkeley 1996; page numbers are the thesis's own)
Fetch the PDF into refs/ (see refs/README.md); the SIGGRAPH paper is Debevec, Taylor and Malik 1996. READ SO FAR (2026-11-28): the contents page and 5.3.7 to 5.4.3 (pages 67 to 70). NOT READ YET: 5.2 (representation, pages 47 to 54), the rest of 5.4.3 (the two initial-estimate procedures, from page 70), 4.6 (uncalibrated images, page 39), chapters 6 and 7 (rendering and stereo: not needed).

## What 5.4 says (pages 67 to 70)
- The reconstruction optimises over the parameters of the model AND the camera positions so that the model conforms to the observed edges.
- Objective O = sum of Err_i, one term per marked edge; Err_i is the disparity between the projected model edge and the edge the user marked (from reference [47]).
- A model line is <v, d> (direction and a point); with camera <R_j, t_j> the plane normal is m = R_j (v x (d - t_j)) (eq. 5.3); the image line is m_x x + m_y y - m_z f = 0 for focal length f.
- Err_i is the integral over the observed segment of the squared distance h(s) to the predicted line: (l/3)(h1^2 + h1 h2 + h2^2) = m^T (A^T B A) m (eq. 5.4), A the homogeneous endpoint matrix, B a 2 x 2 matrix scaled by 1/(m_x^2 + m_y^2) (the extraction garbled it: verify on the page).
- Minimisation by a Newton-Raphson variant with symbolic gradient and Hessian; rotations (camera and internal to the model) are reparameterised locally to R^3 at the start of each iteration (reference [46]).
- Initial estimate: two procedures in sequence, rotations first, then translations and model parameters, so that the user supplies NO initial estimates (details on page 70 onward: read).
- Hierarchy and parameter reduction (5.2.1 to 5.2.5): nodes are blocks, links are relations; the Campanile needs 33 parameters as constrained blocks against 2,896 as independent edges (SIGGRAPH 99 course slides).

## Differences to keep in mind
Facade has no external metric reference (a model is up to scale; its calibrated cameras come from separate calibration, chapter 4); Dioptrice anchors scale with reference features and uses points as well as edges, and adds state tracking, duplicate detection and held-out checks.
