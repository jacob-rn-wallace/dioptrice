# Design

## Data flow
photographs -> (duplicate detection, coverage) -> marker tool -> mark files -> bundle (references + model) -> solved cameras and parameters + standard deviations + independent checks -> report.

## Objects
- **Reference object**: named features with 3D coordinates in an object frame and a source tag (stated, derived, measured) and a size or tolerance. Planar plates and 3D point sets; each belongs to a rigid group. Known sizes that are held out as checks are marked as such.
- **Rigid group**: a set of features that move together; a photograph shows each group in its own pose (the body, a head that turns, an arm). Start with one group.
- **Model**: primitives (box, cylinder, cone, sphere) with symbolic sizes, relations (attach face to face, equal sizes, coaxial, point on face), instances sharing the sizes with their own placements. Named features are generated automatically; marker features, labels and a schematic come from the model.
- **Mark file**: one JSON per photograph per feature set; points and edge segments; three states per feature (never opened, opened and undecided, decided not visible) as in the original research tools.
- **Camera**: rotation, translation, focal length, principal point (offset, with a prior: crops move it), distortion later.

## Solve
Robust nonlinear least squares over model parameters, instance placements and all cameras; residuals are marked points (reprojection) and marked segments (Facade edge error); priors keep weak photographs sane; staged (points/references only, then cameras with tight priors, then everything); bounds on focal length; sparse Jacobian; covariance from the Gauss-Newton Hessian (statistical part only; report it as such). Initial estimates: references first (plane pose or PnP), then other photographs from already-solved features (original research bundle), Facade's two-step estimate for model-only photographs.

## Reports
Per quantity: value, sd, tier (stated / derived / inferred / unknown as in the research repository), which photographs support it; independent checks with the number of sigmas; per-photograph residuals and the worst observations; what is NOT determined.

## Worked examples planned
1. Synthetic box-and-cylinder object with a known-size reference plate (the test of record).
2. HERO-1 pilot (Heathkit ET-18 robot): the body as one rigid group, 4 to 6 parts of documented size as reference features, about 15 photographs, one published overall dimension kept out of the fit as the independent check; the head and arm as separate groups later. Sizes come from the manual and datasheets (to be supplied by the project owner; do not guess them).

## Prior-art and patent review
Two US patents found during initial literature searches were reviewed before implementing `model.py` and `bundle.py`:
- **US 7,193,633 B1** (filed 2000-04-27, granted 2007-03-20): expired for nonpayment of maintenance fees (and past its 20-year term). Its claims cover interactive direct-manipulation 3D primitive dragging superimposed on images with continuous virtual-camera updates and surface texture extraction, which Dioptrice does not perform.
- **US 9,734,638 B2** (filed 2014-02-11, granted 2017-08-15): expired for nonpayment of maintenance fees. Its claims are directed to interactive cross-sectional profile sweeping and edge snapping from a single 2D photograph or drawing, whereas Dioptrice uses declarative primitive models, manual multi-view point/edge marks, and multi-photo metric bundle adjustment.
