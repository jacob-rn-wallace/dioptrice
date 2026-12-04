# Design

## Data flow
photographs -> (duplicate detection, coverage) -> marker tool -> mark files -> bundle (references + model) -> solved cameras and parameters + standard deviations + independent checks -> report.

## Objects
- **Reference object**: named features with 3D coordinates in an object frame and a source tag (stated, derived, measured) and a size or tolerance. Planar plates and 3D point sets; each belongs to a rigid group. Known sizes that are held out as checks are marked as such.
- **Rigid group**: a set of features that move together; a photograph shows each group in its own pose (the body, a head that turns, an arm). Start with one group.
- **Model**: primitives with symbolic sizes (box, cylinder, wedge, pyramid, bay, dome; cone and full sphere later). Two relations: `attach` (face to face) and `place`, Facade's bounding-box relation (per axis, MIN, CTR or MAX of the child equals MIN, CTR or MAX of the parent, plus an optional offset that may be a free symbol). Shared symbols equate sizes. Instances share the sizes with their own placements. Named features are generated automatically; marker features, labels and a schematic come from the model.
- **Dome**: a half sphere with one size (its radius). It has no edges, because a real dome shows none: it is observed through its horizon (limb), the outline where the surface curves out of view. The user clicks several points (5 or more advised) along that outline; each click contributes the angular distance between its viewing ray and the cone of rays tangent to the sphere, converted to pixels. A horizon is stored in a mark file as an edge-kind entry with 3 or more points whose id is `<INSTANCE>_<PRIMITIVE>_limb`; unlike straight edges its points are not line-fitted. Only the curved part counts: clicks that touch the sphere below the base plane (the flat rim or the ground) are flagged in the solver warnings. One photograph constrains a dome only to a cone, so radius and position need several views.
- **Mark file**: one JSON per photograph per feature set; points and edge segments; three states per feature (never opened, opened and undecided, decided not visible) as in the original research tools.
- **Camera**: rotation, translation, focal length, principal point (offset, with a prior: crops move it), optional per-camera radial distortion `k1`, `k2` (`--distortion none|k1|k1k2`, default `none`; zero-centred prior `--distortion-prior`; reported with a standard deviation and flagged when poorly determined or resting on fewer than `--distortion-min-marks` marks; `--distortion-share camera` shares one k across photographs whose mark files carry the same `camera` value; `distortion_straightness` (library option, off by default) adds straightness residuals for edges clicked three or more times; it lowered the reported k sd without improving k in synthetic tests).

## Solve
Robust nonlinear least squares over model parameters, instance placements and all cameras; residuals are marked points (reprojection) and marked segments (Facade edge error); priors keep weak photographs sane; staged (points/references only, then cameras with tight priors, then everything); bounds on focal length; sparse Jacobian; covariance from the Gauss-Newton Hessian (statistical part only; report it as such). Initial estimates: references first (plane pose or PnP), then other photographs from already-solved features (original research bundle), Facade's two-step estimate for model-only photographs.

## Reports
Per quantity: value, sd, tier (stated / derived / inferred / unknown as in the research repository), which photographs support it; independent checks with the number of sigmas; per-photograph residuals and the worst observations; what is NOT determined.

## Worked examples
1. Synthetic box-and-cylinder object with a known-size reference plate (the test of record).

## Prior-art and patent review
Two US patents found during initial literature searches were reviewed before implementing `model.py` and `bundle.py`:
- **US 7,193,633 B1** (filed 2000-04-27, granted 2007-03-20): expired for nonpayment of maintenance fees (and past its 20-year term). Its claims cover interactive direct-manipulation 3D primitive dragging superimposed on images with continuous virtual-camera updates and surface texture extraction, which Dioptrice does not perform.
- **US 9,734,638 B2** (filed 2014-02-11, granted 2017-08-15): expired for nonpayment of maintenance fees. Its claims are directed to interactive cross-sectional profile sweeping and edge snapping from a single 2D photograph or drawing, whereas Dioptrice uses declarative primitive models, manual multi-view point/edge marks, and multi-photo metric bundle adjustment.

## Studio project files
The Dioptrice Studio (`dioptrice ui`, then `/studio/`) saves projects as `.facade` JSON: symbols, blocks, cameras with their marked edges and horizons, and the photograph sizes. The same files can be used without a browser: `dioptrice facade solve project.facade -o solved.facade` solves the project with the Python solver (value, standard deviation and status for every dimension, solved cameras including focal length) and writes the solved values back; `dioptrice facade export project.facade DIR` writes `model.json` and mark files for the library's own tools. Lengths are rescaled internally to the working range of the solver and scaled back. Radial distortion is solved only when asked for. Twirl, free rotations and per-camera locks are not supported by the Python solver and are reported, not ignored silently.

## Marker feature sets: outlines and feature types
A feature entry is `[id, group, label, schematic, type?]`. `schematic` is `[x, y]` (a dot) or `[x0, y0, x1, y1]` (a short segment). `type` is `"edge"` (click two or more points, Enter) or `"point"`; without it, an id containing `_E` or `_e` is treated as an edge (legacy fallback). An optional top-level `outlines` list, `{name, points: [feature ids], closed}`, draws polylines under the dots in the reference schematic (the outline holding the current feature is highlighted; a segment turns green when both ends are placed). Outlines are display only and do not change saved marks.
