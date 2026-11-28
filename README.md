<p align="center">
  <a href="assets/dioptrice_wordmark_construction_swing.svg#gh-light-mode-only"><img alt="Dioptrice" src="assets/dioptrice_wordmark_construction_swing.svg" width="880"></a><a href="assets/dioptrice_wordmark_construction_swing_dark.svg#gh-dark-mode-only"><img alt="Dioptrice" src="assets/dioptrice_wordmark_construction_swing_dark.svg" width="880"></a>
</p>

Measure objects you cannot touch. Given many ordinary photographs of an object, a few features of known size, and a rough description of its shape as primitives (boxes, cylinders, ...) joined by relations, Dioptrice solves the cameras and the object's unknown dimensions together, and reports each size with an honest error bar and a set of independent checks.

Status: **alpha (2026-11-28)**: core library (`marks`, `refobj`, `model`, `bundle`, `checks`, `coverage`, `dedupe`, `marker`, `cli`) and the synthetic box-and-cylinder example (`examples/box_and_cylinder.py`) are implemented and tested on synthetic scenes; validation against real hardware measurements is pending.

Origin: the method was developed on the ESA ExoMars Rosalind Franklin rover in a private research repository, where it produced measurements checked against known sizes (a 58.0 mm screw triangle recovered to 57.9 / 58.1 / 56.2 mm, a 150 mm lens baseline to 149.3 mm). Its design follows Debevec, Taylor and Malik's Facade system (SIGGRAPH 1996; Debevec's PhD thesis, UC Berkeley 1996) with an addition: an external reference object that gives metric scale to uncalibrated photographs.

Design: `docs/DESIGN.md`; name and wordmark: `docs/dioptrice_project_naming_rationale.md`, `assets/dioptrice_construction_notes.md`; reference list: `refs/README.md`. The repository holds code, tests and synthetic examples only, never third-party photographs, meshes, datasheets or papers.

Licence: Apache-2.0 (see `LICENSE` and `NOTICE`).
