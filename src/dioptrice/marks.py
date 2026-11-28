"""Mark files (one JSON per photograph per feature set: points {id: {x, y, visible, pending}}, edges {id: {points: [...]}}), their three-state semantics (never opened / opened-undecided / decided not visible) and the loaders. Origin: the JSON schema used by tools/*_marker and the loading code repeated in coverage.py, bundle.py, cam_measure.py.

STATUS: skeleton only (nothing implemented yet).
"""
