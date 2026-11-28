"""Reference objects: known-geometry features (planar plates or 3D points, with a source tag and a size) that give each photograph its pose and focal length and fix the metric scale. Origin: the research scripts ald_screws_pose.py (planar homography, focal length from orthogonality, full coplanar fit) and the K1/PnP code in bundle.py. NEW: 3D reference points by perspective-n-point with the intrinsics free; rigid groups (a part that moves relative to the body is its own group with its own pose).

STATUS: skeleton only (nothing implemented yet).
"""
