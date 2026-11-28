"""Model-based bundle adjustment: unknowns are the model parameters, the instance placements and every camera (rotation, translation, focal length, principal point with priors); observations are marked points AND marked edge segments (Facade objective, thesis 5.4.1); staged solve with priors, bounds, robust loss, sparse Jacobian; two-step automatic initial estimate (thesis 5.4.3); covariance. Origin: original research bundle.py (points only, works) and the Facade objective (NEW).

STATUS: skeleton only (nothing implemented yet).
"""
