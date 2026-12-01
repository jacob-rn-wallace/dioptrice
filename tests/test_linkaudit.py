"""Mark identity: wrong links must be found, reported and kept from bending the answer."""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import synthetic  # noqa: E402
import test_round as silo  # noqa: E402
from dioptrice import bundle, linkaudit  # noqa: E402


def _worst(res, truth, syms):
    return max(abs(res.dims[s] - truth[s]) for s in syms)


def test_clean_links_are_left_alone():
    spec, truth, mfs, _ = silo._build(31)
    a = linkaudit.solve_with_audit(spec, mfs)
    assert a.excluded == [] and a.rounds == 0 and not a.warnings
    assert not any(r.flagged for r in a.remaining) and len(a.remaining) >= 40
    assert a.result is a.first_result  # nothing was re-solved
    assert _worst(a.result, truth, spec.free_symbols()) < 2.0


def test_wrong_links_are_caught_the_answer_recovers_and_a_relabelling_is_suggested():
    """3 of 52 straight-edge marks (6 percent) linked to the wrong edge.

    Numbers measured first (before the audit: 2.7 mm worst dimension error, after: 0.6 mm, all three
    caught, none wrongly excluded); the bounds below were set from that run, not in advance.
    """
    spec, truth, mfs, _ = silo._build(31)
    bad_files, wrong = synthetic.mislink_edges(mfs, 3, seed=2)
    assert len(wrong) == 3
    syms = spec.free_symbols()
    before = _worst(bundle.solve_model_bundle(spec, bad_files), truth, syms)
    a = linkaudit.solve_with_audit(spec, bad_files)
    caught = {(x.photo_id, x.edge_id) for x in a.excluded} & set(wrong)
    wrongly = {(x.photo_id, x.edge_id) for x in a.excluded} - set(wrong)
    after = _worst(a.result, truth, syms)
    assert before > 1.5 * after and after < 1.5, (before, after)
    assert len(caught) >= 2 and len(wrongly) <= 1, (caught, wrongly)
    assert not a.warnings
    # at least one flagged mark is told which edge it actually fits
    right = [x for x in a.excluded if (x.photo_id, x.edge_id) in wrong and x.fits_instead == wrong[(x.photo_id, x.edge_id)]]
    assert right, [(x.edge_id, x.fits_instead) for x in a.excluded]


def test_when_many_links_are_wrong_the_audit_says_the_fit_cannot_be_trusted():
    spec, truth, mfs, _ = silo._build(31)
    bad_files, wrong = synthetic.mislink_edges(mfs, 14, seed=5)  # about a quarter of the links
    a = linkaudit.solve_with_audit(spec, bad_files)
    assert any("cannot be trusted" in w for w in a.warnings), a.warnings
    assert len(a.excluded) <= int(0.15 * 52) + 1  # never strips more than the budget


def test_wrong_links_no_longer_break_the_from_scratch_initial_estimate():
    """5 of 52 links wrong, plain solve, no audit, nothing but the library's own camera estimate.

    Before the rotation estimate was made robust (truncated cost, inlier refit) this ended with a worst
    dimension error of 75 mm; measured now: 1.2 mm. The bound is 5 mm.
    """
    spec, truth, mfs, _ = silo._build(31)
    bad_files, wrong = synthetic.mislink_edges(mfs, 5, seed=9)
    assert len(wrong) == 5
    res = bundle.solve_model_bundle(spec, bad_files)
    assert _worst(res, truth, spec.free_symbols()) < 5.0
    # the fit is visibly bad (the wrong marks do not fit), so nobody can mistake it for a good one
    assert res.edge_rms_px2000 > 20.0


def test_every_wrong_link_is_caught_from_scratch():
    """4 wrong links: measured 4/4 caught, no good mark dropped, worst error 4.1 -> 0.4 mm."""
    spec, truth, mfs, _ = silo._build(31)
    bad_files, wrong = synthetic.mislink_edges(mfs, 4, seed=3)
    a = linkaudit.solve_with_audit(spec, bad_files)
    ex = {(x.photo_id, x.edge_id) for x in a.excluded}
    assert set(wrong) <= ex and len(ex - set(wrong)) <= 1, (ex, wrong)
    assert _worst(a.result, truth, spec.free_symbols()) < 1.5
