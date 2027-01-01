# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The standing test suite for the grouped-einsum interpreter ``contractions.contract``.

The interpreter is a single implementation serving every grouped contraction in the library, so its
suite carries the weight the per-function oracles used to. Independent lines of evidence:

1. **The definitional loop oracle** (`TestVocabularyOracle`): a grouped contraction MEANS "the
   single-axis contraction mapped over every group index tuple (summing groups absent from the
   output)". The oracle executes that definition directly -- slice every operand, einsum the
   lowercase-only subscript, accumulate -- sharing no mechanism with the interpreter (which solves
   ndim equations and expands letters). It runs over the FULL VOCABULARY: every subscript literal
   AST-scanned from the library source (self-maintaining -- a new call site is covered the moment
   it is written) plus the frozen historical table below.
2. **The frozen identifiability contract** (`TestSupplementContract`): for every vocabulary string,
   whether ``contract`` demands a ``len_<G>`` supplement -- pinned as DATA. Seeded 2026-07-17 from
   the hand analysis encoded in the (since deleted) named contractions' n_probe/n_frame signatures,
   which the rank solve was verified to reproduce exactly. Guards the solver and the co-travel
   merge against silently accepting an underdetermined string (the silent-reinterpretation class).
3. **Call-site consistency** (`TestCallSiteConsistency`): every literal ``contract(...)`` call site
   in the library supplies a sufficient supplement set for its string, checked from an AST scan --
   a future call site with a missing/typo'd ``len_*`` fails here before it ever runs.
4. **Split invariance** (`TestSplitInvariance`): for co-traveling group runs the split is
   unobservable -- all valid ``len_*`` splits (and no supplement at all) must give the IDENTICAL
   expanded einsum, hence bitwise-equal results.
5. Generic strings beyond the library, and the error contract.
6. **The strings ``jet_contract`` derives** (`TestJetContractDerivedStrings`): ``jet_contract`` hands
   ``contract`` its literal with the jet group ``P`` deleted from the operands it takes one coefficient at
   a time. Every string it hands over, for every literal, is a valid grouped string, comes with the length
   of every group it names, and gives the definition's value.

(Sharding -- every sub-axis of every group free -- is compiled evidence and lives in
``test_contractions_sharding.py``. jax/jit dispatch is in ``test_dispatch.py``. The consumer-level
ground truths -- dense ``np.einsum`` references that never touch the interpreter -- are the
library-wide anchor; see ``docs/contributor/testing_strategy.md``.)

Numpy-only, per the house convention, but for one test that a refusal of sizes is raised at trace time under
``jit`` (`TestExactSizes`, the exact sizes and the mark ``~``).
"""
import ast
import itertools
import os
import pathlib
import re
import sys
import unittest
import unittest.mock

import numpy as np

import t3toolbox
import t3toolbox.backend.base.common as common
import t3toolbox.backend.base.contractions as contractions
from t3toolbox.backend.base.contractions import contract

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _jet_contract_cases as jet_cases     # the 29 literal jet_contract strings of the sampling terms: test-only

# single-axis sizes, shared across all operands of a contraction (same letter = same size)
AXIS_SIZE = {'d': 2, 't': 3, 'r': 3, 's': 2, 'u': 3, 'k': 2, 'a': 2, 'i': 3, 'b': 4, 'o': 5,
             'j': 2, 'c': 3}
# The exact Hessian's kernels (2026.3.0) also name the mode axis `n`/`x`, the Z-operand rank `z` and a
# fourth bond `l`; each new size differs from every other letter in the strings that use it, so a
# transposed new axis is a shape error, not only a value mismatch.
AXIS_SIZE.update({'l': 4, 'n': 6, 'x': 7, 'z': 5})
AXIS_SIZE.update({'m': 5, 'q': 3, 'y': 3, 'p': 4})        # a frame made orthonormal: a matrix and its QR factorization, the middle leg of a core

# (W_shape, K_shape, C_shape): empty / single / multi-axis blocks, where the bookkeeping bites
SHAPE_MATRIX = [
    ((), (), ()),
    ((5,), (2,), (3,)),
    ((), (2,), (3,)),
    ((5,), (), (3,)),
    ((5,), (2,), ()),
    ((2, 3), (2,), (2, 2)),
    ((2, 3), (2, 2), (2, 3)),
]

# The frozen identifiability table: subscripts -> the supplement block `contract` must demand
# ('' = fully determined from the operand ndims). Frozen 2026-07-17: the 104 named-contraction
# entries carry the hand analysis from their n_probe (-> 'W') / n_frame (-> 'C') signatures (the
# rank solve was verified to reproduce every one before the functions were deleted); the remaining
# entries are the lean-jet scan-step strings, whose requirements were hand-derived at extraction.
# A NEW library subscript must be added here (TestVocabularyCompleteness enforces it) -- decide its
# expected supplement by hand first; the test then pins the solver against your analysis.
HISTORICAL = {
    # 2026-12-11, the end cores and boundary legs (ut3_conversions, tt_/ut3_ kernels): every group of each string
    # appears alone in some input term (C everywhere, X beside C in a term whose other term pins C), so all
    # are determined from the ndims.
    'CXb,Ckb->CXk': '',
    'Ca,Caib->Cib': '',
    'Ca,Caob->Cob': '',
    'Ca,Cax,Cx,Cxjc->Cxjc': '',
    'CaX,Cka->CkX': '',
    'Cab,Cab->C': '',
    'Caib,Caic->Cbc': '',
    'Caib,Cb->Cai': '',
    'Cais,Cjs->Caij': '',
    'Caix,Cxb->Caib': '',
    'Caix,xb->Caib': '',                                     # C alone beside single axes in one term, and no other group
    'xa,Cxib->Caib': '',
    'Caob,Cb->Cao': '',
    'Ciax,Cx,Cxb,Cb->Ciax': '',
    'Cjs,Csib->Cjib': '',
    'Ck,Ckr->Cr': '',
    'Cxa,Cxib->Caib': '',
    'Cxu,Cun->Cxn': '',
    'dCaib,dCaic->dCbc': '',
    # A frame made orthonormal, and aligned (fv_/ufv_orthonormalized, augmented_frames): a factor, or a matrix, has its stack alone
    # beside single axes (C, or S for modes and stack together), and K then follows from the coordinates.
    'Cmq,Cmn->Cqn': '',
    'Smq,Smn->Sqn': '',
    'Cxa,Cyj,Cajb->Cxyb': '',
    'Sxa,Syj,Sajb->Sxyb': '',
    'Cxa,Cyj,Czb,KCajb->KCxyz': '',
    'dCxa,dCyj,dCzb,dKCajb->dKCxyz': '',
    'Cxc,KCco->KCxo': '',
    'dCxc,dKCco->dKCxo': '',
    'CWa,Caib,CiW->CWb': '',
    'CWa,Caib,Wo,Cio->CWb': '',
    'Caib,kWCi->kWCab': '',
    'Caib,sWCi->sWCab': '',
    'Caib,sWKCi->sWKCab': '',
    'Cio,Wo->WCi': '',
    'KCaib,sWCi->sWKCab': 'C',
    'WCa,Caib->WCib': '',
    'WCa,Caib,WCb->WCi': '',
    'WCa,Caib,WCi->WCb': '',
    'WCa,Caib,WKCb->WKCi': '',
    'WCa,Caib,WKCi->WKCb': '',
    'WCa,Caib,Wo,Cio->WCb': '',
    'WCa,KCaib->WKCib': 'C',
    'WCa,KCaib,WCb->WKCi': 'C',
    'WCa,KCaib,WCi->WKCb': 'C',
    'WCa,WCi,WKCb->KCaib': 'W',
    'WCa,WCi,WKCb->WKCaib': 'W',
    'WCi,Cio->WCo': '',
    'WCi,KCio->WKCo': 'C',
    'WCi,WCa,WCj->Ciaj': 'W',
    'WCi,WCa,WKCj->KCiaj': 'W',
    'WCi,WCa,WKCj->WKCiaj': 'W',
    'WCi,WKCa,WCj->KCiaj': 'W',
    'WCi,WKCa,WCj->WKCiaj': 'W',
    'WCib,sWCb->sWCi': '',
    'WCib,sWKCb->sWKCi': 'C',
    'WCib,tWKCi->tWKCb': 'C',
    'WCo,Cio->WCi': '',
    'WCo,WCa->Cao': 'W',
    'WKCa,Caib->WKCib': '',
    'WKCa,Caib,WCb->WKCi': '',
    'WKCa,Caib,WCi->WKCb': '',
    'WKCi,Cio->WKCo': '',
    'WKCi,WCa,WCj->KCiaj': 'W',
    'WKCi,WCa,WCj->WKCiaj': 'W',
    'WKCib,sWCb->sWKCi': 'C',
    'WKCo,WCa->KCao': 'W',
    'WKCo,WCa->WKCao': 'W',
    'Wa,Caib,Wi->WCb': '',
    'Wo,WCa->Cao': '',
    'Wo,WKCa->KCao': '',
    'Wo,WKCa->WKCao': '',
    'dCio,dWo->dWCi': '',
    'dWCa,dCaib,dWCb->dWCi': '',
    'dWCa,dCaib,dWKCb->dWKCi': '',
    'dWCa,dKCaib,dWCb->dWKCi': 'C',
    'dWCa,dWCi,dWKCb->dKCaib': 'W',
    'dWCa,dWCi,dWKCb->dWKCaib': 'W',
    'dWCi,dCio->dWCo': '',
    'dWCi,dKCio->dWKCo': 'C',
    'dWCi,dWCa,dWKCj->dKCiaj': 'W',
    'dWCi,dWCa,dWKCj->dWKCiaj': 'W',
    'dWCi,dWKCa,dWCj->dKCiaj': 'W',
    'dWCi,dWKCa,dWCj->dWKCiaj': 'W',
    'dWCo,dCio->dWCi': '',
    'dWKCa,dCaib,dWCb->dWKCi': '',
    'dWKCi,dCio->dWKCo': '',
    'dWKCi,dWCa,dWCj->dKCiaj': 'W',
    'dWKCi,dWCa,dWCj->dWKCiaj': 'W',
    'dWKCo,dWCa->dKCao': 'W',
    'dWKCo,dWCa->dWKCao': 'W',
    'dWo,dWKCa->dKCao': '',
    'dWo,dWKCa->dWKCao': '',
    'dtWCa,dtWKCo->dKCao': 'W',
    'dtWCa,dtWKCo->dWKCao': 'W',
    'dtWCi,dCio->dtWCo': '',
    'dtWCi,dKCio->dtWKCo': 'C',
    'dtWCo,dCio->dtWCi': '',
    'dtWKCi,dCio->dtWKCo': '',
    'dtWKCo,dCio->dtWKCi': '',
    'duWKCa,duWo->dKCao': '',
    'duWKCa,duWo->dWKCao': '',
    'ksWKCa,kWCab->sWKCb': 'C',
    'sWKCa,WCab->sWKCb': 'C',
    'stWCa,sWCab->tWCb': '',
    'stWCa,sWKCab->tWKCb': 'C',
    'stWKCa,sWCab->tWKCb': 'C',
    'tWCa,WCab->tWCb': '',
    'tWCa,WKCab->tWKCb': 'C',
    'tWCa,tWKCo->KCao': 'W',
    'tWCa,tWKCo->WKCao': 'W',
    'tWCi,Cio->tWCo': '',
    'tWCi,KCio->tWKCo': 'C',
    'tWCo,Cio->tWCi': '',
    'tWKCa,WCab->tWKCb': 'C',
    'tWKCi,Cio->tWKCo': '',
    'tWKCo,Cio->tWKCi': '',
    'trs,drWCa,dCaib,dsWCb->dtWCi': '',
    'trs,drWCa,dCaib,dsWKCb->dtWKCi': '',
    'trs,drWCa,dCaib,dtWKCb->dsWKCi': '',
    'trs,drWCa,dKCaib,dsWCb->dtWKCi': 'C',
    'trs,drWCa,dsWCi,dtWKCb->dKCaib': 'W',
    'trs,drWCa,dsWCi,dtWKCb->dWKCaib': 'W',
    'trs,drWCa,dtWKCi,dsWCb->dKCaib': 'W',
    'trs,drWCa,dtWKCi,dsWCb->dWKCaib': 'W',
    'trs,drWKCa,dCaib,dsWCb->dtWKCi': '',
    'trs,dtWKCa,dCaib,dsWCb->drWKCi': '',
    'trs,dtWKCa,drWCi,dsWCb->dKCaib': 'W',
    'trs,dtWKCa,drWCi,dsWCb->dWKCaib': 'W',
    'trs,rWCa,Caib,sWCb->tWCi': '',
    'trs,rWCa,Caib,sWCi->tWCb': '',
    'trs,rWCa,Caib,sWKCb->tWKCi': '',
    'trs,rWCa,Caib,sWKCi->tWKCb': '',
    'trs,rWCa,Caib,tWKCb->sWKCi': '',
    'trs,rWCa,Caib,tWKCi->sWKCb': '',
    'trs,rWCa,KCaib,sWCb->tWKCi': 'C',
    'trs,rWCa,KCaib,sWCi->tWKCb': 'C',
    'trs,rWCa,sWCi,tWKCb->KCaib': 'W',
    'trs,rWCa,sWCi,tWKCb->WKCaib': 'W',
    'trs,rWCa,tWKCi,sWCb->KCaib': 'W',
    'trs,rWCa,tWKCi,sWCb->WKCaib': 'W',
    'trs,rWKCa,Caib,sWCb->tWKCi': '',
    'trs,rWKCa,Caib,sWCi->tWKCb': '',
    'trs,tWKCa,Caib,rWCi->sWKCb': '',
    'trs,tWKCa,Caib,sWCb->rWKCi': '',
    'trs,tWKCa,rWCi,sWCb->KCaib': 'W',
    'trs,tWKCa,rWCi,sWCb->WKCaib': 'W',
    'ts,sWCi->tWCi': '',
    'ts,sWKCi->tWKCi': '',
    'ts,tWKCb->sWKCb': '',
    'uWKCa,uWo->KCao': '',
    'uWKCa,uWo->WKCao': '',
    # The exact Hessian (2026.3.0). The lift and its transpose: C-only factors pin C, coordinates K+C.
    'Cux,KCxn->KCun': '',
    'KCaib,Cbc->KCaic': '',
    'Cux,KCun->KCxn': '',
    'KCaic,Cbc->KCaib': '',
    # ... the tied lift's transpose (sharing): the companion's C-only SVD factors and filter pin C
    'Cau,KCun->KCan': '',
    'Ca,KCan->KCan': '',
    'Cxa,KCan->KCxn': '',
    # ... the frame's center factors (C only): H = L x3 T, S^T = <U, H>
    'Caib,Cbc->Caic': '',
    'Caxb,Caub->Cxu': '',
    # ... the tangent zipper's three product-rule terms (carry, A-direction, B-direction)
    'KCij,Ciak,Cjal->KCkl': '',
    'Cij,KCiak,Cjal->KCkl': '',
    'Cij,Ciak,KCjal->KCkl': '',
    # ... the T3-T3 sweep (C only: zB, G2, the one-hole environment) and its dotted two-hole terms
    'Czn,Cun->Czu': '',
    'Cazb,Czu->Caub': '',
    'Cxa,Cxzc,Ccb->Cazb': '',
    'Czn,KCun->KCzu': '',
    'Cazb,KCzu->KCaub': '',
    'KCazb,Czu->KCaub': '',
    'KCxa,Cxzc,Ccb->KCazb': '',
    'Cxa,Cxzc,KCcb->KCazb': '',
    'KCazb,Caub->KCzu': '',
    'Cazb,KCaub->KCzu': '',
    'KCzu,Czn->KCun': '',
    # ... the probe-derivative two-hole (sampling_derivatives): K rides on the dotted operand of each term.
    # The dotted adjoint-upward lift (Bdot z~), ragged and d-prefixed: no C-only operand, so len_C.
    'tWCo,KCio->tWKCi': 'C',
    'dtWCo,dKCio->dtWKCi': 'C',
    # the dotted adjoint step (_adj_tilde_tangent_step): the d(P xi) pair, the undotted-carry recurrence
    # GEMM (and its order-0 form), and the src fold of the undotted deta~ against d(edge P)
    'KCaib,kWCi->kWKCab': 'C',
    'Caib,kWKCi->kWKCab': '',
    'ksWCa,kWKCab->sWKCb': 'C',
    'sWCa,WKCab->sWKCb': 'C',
    'WKCib,tWCi->tWKCb': 'C',
    # the dotted dxi~ (the four new terms of its six; ragged and d-prefixed)
    'trs,tWCa,KCaib,sWCb->rWKCi': 'C',
    'trs,tWCa,Caib,sWKCb->rWKCi': '',
    'trs,rWKCa,Caib,tWCb->sWKCi': '',
    'trs,rWCa,KCaib,tWCb->sWKCi': 'C',
    'trs,dtWCa,dKCaib,dsWCb->drWKCi': 'C',
    'trs,dtWCa,dCaib,dsWKCb->drWKCi': '',
    'trs,drWKCa,dCaib,dtWCb->dsWKCi': '',
    'trs,drWCa,dKCaib,dtWCb->dsWKCi': 'C',
    # the Tucker tangent assembly's etadot (x) z~ term (W summed; len_W, as its GN twin)
    'tWKCa,tWCo->KCao': 'W',
    'dtWKCa,dtWCo->dKCao': 'W',
    # the factored TT tangent assembly. The binomial weights folded into one factor (M = trs.mu,
    # N = trs.tau~), the W-batched pair intermediates and their dotted twins, the W-summed finals. W and C
    # never separate except where K sits between them; the call sites pass len_W (the chunked path pins it
    # to 1 after merging W, as the GN assembly does).
    'trs,rWCa->tsWCa': '',
    'trs,rWKCa->tsWKCa': '',
    'trs,tWCa->rsWCa': '',
    'trs,tWKCa->rsWKCa': '',
    'tsWCa,sWCi->tWCai': '',
    'tsWKCa,sWCi->tWKCai': 'W',
    'tsWCa,sWKCi->tWKCai': 'W',
    'rsWCa,rWCi->sWCai': '',
    'rsWKCa,rWCi->sWKCai': 'W',
    'rsWCa,rWKCi->sWKCai': 'W',
    'tsWCa,tWCi->sWCai': '',
    'tsWKCa,tWCi->sWKCai': 'W',
    'tsWCa,tWKCi->sWKCai': 'W',
    'tWKCai,tWCb->KCaib': 'W',
    'tWCai,tWKCb->KCaib': 'W',
    'sWKCai,sWCb->KCaib': 'W',
    'sWCai,sWKCb->KCaib': 'W',
    'trs,drWCa->dtsWCa': '',
    'trs,drWKCa->dtsWKCa': '',
    'trs,dtWCa->drsWCa': '',
    'trs,dtWKCa->drsWKCa': '',
    'dtsWCa,dsWCi->dtWCai': '',
    'dtsWKCa,dsWCi->dtWKCai': 'W',
    'dtsWCa,dsWKCi->dtWKCai': 'W',
    'drsWCa,drWCi->dsWCai': '',
    'drsWKCa,drWCi->dsWKCai': 'W',
    'drsWCa,drWKCi->dsWKCai': 'W',
    'dtsWCa,dtWCi->dsWCai': '',
    'dtsWKCa,dtWCi->dsWKCai': 'W',
    'dtsWCa,dtWKCi->dsWKCai': 'W',
    'dtWKCai,dtWCb->dKCaib': 'W',
    'dtWCai,dtWKCb->dKCaib': 'W',
    'dsWKCai,dsWCb->dKCaib': 'W',
    'dsWCai,dsWKCb->dKCaib': 'W',
    # S3b (2026.3.0): every production jet kernel a recurrence / scan, the binomial tensor test-only (its
    # dense-trs rows above stay as history; the twins in tests/_jet_trs_twins.py still use them). The
    # two-row dxi~ correlation per order slice (mu U and U nu, and the dotted terms; the tilde pair carries u):
    'Caib,WCb->WCai': '',
    'Caib,WKCb->WKCai': '',
    'KCaib,WCb->WKCai': 'C',
    'WCib,uWKCb->uWKCi': 'C',
    'WKCib,uWCb->uWKCi': 'C',
    'uWKCa,WCai->uWKCi': 'C',
    'uWCa,WKCai->uWKCi': 'C',
    # ... the TT assemblies' banded sigma~ / tau~ pairs (k = the input jet's {0,1} leg) and their finals
    'krWCb,rWCa->kWCab': '',
    'krWCb,rWKCa->kWKCab': 'W',
    'krWKCb,rWCa->kWKCab': 'W',
    'ksWCa,sWCb->kWCab': '',
    'ksWCa,sWKCb->kWKCab': 'W',
    'ksWKCa,sWCb->kWKCab': 'W',
    'kWKCab,kWCi->KCaib': 'W',
    'kWKCab,kWCi->WKCaib': 'W',
    'kWCab,kWKCi->KCaib': 'W',
    # ... and the deta~ group's lag scan: fold the shifted deta~ against nu, then the outer product with mu^(r)
    'sWCi,sWCb->WCib': '',
    'sWKCi,sWCb->WKCib': 'W',
    'sWCi,sWKCb->WKCib': 'W',
    'WCa,WKCib->KCaib': 'W',
    'WCa,WKCib->WKCaib': 'W',
    'WKCa,WCib->KCaib': 'W',
    # S8 (2026.3.0): the uniform exact Hessian -- the d-prefixed twins of the lift, the center factors and the
    # T3-T3 sweep / two-hole above. As there, a C-only operand (the factors, z, theta) pins C, and K is the rest
    # of the direction operand; the d axis is one more single letter on every operand, so nothing changes.
    'dCux,dKCxn->dKCun': '',
    'dKCaib,dCbc->dKCaic': '',
    'dCux,dKCun->dKCxn': '',
    'dKCaic,dCbc->dKCaib': '',
    'dCaib,dCbc->dCaic': '',
    'dCaxb,dCaub->dCxu': '',
    'dCzn,dCun->dCzu': '',
    'dCazb,dCzu->dCaub': '',
    'dCxa,dCxzc,dCcb->dCazb': '',
    'dCzn,dKCun->dKCzu': '',
    'dCazb,dKCzu->dKCaub': '',
    'dKCxa,dCxzc,dCcb->dKCazb': '',
    'dCxa,dCxzc,dKCcb->dKCazb': '',
    'dKCazb,dCzu->dKCaub': '',
    'dCazb,dKCzu->dKCaub': '',
    'dKCazb,dCaub->dKCzu': '',
    'dCazb,dKCaub->dKCzu': '',
    'dKCzu,dCzn->dKCun': '',
    # S10 / S11 (2026.3.0): the plain probe / apply / entries two-holes (no order axis). The dotted adjoint-upward
    # lift Bdot z~ (z~ is W + C, the direction K + C: neither pins C alone, so C is supplied, as for its jet twin
    # 'tWCo,KCio->tWKCi'); the Tucker term z~ (x) eta_dot (W + C against W + K + C: the W | C split is free, so W);
    # and the factored TT assemblies' pair intermediates xi (x) sigma~ / deta~ (x) nu / xi (x) sigma_hat -- the
    # undotted pair co-travels W, C on both operands ('') and the dotted pairs carry K on one side (W) -- whose
    # finals reuse the jet assembly's 'WKCa,WCib->KCaib' / 'WCa,WKCib->KCaib'. The d-prefixed twins are the uniform
    # (supercore) path; the d axis is one more single letter, so the supplements are the same.
    'WCo,KCio->WKCi': 'C',
    'WCo,WKCa->KCao': 'W',
    'WCi,WCb->WCib': '',
    'WKCi,WCb->WKCib': 'W',
    'WCi,WKCb->WKCib': 'W',
    'dWCo,dKCio->dWKCi': 'C',
    'dWCo,dWKCa->dKCao': 'W',
    'dWCi,dWCb->dWCib': '',
    'dWKCi,dWCb->dWKCib': 'W',
    'dWCi,dWKCb->dWKCib': 'W',
    'dWKCa,dWCib->dKCaib': 'W',
    'dWCa,dWKCib->dKCaib': 'W',
    # The augmented frame (2026.4.0): the pinned truncated SVD's projection off the pinned columns, P^T A and
    # P (P^T A) (backend.base.linalg.pinned_leading_columns). One group C on every operand, fixed lowercase
    # counts, so C is solved from any operand ('').
    'Cia,Cib->Cab': '',
    'Cia,Cab->Cib': '',
    # ... the alignment step (backend.algebra.uniform_augmented_frames, the plan's Appendix C, ragged forms c1-c31;
    # c19 'Caxb,Caub->Cxu' and c22 / c23 above are reused). Far-side messages: up (c1, c2), left (c3-c8), right
    # (c9-c14), down (c15-c20); new completions: the content g_old Phi / g_old Xi (c21), D+ g_new (c24), a slot in the
    # new coordinates (c8 first axis, c25 Tucker axis, c14 last axis), the near terms of the left (c26, c27), right
    # (c28, c29) and the up store's (c30, c31) edges. Every term carries one group C and fixed lowercase counts, so C
    # is solved from any operand: ''.
    'Ckn,Cun->Cku': '',
    'Cun,Cku->Cnk': '',
    'Cxkb,Ckn->Cxnb': '',
    'Cxnk,Ckb->Cxnb': '',
    'Cxkb,Ckz->Cxzb': '',
    'Cxnk,Ckz->Cxnz': '',
    'Cxnb,Canb->Cxa': '',
    'Cxa,Canb->Cxnb': '',
    'Cakx,Ckn->Canx': '',
    'Cknx,Cka->Canx': '',
    'Cakx,Ckz->Cazx': '',
    'Cknx,Ckz->Cznx': '',
    'Canx,Canb->Cxb': '',
    'Cxb,Canb->Canx': '',
    'Caxk,Ckb->Caxb': '',
    'Ckxb,Cka->Caxb': '',
    'Caxk,Ckz->Caxz': '',
    'Ckxb,Ckz->Czxb': '',
    'Cxu,Caub->Caxb': '',
    'Cik,Ckb->Cib': '',
    'Cun,Cnk->Cuk': '',
    'Cxn,Canb->Caxb': '',
    'Cakx,Cnk->Canx': '',
    'Cknx,Cak->Canx': '',
    'Cxkb,Cnk->Cxnb': '',
    'Cxnk,Cbk->Cxnb': '',
    'Caxk,Cbk->Caxb': '',
    'Ckxb,Cak->Caxb': '',
    # the ragged alignment step written anew (backend.algebra.augmented_frames, 2026-12-31): the same, one group C on every operand and fixed
    # lowercase counts, so C is solved from any operand. The strings above are of the uniform module since.
    'Cko,Cyo->Cky': '',
    'Cky,Cyo->Cko': '',
    'Ckub,Cun->Cknb': '',
    'Cknc,Ccb->Cknb': '',
    'Cknb,Cynb->Cky': '',
    'Cky,Cynb->Cknb': '',
    'Ckub,Cuz->Ckzb': '',
    'Cknc,Ccz->Cknz': '',
    'Cank,Cpa,Cqn->Cpqk': '',
    'Cany,Cpa,Cqn->Cpqy': '',
    'Cauy,Cpa,Cqu->Cpqy': '',
    'Ccny,Cpc,Cqn->Cpqy': '',
    'Cpqk,Cky->Cpqy': '',
    'Cpqk,Ckz->Cpqz': '',
    'Cpql,Cpqm->Clm': '',
    'Cpql,Cpqy->Cly': '',
    'Cpql,Clk->Cpqk': '',
    'Cpql,Cpqk->Clk': '',
    'Cko,Cky->Coy': '',
    'Cko,Ckz->Coz': '',
    'Clo,Cmo->Clm': '',
    'Clo,Cyo->Cly': '',
    'Clo,Clk->Cko': '',
    'Clo,Cko->Clk': '',
    'Cij,Cjk->Cik': '',
    # the uniform alignment step (2026-11): the d-twins of the map sites
    'dCkn,dCun->dCku': '',
    'dCun,dCku->dCnk': '',
    'dCxa,dCanb->dCxnb': '',
    'dCxb,dCanb->dCanx': '',
    'dCaxk,dCkb->dCaxb': '',
    'dCkxb,dCka->dCaxb': '',
    'dCaxk,dCkz->dCaxz': '',
    'dCkxb,dCkz->dCzxb': '',
    'dCxu,dCaub->dCaxb': '',
    'dCik,dCkb->dCib': '',
    'dCia,dCib->dCab': '',
    'dCia,dCab->dCib': '',
    'dCaxk,dCbk->dCaxb': '',
    'dCkxb,dCak->dCaxb': '',
}

SUBS_RE = re.compile(r'^(~?[A-Za-z])+(,(~?[A-Za-z])+)*->[A-Za-z]*$')     # '~' marks a group of an input term
LIBRARY_ROOT = pathlib.Path(t3toolbox.__file__).parent


def _jet_contract_literals(tree):
    """The string constants that are the first positional argument of a ``jet_contract`` call in ``tree``, and those of
    ``sampling_steps.THREE_OPERAND_STEPS``, which lists some of them again (``tests/test_sampling_first_pairs.py``)."""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', None) == 'THREE_OPERAND_STEPS':
            out |= {id(constant) for constant in ast.walk(node) if isinstance(constant, ast.Constant)}
        if isinstance(node, ast.Call) and node.args:
            fname = node.func.attr if isinstance(node.func, ast.Attribute) else (
                node.func.id if isinstance(node.func, ast.Name) else None)
            first = node.args[0]
            if fname == 'jet_contract' and isinstance(first, ast.Constant) and isinstance(first.value, str):
                out.add(id(first))
    return out


def scan_vocabulary():
    """Every grouped-subscript string literal in the library source (whitespace-stripped), but the literals of
    ``jet_contract`` calls. Self-maintaining: a new call site's string is swept into the oracle the moment it is
    written, whether it appears inline in the call or assigned to a variable first.

    The first argument of a ``jet_contract`` call is left out (P5, option (b) of the P1 handover, decided by the
    orchestrator 2026-11-20): ``jet_contract`` never hands it to ``contract`` without the length of every group, so
    its identifiability is moot, and ``TestJetContractDerivedStrings`` checks every string it hands over against
    the loop oracle. ``TestJetLiteralsStayInJetContract`` pins that no other literal names ``P``."""
    vocab = set()
    for path in sorted(LIBRARY_ROOT.rglob('*.py')):
        tree = ast.parse(path.read_text())
        jet_literals = _jet_contract_literals(tree)
        for node in ast.walk(tree):
            if id(node) in jet_literals:
                continue
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                s = node.value.replace(' ', '')
                if SUBS_RE.match(s) and any(ch.isupper() for ch in s):
                    vocab.add(s)
    return vocab


def scan_literal_call_sites():
    """(path, lineno, subscripts, supplied len-letters) for every ``contract(<string literal>, ...)``
    call in the library. Calls whose first argument is a variable (the keep-W/sum-W selection
    sites) are not listed here -- their strings are still swept by ``scan_vocabulary``."""
    sites = []
    for path in sorted(LIBRARY_ROOT.rglob('*.py')):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            fname = node.func.attr if isinstance(node.func, ast.Attribute) else (
                node.func.id if isinstance(node.func, ast.Name) else None)
            if fname != 'contract' or not node.args:
                continue
            first = node.args[0]
            if not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
                continue
            lens = frozenset(kw.arg[4] for kw in node.keywords
                             if kw.arg and kw.arg.startswith('len_'))
            sites.append((str(path.relative_to(LIBRARY_ROOT)), node.lineno,
                          first.value.replace(' ', ''), lens))
    return sites


def groups_of(subscripts):
    return sorted({ch for ch in subscripts if ch.isupper()})


def build_operands(subscripts, shapes, rng):
    """Random operands for a grouped subscripts string; ``shapes`` maps group letter -> shape."""
    ops = []
    for term in subscripts.replace('~', '').split('->')[0].split(','):
        shape = ()
        for ch in term:
            shape += shapes[ch] if ch.isupper() else (AXIS_SIZE[ch],)
        ops.append(rng.standard_normal(shape))
    return ops


def all_lens(subscripts, shapes):
    """Supplements for every group -- always a sufficient (and verified-redundant) set."""
    return {'len_' + g: len(shapes[g]) for g in groups_of(subscripts)}


def loop_oracle(subscripts, operands, group_shapes):
    """The definitional reference: the lowercase-only contraction mapped over every group index
    tuple, accumulating (+=) over groups absent from the output. An operand whose term marks a group
    '~' is read at index 0 on each of the group's axes where it has size 1."""
    s = subscripts.replace(' ', '')
    lhs, out = s.split('->')
    marks = [{t[k + 1] for k in range(len(t) - 1) if t[k] == '~'} for t in lhs.split(',')]
    terms = lhs.replace('~', '').split(',')

    size = {}
    for t, op in zip(terms, operands):
        pos = 0
        for ch in t:
            if ch.isupper():
                pos += len(group_shapes[ch])
            else:
                size[ch] = op.shape[pos]
                pos += 1

    groups = sorted({ch for t in terms + [out] for ch in t if ch.isupper()})
    base = (','.join(''.join(c for c in t if c.islower()) for t in terms)
            + '->' + ''.join(c for c in out if c.islower()))
    out_shape = ()
    for ch in out:
        out_shape += group_shapes[ch] if ch.isupper() else (size[ch],)

    result = np.zeros(out_shape)
    for assign in itertools.product(*[list(np.ndindex(*group_shapes[g])) for g in groups]):
        gidx = dict(zip(groups, assign))
        sliced = []
        for t, op, marked in zip(terms, operands, marks):
            index = ()
            for ch in t:
                if ch in marked:
                    n = len(index)
                    index += tuple(0 if op.shape[n + k] == 1 else j for k, j in enumerate(gidx[ch]))
                else:
                    index += gidx[ch] if ch.isupper() else (slice(None),)
            sliced.append(op[index])
        oidx = ()
        for ch in out:
            oidx += gidx[ch] if ch.isupper() else (slice(None),)
        result[oidx] += np.einsum(base, *sliced)
    return result


class TestVocabularyCompleteness(unittest.TestCase):
    """Every scanned library subscript must have a frozen expectation in HISTORICAL. This is the
    reverse of a hand inventory: the AST scan drives coverage (it cannot under-count), and this
    test only forces each new string's identifiability to be recorded deliberately."""

    def test_every_library_subscript_is_frozen(self):
        vocab = scan_vocabulary()
        # A sanity floor against a scan that silently finds nothing (a moved root, skipped files), not a tolerance:
        # every string found is checked. 84 subscripts at K0 (the old kernels deleted); 209 before.
        self.assertGreater(len(vocab), 60, 'the AST scan found suspiciously few subscripts')
        missing = vocab - set(HISTORICAL)
        self.assertFalse(
            missing,
            'library subscripts with no frozen identifiability expectation (add each to '
            'HISTORICAL in this file, deciding its required supplement BY HAND first): %s'
            % sorted(missing))


class TestVocabularyOracle(unittest.TestCase):
    """contract(...) == the definition, executed directly, over the FULL vocabulary x the full
    block-shape matrix -- through both the all-supplements path and the inference path."""

    def test_definitional_oracle_full_vocabulary(self):
        rng = np.random.default_rng(0)
        for subs in sorted(set(HISTORICAL) | scan_vocabulary()):
            req = HISTORICAL.get(subs, None)
            for W, K, C in SHAPE_MATRIX:
                with self.subTest(subs=subs, W=W, K=K, C=C):
                    shapes = {'W': W, 'K': K, 'C': C}
                    for g in groups_of(subs):
                        shapes.setdefault(g, (2,))
                    ops = build_operands(subs, shapes, rng)
                    ref = loop_oracle(subs, ops, shapes)

                    got = contract(subs, *ops, **all_lens(subs, shapes))
                    self.assertEqual(got.shape, ref.shape)
                    self.assertTrue(np.allclose(got, ref, rtol=1e-10, atol=1e-12))

                    if req is not None:     # the inference path: only the required supplement
                        lens = {'len_' + req: len(shapes[req])} if req else {}
                        got2 = contract(subs, *ops, **lens)
                        self.assertTrue(np.array_equal(np.asarray(got), np.asarray(got2)))


class TestSupplementContract(unittest.TestCase):
    """The identifiability contract, pinned as data: contract demands a supplement exactly for the
    strings HISTORICAL says are underdetermined -- and is satisfied by exactly the recorded block.
    Guards the rank solver and the co-travel merge against silently accepting an underdetermined
    string (a wrong-but-plausible arbitrary split -- the silent-reinterpretation bug class)."""

    def test_demands_match_the_frozen_analysis(self):
        rng = np.random.default_rng(0)
        for subs, req in HISTORICAL.items():
            shapes = {'W': (2, 3), 'K': (2, 2), 'C': (2, 3)}    # generic multi-axis point (ndim-only)
            for g in groups_of(subs):                           # another group (X, an open end leg)
                shapes.setdefault(g, (2, 2))
            with self.subTest(subs=subs, req=req):
                ops = build_operands(subs, shapes, rng)
                if req:
                    with self.assertRaisesRegex(ValueError, 'do not determine'):
                        contract(subs, *ops)
                    contract(subs, *ops, **{'len_' + req: len(shapes[req])})
                else:
                    contract(subs, *ops)


class TestCallSiteConsistency(unittest.TestCase):
    """Every literal contract(...) call site in the library supplies a SUFFICIENT supplement set:
    the call must succeed with exactly the len_* letters the site passes (on generic multi-axis
    operands). A new call site with a missing or unknown len_* fails here before it ever runs."""

    def test_every_literal_call_site_supplies_enough(self):
        rng = np.random.default_rng(0)
        sites = scan_literal_call_sites()
        self.assertGreater(len(sites), 90, 'the AST scan found suspiciously few call sites')
        for path, lineno, subs, lens in sites:
            shapes = {'W': (2, 3), 'K': (2, 2), 'C': (2, 3)}
            for g in groups_of(subs):                       # another group (X, an open end leg): multi-axis too
                shapes.setdefault(g, (2, 2))
            with self.subTest(site='%s:%d' % (path, lineno), subs=subs, lens=sorted(lens)):
                self.assertTrue(set(lens) <= set(groups_of(subs)),
                                'call site supplies len_* for a letter not in its subscripts')
                ops = build_operands(subs, shapes, rng)
                contract(subs, *ops, **{'len_' + g: len(shapes[g]) for g in lens})


class TestSplitInvariance(unittest.TestCase):
    """For co-traveling runs the boundary is unobservable: every valid split (and no supplement at
    all) must yield the IDENTICAL expanded einsum, hence bitwise-equal results."""

    # (subscripts, the co-traveling run, shapes for groups outside the run)
    CASES = [
        ('WKCi,Cio->WKCo', 'WK', {'C': (2,)}),
        ('tWKCo,Cio->tWKCi', 'WK', {'C': (2,)}),
        ('Caib,sWKCi->sWKCab', 'WK', {'C': (2,)}),
        ('dWo,dWKCa->dKCao', 'KC', {'W': (2,)}),
        ('ts,sWKCi->tWKCi', 'WKC', {}),
    ]

    def test_all_valid_splits_agree_bitwise(self):
        rng = np.random.default_rng(0)
        run_shape = (2, 3)      # the merged run's axes; splits assign them to the run's members
        for subs, run, other in self.CASES:
            with self.subTest(subs=subs, run=run):
                shapes = dict(other)
                shapes[run[0]] = run_shape                  # build operands once: run leads with
                for g in run[1:]:                           # both axes, later members empty
                    shapes[g] = ()
                ops = build_operands(subs, shapes, rng)
                base = np.asarray(contract(subs, *ops))     # no supplement: the merge infers
                n_splits = 0
                for cut in itertools.combinations(range(len(run_shape) + 1), len(run) - 1):
                    bounds = (0,) + cut + (len(run_shape),)
                    lens = {'len_' + g: bounds[k + 1] - bounds[k] for k, g in enumerate(run)}
                    got = np.asarray(contract(subs, *ops, **lens))
                    self.assertTrue(np.array_equal(base, got),
                                    'split %s changed the result' % (lens,))
                    n_splits += 1
                self.assertGreaterEqual(n_splits, 3)


class TestGenericStrings(unittest.TestCase):
    """Strings with no library counterpart: the dialect is general, not a T3 special case."""

    def test_generic_strings_vs_loop_oracle(self):
        rng = np.random.default_rng(1)
        cases = [
            ('WCa->Ca', {'len_W': 1}, {'W': (4,), 'C': (2,)}),                 # sum a lone group
            ('Wa, Kb -> WKab', {}, {'W': (2, 2), 'K': (3,)}),                  # pure outer product
            ('Ga,Gb,Gc->Gabc', {}, {'G': (2, 3)}),                             # shared 3-operand batch
            ('WCo,WCa->Cao', {'len_W': 2}, {'W': (2, 2), 'C': (3,)}),          # the n_probe archetype
        ]
        for subs, lens, shapes in cases:
            with self.subTest(subs=subs):
                s = subs.replace(' ', '')
                ops = build_operands(s, shapes, rng)
                got = contract(subs, *ops, **lens)
                ref = loop_oracle(s, ops, shapes)
                self.assertEqual(got.shape, ref.shape)
                self.assertTrue(np.allclose(got, ref, rtol=1e-10, atol=1e-12))


class TestErrorsAndValidation(unittest.TestCase):

    def test_underdetermined_names_the_missing_lengths(self):
        with self.assertRaisesRegex(ValueError, r'len_W'):
            contract('WCo,WCa->Cao', np.ones((5, 2, 3)), np.ones((5, 2, 6)))

    def test_underdetermined_is_decided_from_the_string_not_the_shapes(self):
        # ndim-0 prefixes would pin W=C=() instance-wise; the interpreter must still demand len_*
        with self.assertRaisesRegex(ValueError, 'do not determine'):
            contract('WCo,WCa->Cao', np.ones(3), np.ones(6))
        got = contract('WCo,WCa->Cao', np.ones(3), np.ones(6), len_W=0)
        self.assertEqual(got.shape, (6, 3))

    def test_redundant_supplement_verified(self):
        A, x = np.ones((2, 4, 3)), np.ones((5, 2, 3))
        ok = contract('Cio,WCo->WCi', A, x, len_C=1)        # redundant but consistent
        self.assertEqual(ok.shape, (5, 2, 4))
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            contract('Cio,WCo->WCi', A, x, len_C=2)         # redundant and wrong

    def test_group_shape_mismatch_raises(self):
        # same flattened size, transposed axes: silent garbage under a flatten, an error here
        with self.assertRaises(ValueError):
            contract('Wa,Wb->Wab', np.ones((2, 3, 4)), np.ones((3, 2, 5)), len_W=2)

    def test_ndim_inconsistent_with_terms_raises(self):
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            contract('trs,rWCa->tWCa', np.ones((3, 3)), np.ones((3, 5, 2, 4)))  # trs must be 3-d
        with self.assertRaisesRegex(ValueError, 'ndim'):
            contract('ij,jk->ik', np.ones((3, 4, 2)), np.ones((4, 5)))          # no groups branch

    def test_malformed_subscripts_raise(self):
        for bad in ['WCo,WCa', '...a,ab->b', 'W!a,ab->b', 'WWa,b->ab', 'Wa,,b->ab', 'Wa,b->Wc']:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    contract(bad, np.ones((2, 2)), np.ones((2, 2)))

    def test_operand_count_mismatch_raises(self):
        with self.assertRaisesRegex(ValueError, 'operand'):
            contract('Wa,Wb->Wab', np.ones((2, 2)))

    def test_bad_keyword_arguments_raise(self):
        with self.assertRaisesRegex(TypeError, 'len_'):
            contract('Wa->Wa', np.ones((2, 2)), n_probe=1)
        with self.assertRaisesRegex(ValueError, 'does not appear'):
            contract('Wa->Wa', np.ones((2, 2)), len_K=1)
        with self.assertRaises(TypeError):
            contract('Wa->Wa', np.ones((2, 2)), len_W=1.5)

    def test_negative_solved_length_raises(self):
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            contract('Wab,c->Wabc', np.ones(1), np.ones(3))     # forces len_W = -1


class TestExactSizes(unittest.TestCase):
    """An axis has one size on every operand that carries it: a size of 1 against another size is refused,
    naming the string, the operands and the axis, unless the operand's term marks the group '~'. With the
    mark the operand is the same for every element of the group: the value is that of the operand broadcast
    out explicitly, by plain einsum."""

    def test_a_size_of_1_is_refused_on_a_single_letter_and_on_a_group(self):
        rng = np.random.default_rng(0)
        for subs, shapes, axis in (
                ('ab,bc->ac', ((2, 1), (3, 4)), r'\bb has size 1 on operand 0'),
                ('ab,bc->ac', ((2, 3), (1, 4)), r'\bb has size 1 on operand 1'),
                ('Wa,Wb->Wab', ((7, 2), (1, 3)), 'axis 0 of group W has size 1 on operand 1'),
                ('Wa,Cab,Wb->WCa', ((4, 1, 2), (5, 2, 3), (4, 6, 3)), 'axis 1 of group W has size 1 on operand 0'),
                ('Wa,Wb->Wab', ((1, 2), (0, 3)), 'axis 0 of group W has size 1 on operand 0 .* size 0')):
            with self.subTest(subs=subs, shapes=shapes):
                with self.assertRaisesRegex(ValueError, re.escape("contract(%r)" % subs) + '.*' + axis):
                    contract(subs, *(rng.standard_normal(s) for s in shapes))

    def test_two_sizes_other_than_1_are_refused(self):
        with self.assertRaisesRegex(ValueError, 'axis 1 of group W has size 3 on operand 0 .* size 2 on operand 1'):
            contract('Wa,Wb->Wab', np.ones((2, 3, 4)), np.ones((2, 2, 5)), len_W=2)

    def test_a_marked_group_is_broadcast(self):
        rng = np.random.default_rng(1)
        A = rng.standard_normal((4, 3, 2, 5))                      # W=(4, 3), axes (a, b)
        x = rng.standard_normal((2,))                              # axis a
        for leaf_W in ((1, 1), (1, 3), (4, 1), (4, 3)):
            with self.subTest(leaf_W=leaf_W):
                y = rng.standard_normal(leaf_W + (5,))             # ~W, axis b
                got = contract('Wab,a,~Wb->W', A, x, y)
                ref = np.einsum('uvab,a,uvb->uv', A, x, np.broadcast_to(y, (4, 3, 5)))
                self.assertEqual(got.shape, (4, 3))
                self.assertTrue(np.allclose(got, ref, rtol=1e-12, atol=1e-12))
        self.assertEqual(contract('Wa,~Wb->Wab', np.ones((0, 2)), np.ones((1, 3))).shape, (0, 2, 3))   # 1 against 0

    def test_the_mark_is_on_an_input_group_and_is_read_from_the_string(self):
        ones = (np.ones((2, 3)), np.ones((2, 4)))
        for subs, what in (('Wa,Wb->~Wab', 'in the output'), ('Wa,W~b->Wab', 'not before a group'),
                           ('~a,ab->b', 'not before a group'), ('Wa,Wb~->Wab', 'not before a group'),
                           ('~~Wa,Wb->Wab', 'not before a group')):
            with self.subTest(subs=subs):
                with self.assertRaisesRegex(ValueError, re.escape("contract(%r): '~'" % subs) + '.*' + what):
                    contract(subs, *ones)                          # the sizes agree: refused when read

    def test_a_mark_on_one_of_two_groups_that_travel_together_asks_for_the_split(self):
        # W and K always travel together, so their split is unobservable; a mark on one makes it observable.
        A, x1, x5 = np.ones((3, 2)), np.ones((1, 2)), np.ones((5, 2))
        for subs in ('Cio,~WKCo,WKCo->WKCi', 'Cio,W~KCo,WKCo->WKCi'):
            with self.subTest(subs=subs):
                with self.assertRaisesRegex(ValueError, 'do not determine the axis counts of group.*len_W'):
                    contract(subs, A, x1, x5)
        self.assertEqual(contract('Cio,~WKCo,WKCo->WKCi', A, x1, x5, len_W=1).shape, (5, 3))
        with self.assertRaisesRegex(ValueError, 'axis 0 of group K has size 1'):
            contract('Cio,~WKCo,WKCo->WKCi', A, x1, x5, len_K=1)
        self.assertEqual(contract('Cio,~W~KCo,WKCo->WKCi', A, x1, x5).shape, (5, 3))   # both marked: one run

    def test_jet_contract_is_exact_on_W_and_marks_a_leaf(self):
        rng = np.random.default_rng(2)
        lens = contractions.GroupLengths(P=1, W=1, K=0, C=0)
        mu = rng.standard_normal((4, 5, 2))                        # P=(4,), W=(5,), axis a
        G = rng.standard_normal((2, 3, 4))                         # axes (a, i, b)
        xi = rng.standard_normal((2, 1, 3))                        # P=(2,), W=(1,), axis i: a leaf of two slots
        for form in ('loop', 'scan'):                              # the caller's own string and terms
            with self.assertRaisesRegex(ValueError, re.escape("jet_contract('PWCa,Caib,PWCi->PWCb'): axis 0 of "
                                                              "group W has size 1 on operand 2 (term 'PWCi')")):
                contractions.jet_contract('PWCa,Caib,PWCi->PWCb', mu, G, xi, lens=lens, order=(3,), over_orders=form)
        xi_W = np.broadcast_to(xi, (2, 5, 3))
        for form in ('loop', 'scan'):
            with self.subTest(form=form):
                out = contractions.jet_contract('PWCa,Caib,P~WCi->PWCb', mu, G, xi, lens=lens, order=(3,),
                                                over_orders=form)
                self.assertEqual(out.shape, (4, 5, 4))
                for k in range(4):                                 # order k: the slots j of xi with k - j in mu
                    ref = sum(np.einsum('wa,aib,wi->wb', mu[k - j], G, xi_W[j]) for j in range(min(k + 1, 2)))
                    self.assertTrue(np.allclose(out[k], ref, rtol=1e-12, atol=1e-12))

    def test_jet_contract_P_keeps_each_operands_own_sizes_and_takes_no_mark(self):
        rng = np.random.default_rng(3)
        lens = contractions.GroupLengths(P=1, W=1, K=0, C=0)
        mu, G, xi = rng.standard_normal((4, 5, 2)), rng.standard_normal((2, 3, 4)), rng.standard_normal((1, 5, 3))
        out = contractions.jet_contract('PWCa,Caib,PWCi->PWCb', mu, G, xi, lens=lens, order=(3,), over_orders='loop')
        self.assertTrue(np.allclose(out, np.einsum('pwa,aib,wi->pwb', mu, G, xi[0])))   # P: 4 against 1, a constant
        with self.assertRaisesRegex(ValueError, "'~P'"):
            contractions.jet_contract('~PWCa,Caib,PWCi->PWCb', mu, G, xi, lens=lens, order=(3,), over_orders='loop')

    @unittest.skipUnless(common.jax_available, 'jax not available')
    def test_a_refusal_under_jit_is_raised_at_trace_time(self):
        import jax
        f = jax.jit(lambda a, b: contract('Wa,Wb->Wab', a, b))
        with self.assertRaisesRegex(ValueError, 'axis 0 of group W has size 1'):
            f.lower(np.ones((1, 2)), np.ones((3, 4)))              # lowering traces and runs nothing
        g = jax.jit(lambda a, b: contract('~Wa,Wb->Wab', a, b))
        self.assertEqual(g(np.ones((1, 2)), np.ones((3, 4))).shape, (3, 2, 4))


def scan_literal_jet_call_sites():
    """The subscripts of every ``jet_contract(<string literal>, ...)`` call in the library (whitespace
    stripped). Self-maintaining: a new call site is swept the moment it is written."""
    strings = set()
    for path in sorted(LIBRARY_ROOT.rglob('*.py')):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            fname = node.func.attr if isinstance(node.func, ast.Attribute) else (
                node.func.id if isinstance(node.func, ast.Name) else None)
            first = node.args[0]
            if fname == 'jet_contract' and isinstance(first, ast.Constant) and isinstance(first.value, str):
                strings.add(first.value.replace(' ', ''))
    return strings


class TestJetLiteralsStayInJetContract(unittest.TestCase):
    """The two guards of leaving the ``jet_contract`` literals out of ``scan_vocabulary``: (i) a grouped string
    literal of the library that names the jet group ``P`` is the first argument of a ``jet_contract`` call (so no
    such string reaches ``contract`` unswept); (ii) every literal of a ``jet_contract`` call is in
    ``_jet_contract_cases.STRINGS`` but for its ``~`` marks (so the case file stays the list of what the library
    writes)."""

    def test_every_P_literal_is_a_jet_contract_literal(self):
        found = set()
        for path in sorted(LIBRARY_ROOT.rglob('*.py')):
            tree = ast.parse(path.read_text())
            jet_literals = _jet_contract_literals(tree)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    s = node.value.replace(' ', '')
                    if SUBS_RE.match(s) and 'P' in s:
                        found.add(s)
                        with self.subTest(site='%s:%d' % (path.relative_to(LIBRARY_ROOT), node.lineno), subs=s):
                            self.assertIn(id(node), jet_literals)
        # The floor: the scan finds exactly the jet_contract literals. A filter that reads another letter than the
        # jet group finds none, and the loop above would pass with nothing checked (M0).
        self.assertEqual(scan_literal_jet_call_sites(), found)

    def test_no_literal_names_the_retired_J(self):
        """The jet group was ``J`` until M0 (2026-11-22). ``jet_contract`` refuses a ``J`` string, but ``contract``
        takes any letter as a group, so a stale ``J`` string handed to it would run. No grouped string of the
        library names ``J``."""
        stale, scanned = [], 0
        for path in sorted(LIBRARY_ROOT.rglob('*.py')):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    s = node.value.replace(' ', '')
                    if SUBS_RE.match(s):
                        scanned += 1
                        if 'J' in s:
                            stale.append('%s:%d %s' % (path.relative_to(LIBRARY_ROOT), node.lineno, s))
        self.assertGreater(scanned, 100, 'the scan found suspiciously few subscripts')
        self.assertEqual([], stale)

    def test_every_jet_contract_literal_is_in_the_cases(self):
        strings = {string for _, string in jet_cases.ALL_STRINGS}
        for literal in sorted(scan_literal_jet_call_sites()):
            with self.subTest(literal=literal):
                self.assertIn(literal.replace('~', ''), strings)       # the cases are written without the marks


class TestJetContractDerivedStrings(unittest.TestCase):
    """``jet_contract`` carries a term out with ``contract`` calls on slices of the jet axes, each on a string
    it DERIVES from its literal: the literal itself, or the literal with ``P`` deleted from the operands taken
    one coefficient at a time. Recorded by spying on ``contract``, over the 29 strings of the sampling terms
    and every literal ``jet_contract`` call site in the library, with three records (``P = 0, 1, 2``: no jets,
    one jet variable at the jet shape ``(2,)``, two at ``(1, 2)``), the operand shapes the library gives each
    string, under both forms over the orders. For every recorded call:

    - the string is a valid grouped string of the dialect, and is the literal with the jet group deleted from
      zero or more INPUT terms (the output is the literal's);
    - it is handed the length of every group it names, and of no other (``contract`` raises on a length whose
      group is not in its string), so no split is ever inferred;
    - the result is the definition's (the loop oracle of this file, on the operands as handed over).
    """

    @staticmethod
    def _group_shapes(made, operands, lens):
        """group letter -> shape, read off the operands a recorded call was handed."""
        shapes = {}
        for term, op in zip(made.replace('~', '').split('->')[0].split(','), operands):
            pos = 0
            for ch in term:
                if ch.isupper():
                    here = op.shape[pos:pos + lens['len_' + ch]]       # a marked operand may have 1s there
                    shapes[ch] = tuple(old if new == 1 else new for old, new in zip(shapes.get(ch, here), here))
                    pos += lens['len_' + ch]
                else:
                    pos += 1
        return shapes

    @staticmethod
    def _library_shapes(literal, order):
        """The jet sizes the library gives this literal (``jet_cases.library_shapes``), or full jets for a
        literal of a call site that is not among the 29."""
        family = next((f for f, s in jet_cases.ALL_STRINGS if s == literal), None)
        if family is None:
            return [('full', {p: jet_cases.box_of(order) for p in jet_cases.jet_operands(literal)}, order)]
        return jet_cases.library_shapes(family, literal, order)

    def test_every_derived_string_is_a_valid_contract_string(self):
        rng = np.random.default_rng(0)
        literals = sorted({string for _, string in jet_cases.ALL_STRINGS} | scan_literal_jet_call_sites())
        self.assertGreaterEqual(len(literals), 29)
        derived = set()
        for literal in literals:
            terms, out = literal.split('->')[0].split(','), literal.split('->')[1]
            for order, form in itertools.product(((), (2,), (1, 2)), ('scan', 'loop')):
                shape_of = dict(W=(3,), K=(2,) if 'K' in literal else (), C=(2,))
                for label, sizes, out_order in (self._library_shapes(literal, order) if order else [('', {}, ())]):
                    arrays = jet_cases.build(literal.replace('~', ''), sizes, shape_of, rng)
                    record = contractions.GroupLengths(P=len(out_order), W=1, K=len(shape_of['K']), C=1)
                    with unittest.mock.patch.object(contractions, 'contract', wraps=contract) as spy:
                        contractions.jet_contract(literal, *arrays, lens=record, order=out_order, over_orders=form)
                    self.assertGreaterEqual(spy.call_count, 1)
                    for call in spy.call_args_list:
                        made, operands = call.args[0], call.args[1:]
                        lens = {key: value for key, value in call.kwargs.items() if key != 'first'}
                        with self.subTest(literal=literal, order=order, shapes=label, form=form, made=made):
                            self.assertTrue(SUBS_RE.match(made))
                            made_terms, made_out = made.split('->')[0].split(','), made.split('->')[1]
                            self.assertEqual(out, made_out)
                            self.assertEqual(len(terms), len(made_terms))
                            for term, made_term in zip(terms, made_terms):
                                self.assertIn(made_term, (term, term.replace('P', '')))
                            self.assertEqual({'len_' + g for g in groups_of(made)}, set(lens))
                            for g in groups_of(made):
                                self.assertEqual(getattr(record, g), lens['len_' + g])
                            shapes = self._group_shapes(made, operands, lens)
                            ref = loop_oracle(made, operands, shapes)
                            got = contract(made, *operands, **lens)
                            self.assertEqual(got.shape, ref.shape)
                            self.assertTrue(np.allclose(got, ref, rtol=1e-10, atol=1e-12))
                            derived.add(made)
        # Every literal is handed over as written (with no jets, and for the rides). Of the 29 strings of the
        # sampling terms, 21 multiply jets (the products and the readouts); the 5 V readouts fold their pair on
        # the literal itself, and the other 16 give 24 distinct strings with P deleted from one operand: one per
        # mu and per eta string and two per nu string, but for the two strings where a full leaf ties with the side and
        # K decides who carries (a leaf of two slots is always taken one coefficient at a time): two for the mu string
        # with K on the leaf, one for the nu string with K on nu; two per H string (with a leaf of two slots the pair is mu and nu, with a full leaf mu and the
        # leaf). P10's six readouts that keep W add the three V (folded on the literal) and 6 strings from the
        # three H, two each: 30. The three strings of an end bond are products or a readout of two jets: one each, 33.
        self.assertEqual(set(literals), derived & set(literals))
        from_the_29 = {made for made in derived - set(literals)
                       if any(made.replace('P', '') == string.replace('P', '') for _, string in jet_cases.ALL_STRINGS)}
        self.assertEqual(33, len(from_the_29))

    def test_the_literal_call_sites_pass_the_record_the_form_and_the_first_pairs(self):
        """Every ``jet_contract`` call site in the library passes ``lens=``, ``over_orders=`` and ``first_pairs=``
        by keyword (the last has a default, so a site without it would drop the caller's table without a word)."""
        for path in sorted(LIBRARY_ROOT.rglob('*.py')):
            for node in ast.walk(ast.parse(path.read_text())):
                if not isinstance(node, ast.Call):
                    continue
                fname = node.func.attr if isinstance(node.func, ast.Attribute) else (
                    node.func.id if isinstance(node.func, ast.Name) else None)
                if fname != 'jet_contract':
                    continue
                with self.subTest(site='%s:%d' % (path.relative_to(LIBRARY_ROOT), node.lineno)):
                    self.assertTrue({'lens', 'over_orders', 'first_pairs'} <= {kw.arg for kw in node.keywords})


if __name__ == '__main__':
    unittest.main()
