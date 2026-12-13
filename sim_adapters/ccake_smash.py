"""Adapter for SMASH particle lists of an event-by-event 3+1D hybrid chain
(initial condition -> CCAKE hydrodynamics -> particlizer -> SMASH).

Layout read (one directory per set = design point, one per hydro event)::

    <data_root>/<set>/<event dir>/particle_lists_transport.oscar   # variant "transport"
    <data_root>/<set>/<event dir>/particle_lists_decays.oscar      # variant "decays"

Each file holds the oversamples of one hydro event as blocks ::

    # event <i> out <N>
    <N particle lines>
    # event <i> end 0 impact ...

with 14 whitespace-separated columns per particle ::

    pdg  t_last  t_final  x  y  z  E  px  py  pz  ncoll  proc_type  mother1  mother2

(a custom text output, not standard OSCAR2013: no mass, charge or id
columns).  Only ``pdg`` and the momentum are used here; energies and
rapidities are computed from the momentum and the pole mass of the species,
because the printed energy has six significant digits only.

Final state
-----------
The files are after strong decays, without weak decays, which is the
convention of the analysis.  Two species are left undecayed by SMASH that
the analysis needs decayed, and the adapter decays them itself:

- Sigma0 -> Lambda gamma (100 %, two-body, isotropic);
- eta -> pi+ pi- pi0 (22.9 %) and pi+ pi- gamma (4.2 %), flat three-body
  phase space.  The other eta decays give no charged hadrons and the eta is
  dropped (pi0 and photons are not binned).

K0 and K0bar are each counted as a K0_S with probability 1/2 (PDG 310
grid).  The random numbers of these steps are seeded per (seed, event id,
oversample), so that a file always gives the same container.

Particles binned: every particle with a PDG id of ``STABLE``; an id outside
that table is refused (:class:`FormatError`), never guessed.

Container (3D, soft-sector-data-curation ``docs/sim_interface.md``)
------------------------------------------------------------------
``{"species": {pdg: grid}, "combined": grid, "meta": {...}}``: the combined
grid holds all charged hadrons on (eta, pT), each species grid one PDG id
on (y, pT).  ``Qn[..., 0]`` are counts and ``Qn[..., n]`` the sums of
exp(i n phi), n = 1 .. n_harm, all summed over the oversamples of the hydro
event (``nsamples`` of them).  Particles outside the grid are not binned
(their number is in ``meta``).

Femtoscopy (option ``hbt``)
---------------------------
With ``hbt: true`` (or a dict of ``y_edges``, ``kt_edges``, ``n_phi``,
``q_magnitudes``) the container carries the pair sums of like-sign pions
(``"hbt"``, the 3D block of the analysis' ``analysis/hbt.py``): for each
pion charge, rapidity bin, single-particle pT bin and lab azimuth bin,

    S(q) = sum_i exp(i (q_out a_i + q_side b_i + q_long c_i) / hbarc)

over the pions of all oversamples of the hydro event, at 13 directions x 20
magnitudes of q, with each pion in its own LCMS: a = x_out - beta_T t',
b = x_side, c = z' (t', z' boosted along z with beta = p_z / E).  These are
invariant under free streaming, so the positions at the end of the SMASH
run (columns 3-6) are used.  ``num`` = |S|^2 - N and ``pairs`` = N (N - 1),
summed over the species of each row (pi+, pi-, both).  The pions of the
adapter's own eta decays start at the eta's end-of-run position, far from
the source (cτ of the eta is 1.5e5 fm): they belong to the halo.

Inclusive protons (variants ``<variant>_feeddown``)
--------------------------------------------------
Some measurements keep the protons of weak decays (STAR's inclusive p and
pbar of the beam energy scan).  For those, each variant has a companion
``<variant>_feeddown`` whose 2212 and -2212 grids hold, in addition, the
protons of

- Lambda -> p pi- (63.9 %), with the Lambda of the Sigma0 above;
- Sigma+ -> p pi0 (51.57 %);
- Xi- -> Lambda pi- (99.887 %) and Xi0 -> Lambda pi0 (99.524 %);
- Omega- -> Lambda K- (67.8 %), Xi0 pi- (23.6 %), Xi- pi0 (8.6 %),

and the charge conjugates, the daughters decaying in turn (two-body,
isotropic).  Every such proton is counted, wherever its parent decays: an
upper bound for an experiment that selects on the distance of closest
approach.  All other grids, the charged-hadron grid and the femtoscopy
sums are those of the base variant (no weak decays): only the proton grids
differ.  The decay protons are binned from a second pass over the files,
cached separately, so the base variant's cache is not touched.

Binning a file takes a few seconds; the result is cached per file under
``cache_dir`` (compressed ``.npz``), keyed on the file's size and
modification time, the grid, the seed and ``CACHE_VERSION``.

Imports numpy only.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

API_VERSION = 1
__version__ = "0.3.0"
CACHE_VERSION = 2

COMBINED = 9999          # key of the charged-hadron grid in the per-file results

# Final-state ids the files may hold: pdg -> (mass [GeV], charge).  Masses
# are the pole masses of the SMASH particle table of the runs.
_BASE = {
    211: (0.138, 1), 111: (0.138, 0), 321: (0.494, 1), 311: (0.494, 0),
    221: (0.548, 0), 2212: (0.938, 1), 2112: (0.938, 0), 3122: (1.116, 0),
    3222: (1.189, 1), 3212: (1.189, 0), 3112: (1.189, -1),
    3322: (1.318, 0), 3312: (1.318, -1), 3334: (1.672, -1),
}
_SELF_CONJUGATE = (111, 221)
STABLE = {22: (0.0, 0)}
for _p, (_m, _q) in _BASE.items():
    STABLE[_p] = (_m, _q)
    if _p not in _SELF_CONJUGATE:
        STABLE[-_p] = (_m, -_q)

DEFAULT_SPECIES = (211, -211, 321, -321, 2212, -2212, 3122, -3122,
                   3312, -3312, 3334, -3334, 310)

ETA_BR = ((0.229, (211, -211, 111)), (0.042, (211, -211, 22)))

# Weak decays that end in a proton: parent -> ((branching fraction, (baryon, meson)), ...).
WEAK_TO_PROTON = {
    3334: ((0.678, (3122, -321)), (0.236, (3322, -211)), (0.086, (3312, 111))),
    3312: ((0.99887, (3122, -211)),),
    3322: ((0.99524, (3122, 111)),),
    3222: ((0.5157, (2212, 111)),),
    3122: ((0.639, (2212, -211)),),
}

VARIANT_FILES = {"transport": "particle_lists_transport.oscar",
                 "decays": "particle_lists_decays.oscar"}

DEFAULT_PT_EDGES = np.round(np.concatenate([
    np.arange(0.0, 3.0, 0.05), np.arange(3.0, 4.0, 0.2),
    np.arange(4.0, 6.0, 0.5), [6.0, 8.0, 10.0]]), 10)

_OUT_RE = re.compile(rb"^# event (\d+) out (\d+)", re.M)
_END_RE = re.compile(rb"^# event (\d+) end", re.M)


class FormatError(ValueError):
    """A particle-list file that is not in the format described above."""


# ── reading ─────────────────────────────────────────────────────────────────

def read_particle_lists(path, columns=(0, 7, 8, 9)) -> tuple[np.ndarray, np.ndarray]:
    """``(rows, counts)``: the chosen columns of every particle line, and the
    number of particles of each oversample (in file order).

    Raises :class:`FormatError` for a truncated or inconsistent file.
    """
    raw = Path(path).read_bytes()
    counts = np.array([int(n) for _, n in _OUT_RE.findall(raw)], dtype=np.int64)
    n_end = len(_END_RE.findall(raw))
    if counts.size == 0:
        raise FormatError(f"{path}: no '# event <i> out <N>' block")
    if n_end != counts.size:
        raise FormatError(f"{path}: {counts.size} event blocks opened, {n_end} closed (truncated?)")
    try:
        rows = np.loadtxt(io.BytesIO(raw), comments="#", usecols=columns, ndmin=2)
    except ValueError as e:
        raise FormatError(f"{path}: {e}") from None
    if rows.shape[0] != counts.sum():
        raise FormatError(f"{path}: {rows.shape[0]} particle lines, headers announce {counts.sum()}")
    if not np.isfinite(rows).all():
        raise FormatError(f"{path}: non-finite values")
    return rows, counts


# ── decays ──────────────────────────────────────────────────────────────────

def _isotropic(rng, n):
    c = rng.uniform(-1.0, 1.0, n)
    s = np.sqrt(1.0 - c * c)
    f = rng.uniform(0.0, 2.0 * np.pi, n)
    return np.stack([s * np.cos(f), s * np.sin(f), c], axis=1)


def _q(M, m1, m2):
    """Momentum of the daughters of M -> m1 m2 in the rest frame of M."""
    lam = (M * M - (m1 + m2) ** 2) * (M * M - (m1 - m2) ** 2)
    return np.sqrt(np.maximum(lam, 0.0)) / (2.0 * M)


def _boost(p, e, P, M):
    """Momenta ``p`` (energies ``e``) in the rest frame of a parent of
    momentum ``P`` and mass ``M``, boosted to the frame of ``P``."""
    E = np.sqrt(M * M + (P * P).sum(axis=1))
    pP = (p * P).sum(axis=1)
    return p + P * ((pP / (E + M) + e) / M)[:, None]


def two_body(rng, P, M, m1, m2):
    """Momenta of the daughters of an isotropic decay M -> m1 m2."""
    n = len(P)
    q = _q(M, m1, m2)
    k = q * _isotropic(rng, n)
    return (_boost(k, np.full(n, np.hypot(q, m1)), P, M),
            _boost(-k, np.full(n, np.hypot(q, m2)), P, M))


def three_body(rng, P, M, m1, m2, m3):
    """Momenta of the daughters of M -> m1 m2 m3, flat in phase space."""
    n = len(P)
    lo, hi = m1 + m2, M - m3
    grid = np.linspace(lo, hi, 2001)[1:-1]
    wmax = 1.02 * (_q(M, grid, m3) * _q(grid, m1, m2)).max()
    m12 = np.empty(n)
    todo = np.arange(n)
    while todo.size:
        x = rng.uniform(lo, hi, todo.size)
        ok = rng.uniform(0.0, wmax, todo.size) < _q(M, x, m3) * _q(x, m1, m2)
        m12[todo[ok]] = x[ok]
        todo = todo[~ok]
    q3 = _q(M, m12, m3)
    k3 = q3[:, None] * _isotropic(rng, n)
    p3 = _boost(k3, np.hypot(q3, m3), P, M)
    P12 = _boost(-k3, np.hypot(q3, m12), P, M)
    q1 = _q(m12, m1, m2)
    k1 = q1[:, None] * _isotropic(rng, n)
    return (_boost(k1, np.hypot(q1, m1), P12, m12),
            _boost(-k1, np.hypot(q1, m2), P12, m12), p3)


def finalize(pdg, p, rng, x=None):
    """Final state of one oversample: Sigma0 and eta decayed, K0/K0bar -> K0_S
    with probability 1/2 (the others keep their id and are not binned).

    ``x`` (optional, [n, 4]: t, x, y, z): the daughters get the position of
    their parent; returned as a third array.
    """
    pdg = pdg.copy()
    out_pdg, out_p, out_x = [], [], []
    for s in (3212, -3212):
        sel = pdg == s
        if sel.any():
            lam, _ = two_body(rng, p[sel], STABLE[3212][0], STABLE[3122][0], 0.0)
            out_pdg.append(np.full(len(lam), 3122 if s > 0 else -3122))
            out_p.append(lam)
            if x is not None:
                out_x.append(x[sel])
            pdg[sel] = 0
    sel = np.flatnonzero(pdg == 221)
    if sel.size:
        u = rng.uniform(size=sel.size)
        lo = 0.0
        for br, daughters in ETA_BR:
            ch = sel[(u >= lo) & (u < lo + br)]
            lo += br
            if ch.size:
                ms = [STABLE[d][0] for d in daughters]
                for d, pd in zip(daughters, three_body(rng, p[ch], STABLE[221][0], *ms)):
                    if STABLE[d][1]:                    # pi0 and gamma are not binned
                        out_pdg.append(np.full(len(pd), d))
                        out_p.append(pd)
                        if x is not None:
                            out_x.append(x[ch])
        pdg[sel] = 0
    k0 = np.flatnonzero(np.abs(pdg) == 311)
    if k0.size:
        pdg[k0[rng.uniform(size=k0.size) < 0.5]] = 310
    keep = pdg != 0
    res = (np.concatenate([pdg[keep]] + out_pdg), np.concatenate([p[keep]] + out_p))
    if x is not None:
        res += (np.concatenate([x[keep]] + out_x),)
    return res


def feeddown_protons(pdg, p, rng):
    """Protons of the weak decays of ``WEAK_TO_PROTON`` (and antiprotons of
    the charge conjugates) of a final state ``pdg``, ``p``: (ids, momenta)."""
    out_pdg, out_p = [], []
    for sign in (1, -1):
        pool = {}
        for parent, channels in WEAK_TO_PROTON.items():        # parents before their daughters
            P = np.concatenate([p[pdg == sign * parent]] + pool.pop(parent, []))
            if not len(P):
                continue
            u = rng.uniform(size=len(P))
            lo = 0.0
            for br, (baryon, meson) in channels:
                ch = (u >= lo) & (u < lo + br)
                lo += br
                if ch.any():
                    k, _ = two_body(rng, P[ch], STABLE[parent][0], STABLE[baryon][0], STABLE[abs(meson)][0])
                    if baryon == 2212:
                        out_pdg.append(np.full(len(k), sign * 2212))
                        out_p.append(k)
                    else:
                        pool.setdefault(baryon, []).append(k)
    if not out_p:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 3))
    return np.concatenate(out_pdg), np.concatenate(out_p)


# ── femtoscopy sums ─────────────────────────────────────────────────────────

HBARC = 0.1973269804          # GeV fm
HBT_SPECIES = (211, -211)
HBT_ROWS = ((1, 0), (0, 1), (1, 1))
HBT_DEFAULTS = {
    "y_edges": (-1.0, -0.5, 0.0, 0.5, 1.0),
    "kt_edges": (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60,
                 0.70, 0.75, 0.80, 1.00, 1.50, 2.00),
    "n_phi": 12,
    "q_magnitudes": (0.005, 0.015, 0.025, 0.035, 0.045, 0.055, 0.065, 0.075, 0.085, 0.095,
                     0.12, 0.14, 0.16, 0.18, 0.20, 0.23, 0.26, 0.30, 0.40, 0.50),
}


def lebedev_half_directions():
    """13 directions of half of the 26-point Lebedev rule (3 axes, 6 face
    diagonals, 4 body diagonals) and their full-sphere weights (sum 1/2);
    the order of the iEBE-MUSIC chain's standard output."""
    s2, s3 = 1 / np.sqrt(2), 1 / np.sqrt(3)
    d = [(1, 0, 0), (0, 1, 0), (0, 0, 1),
         (s2, s2, 0), (s2, -s2, 0), (s2, 0, s2), (s2, 0, -s2), (0, s2, s2), (0, s2, -s2),
         (s3, s3, s3), (s3, s3, -s3), (s3, -s3, s3), (s3, -s3, -s3)]
    w = [1 / 21] * 3 + [4 / 105] * 6 + [27 / 840] * 4
    return np.array(d, dtype=float), np.array(w)


def q_points(mags):
    """q [nq, 3] (out, side, long; q[i * n_mag + k] = mag[k] dir[i]), the d^3q
    weight of each point and the shell edges (midway between magnitudes)."""
    m = np.asarray(mags, dtype=float)
    mid = 0.5 * (m[1:] + m[:-1])
    edges = np.concatenate([[0.0], mid, [m[-1] + (m[-1] - mid[-1])]])
    d, w = lebedev_half_directions()
    vol = 4 * np.pi / 3 * (edges[1:] ** 3 - edges[:-1] ** 3)
    return {"q": (m[None, :, None] * d[:, None, :]).reshape(-1, 3),
            "q_weight": (w[:, None] * vol[None, :]).reshape(-1),
            "q_directions": d, "q_magnitudes": m, "q_shell_edges": edges}


def lcms_coordinates(p, x, mass):
    """(a, b, c) = (x_out - beta_T t', x_side, z') of particles of momentum
    ``p`` [n, 3] at ``x`` [n, 4] (t, x, y, z), each in its own LCMS."""
    pt = np.hypot(p[:, 0], p[:, 1])
    mt = np.hypot(pt, mass)
    e = np.hypot(mt, p[:, 2])
    bl, g = p[:, 2] / e, e / mt
    t, z = x[:, 0], x[:, 3]
    tp, zp = g * (t - bl * z), g * (z - bl * t)
    xo = (x[:, 1] * p[:, 0] + x[:, 2] * p[:, 1]) / pt
    xs = (x[:, 2] * p[:, 0] - x[:, 1] * p[:, 1]) / pt
    return np.stack([xo - pt / mt * tp, xs, zp], axis=1)


def hbt_sums(pdg, p, x, hcfg, chunk=20000) -> dict:
    """``num`` [R, Y, K, F, nq], ``pairs`` [R, Y, K, F], ``N`` [Sp, Y, K, F] of
    the like-sign pions of one hydro event (all its oversamples together)."""
    ye, ke = np.asarray(hcfg["y_edges"]), np.asarray(hcfg["kt_edges"])
    nf = int(hcfg["n_phi"])
    q = q_points(hcfg["q_magnitudes"])["q"]
    ny, nk, nq = len(ye) - 1, len(ke) - 1, len(q)
    mass = STABLE[211][0]
    sel = np.abs(pdg) == 211
    pdg, p, x = pdg[sel], p[sel], x[sel]
    pt = np.hypot(p[:, 0], p[:, 1])
    y = np.arcsinh(p[:, 2] / np.hypot(pt, mass))
    iy = np.searchsorted(ye, y, side="right") - 1
    ik = np.searchsorted(ke, pt, side="right") - 1
    phi = np.arctan2(p[:, 1], p[:, 0])
    iphi = np.minimum(((phi + np.pi) / (2 * np.pi) * nf).astype(np.int64), nf - 1)
    ok = (iy >= 0) & (iy < ny) & (ik >= 0) & (ik < nk)
    isp = (pdg < 0).astype(np.int64)
    cell = (((isp * ny + iy) * nk + ik) * nf + iphi)[ok]
    abc = lcms_coordinates(p[ok], x[ok], mass)
    n_cell = 2 * ny * nk * nf
    order = np.argsort(cell, kind="stable")
    cell, abc = cell[order], abc[order]
    N = np.bincount(cell, minlength=n_cell).astype(np.float64)
    S = np.zeros((n_cell, nq), dtype=np.complex128)
    qh = q.T / HBARC
    for s in range(0, len(cell), chunk):
        c = cell[s:s + chunk]
        ph = np.exp(1j * (abc[s:s + chunk] @ qh))
        starts = np.flatnonzero(np.r_[True, c[1:] != c[:-1]])
        S[c[starts]] += np.add.reduceat(ph, starts, axis=0)
    shape = (2, ny, nk, nf)
    N = N.reshape(shape)
    num_s = (np.abs(S) ** 2).reshape(shape + (nq,)) - N[..., None]
    rows = np.array(HBT_ROWS, dtype=float)
    return {"num": np.einsum("rs,s...->r...", rows, num_s).astype(np.float32),
            "pairs": np.einsum("rs,s...->r...", rows, N * (N - 1.0)),
            "N": N}


# ── binning ─────────────────────────────────────────────────────────────────

def _grid_config(pt_edges, eta_edges, y_edges, n_harm, species, seed, hbt=None):
    return {"hbt": hbt,
            "pt_edges": [float(x) for x in pt_edges], "eta_edges": [float(x) for x in eta_edges],
            "y_edges": [float(x) for x in y_edges], "n_harm": int(n_harm),
            "species": [int(s) for s in species], "seed": int(seed),
            "cache_version": CACHE_VERSION}


def _accumulate(rap, pt, phi, et, rap_edges, pt_edges, n_harm):
    n_r, n_p = len(rap_edges) - 1, len(pt_edges) - 1
    ir = np.searchsorted(rap_edges, rap, side="right") - 1
    ip = np.searchsorted(pt_edges, pt, side="right") - 1
    ok = (ir >= 0) & (ir < n_r) & (ip >= 0) & (ip < n_p)
    cell = (ir[ok] * n_p + ip[ok])
    pt, phi, et = pt[ok], phi[ok], et[ok]
    size = n_r * n_p
    qn = np.zeros((size, n_harm + 1), dtype=np.complex128)
    qn[:, 0] = np.bincount(cell, minlength=size)
    for n in range(1, n_harm + 1):
        qn[:, n] = (np.bincount(cell, weights=np.cos(n * phi), minlength=size)
                    + 1j * np.bincount(cell, weights=np.sin(n * phi), minlength=size))
    shape = (n_r, n_p)
    return {"Qn": qn.reshape(n_r, n_p, n_harm + 1).astype(np.complex64),
            "sum_pt": np.bincount(cell, weights=pt, minlength=size).reshape(shape),
            "sum_pt2": np.bincount(cell, weights=pt * pt, minlength=size).reshape(shape),
            "sum_ET": np.bincount(cell, weights=et, minlength=size).reshape(shape),
            "outside": int((~ok).sum())}


def bin_file(path, event_id, cfg) -> dict:
    """Grids of one particle-list file: ``{pdg or COMBINED: {...}, 'nsamples', ...}``."""
    hcfg = cfg.get("hbt")
    rows, counts = read_particle_lists(path, (0, 7, 8, 9) + ((2, 3, 4, 5) if hcfg else ()))
    pdg_all = np.rint(rows[:, 0]).astype(np.int64)
    unknown = np.setdiff1d(np.unique(pdg_all), list(STABLE))
    if unknown.size:
        raise FormatError(f"{path}: PDG ids not in the final-state table: {unknown.tolist()}")
    p_all = rows[:, 1:4]
    x_all = rows[:, 4:8] if hcfg else None
    pdgs, ps, xs = [], [], []
    start = 0
    for i, n in enumerate(counts):
        rng = np.random.default_rng([cfg["seed"], int(event_id), i])
        sl = slice(start, start + n)
        res = finalize(pdg_all[sl], p_all[sl], rng, None if x_all is None else x_all[sl])
        pdgs.append(res[0])
        ps.append(res[1])
        if hcfg:
            xs.append(res[2])
        start += n
    pdg, p = np.concatenate(pdgs), np.concatenate(ps)

    ids = np.array(sorted(list(STABLE) + [310]))
    table = {**STABLE, 310: STABLE[311]}
    idx = np.searchsorted(ids, pdg)
    mass = np.array([table[i][0] for i in ids])[idx]
    charge = np.array([table[i][1] for i in ids])[idx]
    pt = np.hypot(p[:, 0], p[:, 1])
    phi = np.arctan2(p[:, 1], p[:, 0])
    pz = p[:, 2]
    eta = np.arcsinh(pz / np.maximum(pt, 1e-12))
    y = np.arcsinh(pz / np.hypot(pt, mass))
    et = np.hypot(pt, mass) * np.cosh(y) / np.cosh(eta)        # E sin(theta)

    pe, ee, ye = (np.asarray(cfg[k]) for k in ("pt_edges", "eta_edges", "y_edges"))
    nh = cfg["n_harm"]
    ch = charge != 0
    out = {COMBINED: _accumulate(eta[ch], pt[ch], phi[ch], et[ch], ee, pe, nh)}
    for s in cfg["species"]:
        m = pdg == s
        out[s] = _accumulate(y[m], pt[m], phi[m], et[m], ye, pe, nh)
    if hcfg:
        out["hbt"] = hbt_sums(pdg, p, np.concatenate(xs), hcfg)
    out["nsamples"] = int(counts.size)
    out["cent_mult"] = float((ch & (np.abs(eta) < 0.5)).sum()) / counts.size
    out["n_particles_read"] = int(rows.shape[0])
    return out


def bin_feeddown(path, event_id, cfg) -> dict:
    """Grids of the weak-decay protons of one file: ``{2212: {...}, -2212: {...}, ...}``.

    The final state is rebuilt with the seeds of :func:`bin_file`, so the
    Lambda of the Sigma0 decays are the ones binned there."""
    rows, counts = read_particle_lists(path, (0, 7, 8, 9))
    pdg_all = np.rint(rows[:, 0]).astype(np.int64)
    unknown = np.setdiff1d(np.unique(pdg_all), list(STABLE))
    if unknown.size:
        raise FormatError(f"{path}: PDG ids not in the final-state table: {unknown.tolist()}")
    pdgs, ps = [], []
    start = 0
    for i, n in enumerate(counts):
        sl = slice(start, start + n)
        fpdg, fp = finalize(pdg_all[sl], rows[sl, 1:4], np.random.default_rng([cfg["seed"], int(event_id), i]))
        a, b = feeddown_protons(fpdg, fp, np.random.default_rng([cfg["seed"], int(event_id), i, 1]))
        pdgs.append(a)
        ps.append(b)
        start += n
    pdg, p = np.concatenate(pdgs), np.concatenate(ps)
    mass = STABLE[2212][0]
    pt = np.hypot(p[:, 0], p[:, 1])
    phi = np.arctan2(p[:, 1], p[:, 0])
    eta = np.arcsinh(p[:, 2] / np.maximum(pt, 1e-12))
    y = np.arcsinh(p[:, 2] / np.hypot(pt, mass))
    et = np.hypot(pt, mass) * np.cosh(y) / np.cosh(eta)
    pe, ye = np.asarray(cfg["pt_edges"]), np.asarray(cfg["y_edges"])
    out = {}
    for s in (2212, -2212):
        m = pdg == s
        out[s] = _accumulate(y[m], pt[m], phi[m], et[m], ye, pe, cfg["n_harm"])
    out["nsamples"] = int(counts.size)
    out["cent_mult"] = 0.0
    out["n_particles_read"] = int(rows.shape[0])
    return out


# ── cache ───────────────────────────────────────────────────────────────────

def _signature(path: Path, cfg: dict) -> str:
    st = path.stat()
    return json.dumps({"size": st.st_size, "mtime_ns": st.st_mtime_ns, "cfg": cfg}, sort_keys=True)


def _save(cache: Path, res: dict, sig: str):
    arrays = {"signature": np.array(sig), "nsamples": res["nsamples"],
              "cent_mult": res["cent_mult"], "n_particles_read": res["n_particles_read"]}
    for key, g in res.items():
        if isinstance(g, dict):
            for k, v in g.items():
                arrays[f"{key}/{k}"] = v
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, cache)


def _load(cache: Path, sig: str):
    try:
        with np.load(cache) as z:
            if str(z["signature"]) != sig:
                return None
            res = {"nsamples": int(z["nsamples"]), "cent_mult": float(z["cent_mult"]),
                   "n_particles_read": int(z["n_particles_read"])}
            for name in z.files:
                if "/" in name:
                    key, k = name.split("/")
                    v = z[name]
                    key = key if key == "hbt" else int(key)
                    res.setdefault(key, {})[k] = int(v) if k == "outside" else v
            return res
    except Exception:
        return None


def _worker(args):
    path, event_id, cfg, cache = args
    path = Path(path)
    try:
        sig = _signature(path, cfg)
        if cache is not None:
            res = _load(Path(cache), sig)
            if res is not None:
                return event_id, res, None
        res = (bin_feeddown if cfg.get("feeddown") else bin_file)(path, event_id, cfg)
        if cache is not None:
            _save(Path(cache), res, sig)
        return event_id, res, None
    except (FormatError, OSError) as e:
        return event_id, None, str(e)


# ── simulation object ───────────────────────────────────────────────────────

class Simulation:
    """Sets of hydro events under one data root (one collision system).

    Options (``adapter.options`` of the package manifest):

    ``sets``
        ``{design point: set directory}`` relative to ``data_root``.
    ``variants``
        ``{variant: file name}`` inside an event directory (default: the
        transport and decays lists); the first is the default variant.
    ``proton_feeddown``
        ``{variant: base variant}``: variants whose proton and antiproton
        grids include weak-decay protons (default: ``<v>_feeddown`` for
        every variant ``v``; ``{}`` for none).  See the module docstring.
    ``event_pattern``
        Regular expression of the event directories; its group 1 is the
        event id (default ``AMPT_evt(\\d+)$``).
    ``species``
        PDG ids of the species grids (310: K0_S from K0 and K0bar).
    ``pt_edges``, ``eta_max``/``eta_step``, ``y_max``/``y_step``, ``n_harm``
        The grids (defaults: 0-10 GeV, |eta| < 6 and |y| < 5 in steps of
        0.1, harmonics 1-10).
    ``hbt``
        ``true`` or a dict overriding ``HBT_DEFAULTS``: add the femtoscopy
        pair sums of like-sign pions (see the module docstring).
    ``anchor``
        Centrality anchor of every design point, e.g. ``{f: 0.05}`` for a
        sample that is the most central 5 % of the cross section.
    ``cache_dir``
        Where binned files are cached (default ``<package_dir>/cache``;
        ``null`` disables the cache).
    ``seed``, ``workers``, ``max_events``
        Seed of the decays; number of processes; read at most that many
        events (tests).
    """

    def __init__(self, data_root, package_dir=None, *, sets, variants=None,
                 proton_feeddown=None, event_pattern=r"AMPT_evt(\d+)$", species=DEFAULT_SPECIES,
                 pt_edges=None, eta_max=6.0, eta_step=0.1, y_max=5.0, y_step=0.1,
                 n_harm=10, hbt=None, anchor=None, cache_dir="cache", seed=20260101,
                 workers=None, max_events=None):
        self.data_root = Path(data_root)
        self.package_dir = Path(package_dir) if package_dir is not None else None
        self.sets = {int(k): str(v) for k, v in dict(sets).items()}
        self.variants = dict(variants) if variants else dict(VARIANT_FILES)
        self.feeddown = ({f"{v}_feeddown": v for v in self.variants} if proton_feeddown is None
                         else {str(k): str(v) for k, v in dict(proton_feeddown).items()})
        bad = [k for k, v in self.feeddown.items() if v not in self.variants or k in self.variants]
        if bad:
            raise ValueError(f"proton_feeddown {bad}: a new name for each, based on one of {list(self.variants)}")
        self.event_re = re.compile(event_pattern)
        unknown = [s for s in species if int(s) != 310 and int(s) not in STABLE]
        if unknown:
            raise ValueError(f"species not in the final-state table: {unknown}")
        pe = DEFAULT_PT_EDGES if pt_edges is None else np.asarray(pt_edges, dtype=float)
        if np.any(np.diff(pe) <= 0):
            raise ValueError("pt_edges must increase")

        def sym(mx, step):
            n = int(round(mx / step))
            return np.round(np.arange(-n, n + 1) * step, 10)

        hcfg = None
        if hbt:
            over = {} if hbt is True else dict(hbt)
            bad = set(over) - set(HBT_DEFAULTS)
            if bad:
                raise ValueError(f"hbt options {sorted(bad)}: one of {sorted(HBT_DEFAULTS)}")
            hcfg = {k: over.get(k, v) for k, v in HBT_DEFAULTS.items()}
            hcfg = {k: int(v) if k == "n_phi" else [float(a) for a in v] for k, v in hcfg.items()}
        self.cfg = _grid_config(pe, sym(eta_max, eta_step), sym(y_max, y_step),
                                n_harm, species, seed, hcfg)
        self._anchor = anchor
        if cache_dir is None:
            self.cache_dir = None
        else:
            cd = Path(cache_dir)
            if not cd.is_absolute():
                if self.package_dir is None:
                    raise ValueError("a relative cache_dir needs a package directory")
                cd = self.package_dir / cd
            self.cache_dir = cd
        self.workers = workers
        self.max_events = max_events
        self._cfg_hash = hashlib.sha1(json.dumps(self.cfg, sort_keys=True).encode()).hexdigest()[:10]
        self.fd_cfg = {"feeddown": 1, **{k: self.cfg[k] for k in ("pt_edges", "y_edges", "n_harm", "seed",
                                                                   "cache_version")}}
        self._fd_hash = hashlib.sha1(json.dumps(self.fd_cfg, sort_keys=True).encode()).hexdigest()[:10]

    # sources -----------------------------------------------------------------
    def design_points(self) -> list[int]:
        return sorted(self.sets)

    def _file_name(self, variant) -> tuple[str, str]:
        if variant is None:
            variant = next(iter(self.variants))
        if variant not in self.variants and variant not in self.feeddown:
            raise ValueError(f"unknown variant {variant!r} (have {list(self.variants) + list(self.feeddown)})")
        return variant, self.variants[self.feeddown.get(variant, variant)]

    def _events(self, design_point: int, variant=None) -> list[tuple[int, Path]]:
        if int(design_point) not in self.sets:
            raise KeyError(f"no design point {design_point} (have {self.design_points()})")
        d = self.data_root / self.sets[int(design_point)]
        if not d.is_dir():
            raise FileNotFoundError(f"set directory {d} not found")
        _, fname = self._file_name(variant)
        out = []
        for sub in d.iterdir():
            m = self.event_re.search(sub.name)
            if m and (sub / fname).is_file():
                out.append((int(m.group(1)), sub / fname))
        return sorted(out)

    def source_files(self, design_point: int, variant=None) -> list[Path]:
        return [p for _, p in self._events(design_point, variant)]

    def anchor(self, design_point: int):
        return self._anchor

    # loading -----------------------------------------------------------------
    def load(self, design_point: int, variant=None, *, max_events=None) -> dict:
        variant, _ = self._file_name(variant)
        events = self._events(design_point, variant)
        max_events = self.max_events if max_events is None else max_events
        if max_events is not None:
            events = events[:max_events]
        if not events:
            raise FileNotFoundError(
                f"no event with a {variant} list under {self.data_root / self.sets[int(design_point)]}")
        base = self.feeddown.get(variant, variant)

        def run(cfg, name, tag):
            jobs = []
            for eid, path in events:
                cache = None
                if self.cache_dir is not None:
                    cache = (self.cache_dir / self.sets[int(design_point)]
                             / f"{path.parent.name}_{name}_{tag}.npz")
                jobs.append((str(path), eid, cfg, None if cache is None else str(cache)))
            workers = self.workers or min(8, os.cpu_count() or 1)
            if workers > 1 and len(jobs) > 1:
                import multiprocessing as mp
                with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
                    return pool.map(_worker, jobs, chunksize=1)
            return [_worker(j) for j in jobs]

        results = run(self.cfg, base, self._cfg_hash)
        if variant in self.feeddown:                    # add the weak-decay protons to the proton grids
            extra = {eid: (res, err) for eid, res, err in run(self.fd_cfg, variant, self._fd_hash)}
            merged = []
            for eid, res, err in results:
                fd, fd_err = extra[eid]
                if res is not None and fd is not None:
                    for s in (2212, -2212):
                        if s in res:
                            g = res[s] = dict(res[s])
                            for k in ("Qn", "sum_pt", "sum_pt2", "sum_ET", "outside"):
                                g[k] = g[k] + fd[s][k]
                merged.append((eid, res if fd is not None else None, err or fd_err))
            results = merged

        skipped = [(eid, err) for eid, res, err in results if res is None]
        for eid, err in skipped:
            print(f"ccake_smash: event {eid} skipped: {err}", file=sys.stderr)
        good = [(eid, res) for eid, res, err in results if res is not None]
        if not good:
            raise FormatError(f"design point {design_point}: no readable event "
                              f"(first error: {skipped[0][1]})")
        ids = np.array([eid for eid, _ in good], dtype=np.int64)
        ns = np.array([r["nsamples"] for _, r in good], dtype=np.float64)
        cm = np.array([r["cent_mult"] for _, r in good], dtype=np.float64)
        pe = np.asarray(self.cfg["pt_edges"])

        def grid(key, axis):
            g = {"Qn": np.stack([r[key]["Qn"] for _, r in good]),
                 "pt_edges": pe.copy(), "cent_mult": cm, "nsamples": ns,
                 "positives_only": False}
            for k in ("sum_pt", "sum_pt2", "sum_ET"):
                g[k] = np.stack([r[key][k] for _, r in good])
            g[axis] = np.asarray(self.cfg[axis]).copy()
            return g

        species = {int(s): grid(int(s), "y_edges") for s in self.cfg["species"]}
        combined = grid(COMBINED, "eta_edges")
        outside = {str(k): int(sum(r[k]["outside"] for _, r in good))
                   for k in [COMBINED] + list(species)}
        hbt = None
        hcfg = self.cfg["hbt"]
        if hcfg:
            nf = hcfg["n_phi"]
            hbt = {k: np.stack([r["hbt"][k] for _, r in good]) for k in ("num", "pairs", "N")}
            hbt.update(species=list(HBT_SPECIES), rows=np.array(HBT_ROWS),
                       kt_edges=np.array(hcfg["kt_edges"]), y_edges=np.array(hcfg["y_edges"]),
                       phi_edges=np.linspace(-np.pi, np.pi, nf + 1), **q_points(hcfg["q_magnitudes"]))
        return {
            "species": species, "combined": combined, **({"hbt": hbt} if hbt else {}),
            "meta": {
                "event_ids": ids,
                "set": self.sets[int(design_point)],
                "variant": variant,
                "skipped_events": [f"{eid}: {err}" for eid, err in skipped],
                "nsamples_values": sorted(set(ns.tolist())),
                "n_particles_read": int(sum(r["n_particles_read"] for _, r in good)),
                "n_outside_grid": outside,
                "harmonics": list(range(1, self.cfg["n_harm"] + 1)),
                "rapidity_axis": {"combined": "eta", "identified": "y"},
                "decays_in_adapter": ["Sigma0 -> Lambda gamma",
                                      "eta -> pi+ pi- pi0 (22.9 %), pi+ pi- gamma (4.2 %)",
                                      "K0, K0bar -> K0_S with probability 1/2"],
                **({"proton_feeddown": "2212 and -2212 grids include the protons of the weak decays of "
                                       "Lambda, Sigma+, Xi and Omega (all of them, no distance cut); "
                                       "every other grid is without weak decays"}
                   if variant in self.feeddown else {}),
                "seed": self.cfg["seed"],
                "adapter": f"ccake_smash {__version__}",
            },
        }


def open_simulation(data_root, package_dir=None, **options) -> Simulation:
    return Simulation(data_root, package_dir, **options)
