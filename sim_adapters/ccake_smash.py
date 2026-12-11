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
__version__ = "0.1.0"
CACHE_VERSION = 1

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


def finalize(pdg, p, rng):
    """Final state of one oversample: Sigma0 and eta decayed, K0/K0bar -> K0_S
    with probability 1/2 (the others keep their id and are not binned)."""
    pdg = pdg.copy()
    out_pdg, out_p = [], []
    for s in (3212, -3212):
        sel = pdg == s
        if sel.any():
            lam, _ = two_body(rng, p[sel], STABLE[3212][0], STABLE[3122][0], 0.0)
            out_pdg.append(np.full(len(lam), 3122 if s > 0 else -3122))
            out_p.append(lam)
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
        pdg[sel] = 0
    k0 = np.flatnonzero(np.abs(pdg) == 311)
    if k0.size:
        pdg[k0[rng.uniform(size=k0.size) < 0.5]] = 310
    keep = pdg != 0
    return (np.concatenate([pdg[keep]] + out_pdg),
            np.concatenate([p[keep]] + out_p))


# ── binning ─────────────────────────────────────────────────────────────────

def _grid_config(pt_edges, eta_edges, y_edges, n_harm, species, seed):
    return {"pt_edges": [float(x) for x in pt_edges], "eta_edges": [float(x) for x in eta_edges],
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
    rows, counts = read_particle_lists(path)
    pdg_all = np.rint(rows[:, 0]).astype(np.int64)
    unknown = np.setdiff1d(np.unique(pdg_all), list(STABLE))
    if unknown.size:
        raise FormatError(f"{path}: PDG ids not in the final-state table: {unknown.tolist()}")
    p_all = rows[:, 1:4]
    pdgs, ps = [], []
    start = 0
    for i, n in enumerate(counts):
        rng = np.random.default_rng([cfg["seed"], int(event_id), i])
        a, b = finalize(pdg_all[start:start + n], p_all[start:start + n], rng)
        pdgs.append(a)
        ps.append(b)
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
    out["nsamples"] = int(counts.size)
    out["cent_mult"] = float((ch & (np.abs(eta) < 0.5)).sum()) / counts.size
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
                    res.setdefault(int(key), {})[k] = int(v) if k == "outside" else v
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
        res = bin_file(path, event_id, cfg)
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
    ``event_pattern``
        Regular expression of the event directories; its group 1 is the
        event id (default ``AMPT_evt(\\d+)$``).
    ``species``
        PDG ids of the species grids (310: K0_S from K0 and K0bar).
    ``pt_edges``, ``eta_max``/``eta_step``, ``y_max``/``y_step``, ``n_harm``
        The grids (defaults: 0-10 GeV, |eta| < 6 and |y| < 5 in steps of
        0.1, harmonics 1-10).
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
                 event_pattern=r"AMPT_evt(\d+)$", species=DEFAULT_SPECIES,
                 pt_edges=None, eta_max=6.0, eta_step=0.1, y_max=5.0, y_step=0.1,
                 n_harm=10, anchor=None, cache_dir="cache", seed=20260101,
                 workers=None, max_events=None):
        self.data_root = Path(data_root)
        self.package_dir = Path(package_dir) if package_dir is not None else None
        self.sets = {int(k): str(v) for k, v in dict(sets).items()}
        self.variants = dict(variants) if variants else dict(VARIANT_FILES)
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

        self.cfg = _grid_config(pe, sym(eta_max, eta_step), sym(y_max, y_step),
                                n_harm, species, seed)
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

    # sources -----------------------------------------------------------------
    def design_points(self) -> list[int]:
        return sorted(self.sets)

    def _file_name(self, variant) -> tuple[str, str]:
        if variant is None:
            variant = next(iter(self.variants))
        if variant not in self.variants:
            raise ValueError(f"unknown variant {variant!r} (have {list(self.variants)})")
        return variant, self.variants[variant]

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
        jobs = []
        for eid, path in events:
            cache = None
            if self.cache_dir is not None:
                cache = (self.cache_dir / self.sets[int(design_point)]
                         / f"{path.parent.name}_{variant}_{self._cfg_hash}.npz")
            jobs.append((str(path), eid, self.cfg, None if cache is None else str(cache)))
        workers = self.workers or min(8, os.cpu_count() or 1)
        if workers > 1 and len(jobs) > 1:
            import multiprocessing as mp
            with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
                results = pool.map(_worker, jobs, chunksize=1)
        else:
            results = [_worker(j) for j in jobs]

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
        return {
            "species": species, "combined": combined,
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
                "seed": self.cfg["seed"],
                "adapter": f"ccake_smash {__version__}",
            },
        }


def open_simulation(data_root, package_dir=None, **options) -> Simulation:
    return Simulation(data_root, package_dir, **options)
