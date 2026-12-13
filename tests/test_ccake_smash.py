"""Tests of the CCAKE + SMASH particle-list adapter on synthetic files.

The synthetic files are written in the 14-column format of the real ones
(see the module docstring), so the container can be compared with sums over
the particles themselves.

Run with ``python -m pytest tests`` or ``python tests/test_ccake_smash.py``.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sim_adapters import ccake_smash as cs  # noqa: E402

DIRECT = [211, -211, 321, -321, 2212, -2212, 3122, -3122, 3312, -3312, 3334, -3334,
          3222, -3112, 2112, 111, 22]          # ids that need no decay
NSAMP = 5


def _sample(rng, n, pdgs):
    pdg = rng.choice(pdgs, n)
    pt = rng.exponential(0.5, n) + 0.01
    phi = rng.uniform(-np.pi, np.pi, n)
    y = rng.normal(0.0, 1.5, n)
    m = np.array([cs.STABLE[int(i)][0] for i in pdg])
    mt = np.hypot(pt, m)
    p = np.stack([pt * np.cos(phi), pt * np.sin(phi), mt * np.sinh(y)], axis=1)
    return pdg, p, mt * np.cosh(y)


def write_file(path, samples, complete=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for i, smp in enumerate(samples):
            pdg, p, e = smp[:3]
            x = smp[3] if len(smp) > 3 else np.tile([1000.0, 1.0, 2.0, 3.0], (len(pdg), 1))
            fh.write(f"# event {i} out {len(pdg)}\n")
            for k in range(len(pdg)):
                fh.write(f"{pdg[k]} 5.0 {x[k, 0]:.10g} {x[k, 1]:.10g} {x[k, 2]:.10g} {x[k, 3]:.10g} {e[k]:.6g} "
                         f"{p[k, 0]:.10g} {p[k, 1]:.10g} {p[k, 2]:.10g} 1 5 0 0\n")
            if complete or i < len(samples) - 1:
                fh.write(f"# event {i} end 0 impact  -1.000 scattering_projectile_target no\n")


def _set(root, name, ids, rng, pdgs=DIRECT, n=300):
    truth = {}
    for eid in ids:
        samples = [_sample(rng, n, pdgs) for _ in range(NSAMP)]
        for v in cs.VARIANT_FILES.values():
            write_file(Path(root) / name / f"AMPT_evt{eid:04d}" / v, samples)
        truth[eid] = (np.concatenate([s[0] for s in samples]),
                      np.concatenate([s[1] for s in samples]))
    return truth


def _open(root, **kw):
    kw.setdefault("workers", 1)
    kw.setdefault("cache_dir", None)
    return cs.open_simulation(root, None, sets={0: "SET_A"}, **kw)


def test_qn_from_particles():
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as tmp:
        truth = _set(tmp, "SET_A", [3, 12], rng)
        c = _open(tmp).load(0)
        assert c["meta"]["event_ids"].tolist() == [3, 12]
        comb = c["combined"]
        assert comb["Qn"].shape[0] == 2 and comb["Qn"].shape[-1] == 11
        np.testing.assert_array_equal(comb["nsamples"], [NSAMP, NSAMP])
        pe, ee = comb["pt_edges"], comb["eta_edges"]
        for ie, eid in enumerate([3, 12]):
            pdg, p = truth[eid]
            pt, phi = np.hypot(p[:, 0], p[:, 1]), np.arctan2(p[:, 1], p[:, 0])
            eta = np.arcsinh(p[:, 2] / pt)
            q = np.array([cs.STABLE[int(i)][1] for i in pdg])
            ch = (q != 0) & (np.abs(eta) < ee[-1]) & (pt < pe[-1])
            assert comb["Qn"][ie, ..., 0].real.sum() == ch.sum()
            for n in (1, 2, 5, 10):
                np.testing.assert_allclose(comb["Qn"][ie, ..., n].sum(),
                                           np.exp(1j * n * phi[ch]).sum(), rtol=2e-4, atol=2e-3)
            np.testing.assert_allclose(comb["sum_pt"][ie].sum(), pt[ch].sum(), rtol=1e-9)
            np.testing.assert_allclose(comb["sum_pt2"][ie].sum(), (pt[ch] ** 2).sum(), rtol=1e-9)
            np.testing.assert_allclose(comb["sum_ET"][ie].sum(),
                                       (np.sqrt((p[ch] ** 2).sum(1) + np.array(
                                           [cs.STABLE[int(i)][0] for i in pdg[ch]]) ** 2)
                                        / np.cosh(eta[ch])).sum(), rtol=1e-9)
            np.testing.assert_allclose(comb["cent_mult"][ie],
                                       ((q != 0) & (np.abs(eta) < 0.5)).sum() / NSAMP)
            # one species, one cell: protons at 0 < y < 0.1, 0.5 < pT < 0.55
            g = c["species"][2212]
            m = np.array([cs.STABLE[int(i)][0] for i in pdg])
            y = np.arcsinh(p[:, 2] / np.hypot(pt, m))
            sel = (pdg == 2212) & (y >= 0) & (y < 0.1) & (pt >= 0.5) & (pt < 0.55)
            iy = np.searchsorted(g["y_edges"], 0.05) - 1
            ip = np.searchsorted(g["pt_edges"], 0.52) - 1
            assert g["Qn"][ie, iy, ip, 0].real == sel.sum()
            np.testing.assert_allclose(g["Qn"][ie, iy, ip, 2], np.exp(2j * phi[sel]).sum(),
                                       rtol=1e-5, atol=1e-5)
            assert c["species"][-3334]["Qn"][ie, ..., 0].real.sum() == (
                (pdg == -3334) & (np.abs(y) < 5) & (pt < pe[-1])).sum()


def test_decay_kinematics():
    rng = np.random.default_rng(2)
    n = 20000
    P = rng.normal(0, 1.0, (n, 3))
    M, ml = cs.STABLE[3212][0], cs.STABLE[3122][0]
    lam, gam = cs.two_body(rng, P, M, ml, 0.0)
    np.testing.assert_allclose(lam + gam, P, atol=1e-12)
    e = np.sqrt(ml ** 2 + (lam ** 2).sum(1)) + np.sqrt((gam ** 2).sum(1))
    np.testing.assert_allclose(e, np.sqrt(M ** 2 + (P ** 2).sum(1)), rtol=1e-12)
    Me, mp = cs.STABLE[221][0], cs.STABLE[211][0]
    a, b, d = cs.three_body(rng, P, Me, mp, mp, mp)
    np.testing.assert_allclose(a + b + d, P, atol=1e-12)
    e = sum(np.sqrt(mp ** 2 + (x ** 2).sum(1)) for x in (a, b, d))
    np.testing.assert_allclose(e, np.sqrt(Me ** 2 + (P ** 2).sum(1)), rtol=1e-12)
    # flat phase space: the Dalitz variables m12^2 and m23^2 have the same distribution
    def m2(x, z):
        ee = np.sqrt(mp ** 2 + (x ** 2).sum(1)) + np.sqrt(mp ** 2 + (z ** 2).sum(1))
        return ee ** 2 - ((x + z) ** 2).sum(1)
    q = [0.1, 0.25, 0.5, 0.75, 0.9]
    np.testing.assert_allclose(np.quantile(m2(a, b), q), np.quantile(m2(b, d), q), rtol=0.01)


def test_eta_sigma0_k0():
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as tmp:
        n = 20000
        _set(tmp, "SET_A", [1], rng, pdgs=[221, 3212, -3212, 311, -311], n=n)
        c = _open(tmp, y_max=20.0, eta_max=20.0, pt_edges=[0, 100]).load(0)
        tot = n * NSAMP
        cnt = lambda g: g["Qn"][0, ..., 0].real.sum()
        n_eta = tot / 5
        # charged daughters: 2 per eta decaying to pi+ pi- X (27.1 %)
        np.testing.assert_allclose(cnt(c["combined"]), 2 * 0.271 * n_eta, rtol=0.06)
        assert cnt(c["species"][211]) == cnt(c["species"][-211])
        np.testing.assert_allclose(cnt(c["species"][3122]), tot / 5, rtol=0.05)
        np.testing.assert_allclose(cnt(c["species"][-3122]), tot / 5, rtol=0.05)
        np.testing.assert_allclose(cnt(c["species"][310]), tot / 5, rtol=0.05)
        again = _open(tmp, y_max=20.0, eta_max=20.0, pt_edges=[0, 100]).load(0)
        np.testing.assert_array_equal(again["species"][310]["Qn"], c["species"][310]["Qn"])
        other = _open(tmp, y_max=20.0, eta_max=20.0, pt_edges=[0, 100], seed=5).load(0)
        assert not np.array_equal(other["species"][310]["Qn"], c["species"][310]["Qn"])


def test_cache_variants_and_workers():
    rng = np.random.default_rng(4)
    with tempfile.TemporaryDirectory() as tmp:
        _set(tmp, "SET_A", [0, 1, 2], rng)
        cache = Path(tmp) / "cache"
        ref = _open(tmp).load(0, "decays")
        sim = _open(tmp, cache_dir=str(cache), workers=2)
        a = sim.load(0, "decays")
        files = sorted(cache.rglob("*.npz"))
        assert len(files) == 3 and all("decays" in f.name for f in files)
        b = sim.load(0, "decays")                      # from the cache
        for c in (a, b):
            np.testing.assert_array_equal(c["combined"]["Qn"], ref["combined"]["Qn"])
            np.testing.assert_array_equal(c["species"][211]["sum_pt"], ref["species"][211]["sum_pt"])
        assert sim.load(0)["meta"]["variant"] == "transport"
        assert len(sim.source_files(0)) == 3 and sim.design_points() == [0]
        # a changed file is binned again
        f = Path(tmp) / "SET_A" / "AMPT_evt0001" / cs.VARIANT_FILES["decays"]
        write_file(f, [_sample(rng, 50, DIRECT) for _ in range(NSAMP)])
        c = sim.load(0, "decays")
        assert c["combined"]["Qn"][1, ..., 0].real.sum() < 0.5 * ref["combined"]["Qn"][1, ..., 0].real.sum()
        try:
            sim.load(0, "nope")
        except ValueError:
            pass
        else:
            raise AssertionError("unknown variant accepted")


def test_proton_feeddown():
    rng = np.random.default_rng(11)
    mp_, mpi, mK = cs.STABLE[2212][0], cs.STABLE[211][0], cs.STABLE[321][0]
    # one decay: Lambda -> p pi- conserves four-momentum
    P = rng.normal(0.0, 0.8, (2000, 3))
    kp, kpi = cs.two_body(rng, P, cs.STABLE[3122][0], mp_, mpi)
    np.testing.assert_allclose(kp + kpi, P, atol=1e-12)
    np.testing.assert_allclose(np.sqrt(mp_**2 + (kp**2).sum(1)) + np.sqrt(mpi**2 + (kpi**2).sum(1)),
                               np.sqrt(cs.STABLE[3122][0]**2 + (P**2).sum(1)), rtol=1e-12)
    # branching fractions and chains, per parent
    n = 40000
    chain = {3122: 0.639, 3222: 0.5157, 3312: 0.99887 * 0.639, 3322: 0.99524 * 0.639,
             3334: (0.678 + 0.236 * 0.99524 + 0.086 * 0.99887) * 0.639, 2212: 0.0, 3112: 0.0, 211: 0.0}
    for parent, expect in chain.items():
        for sign in (1, -1):
            pdg = np.full(n, sign * parent)
            p = rng.normal(0.0, 0.6, (n, 3))
            a, b = cs.feeddown_protons(pdg, p, rng)
            assert set(a.tolist()) <= {sign * 2212} and len(a) == len(b)
            assert abs(len(a) / n - expect) < 4 * np.sqrt(max(expect * (1 - expect), 1e-9) / n) + 1e-9, (parent, len(a) / n)
    # a decay proton takes most of the momentum of a fast Lambda
    a, b = cs.feeddown_protons(np.full(n, 3122), np.tile([0.0, 0.0, 20.0], (n, 1)), rng)
    assert 0.75 < b[:, 2].mean() / 20.0 < 0.95
    # the variant: only the proton grids change, by the decay protons
    with tempfile.TemporaryDirectory() as tmp:
        _set(tmp, "SET_A", [0, 1], rng, pdgs=[2212, -2212, 3122, -3122, 3222, 3312, 3334, 211, 3212], n=3000)
        cache = Path(tmp) / "cache"
        sim = _open(tmp, cache_dir=str(cache))
        base, fd = sim.load(0, "transport"), sim.load(0, "transport_feeddown")
        again = _open(tmp, cache_dir=str(cache), workers=2).load(0, "transport_feeddown")   # cache, processes
        assert fd["meta"]["variant"] == "transport_feeddown" and "proton_feeddown" in fd["meta"]
        assert len(list(cache.rglob("*transport_feeddown*.npz"))) == 2
        for s in cs.DEFAULT_SPECIES:
            same = s not in (2212, -2212)
            for k in ("Qn", "sum_pt", "sum_ET"):
                assert np.array_equal(fd["species"][s][k], base["species"][s][k]) == same, (s, k)
                np.testing.assert_array_equal(fd["species"][s][k], again["species"][s][k])
        np.testing.assert_array_equal(fd["combined"]["Qn"], base["combined"]["Qn"])
        cnt = lambda c, s: c["species"][s]["Qn"][..., 0].real.sum() + c["meta"]["n_outside_grid"][str(s)]
        # per sample of 3000 over 9 ids: Lambda (+ Sigma0), Sigma+, Xi-, Omega- feed the protons
        per = 2 * NSAMP * 3000 / 9
        expect = per * (2 * chain[3122] + chain[3222] + chain[3312] + chain[3334])
        got = cnt(fd, 2212) - cnt(base, 2212)
        assert abs(got - expect) < 5 * np.sqrt(expect), (got, expect)
        got = cnt(fd, -2212) - cnt(base, -2212)
        assert abs(got - per * chain[3122]) < 5 * np.sqrt(per), got
        try:
            _open(tmp, proton_feeddown={"transport": "decays"})
        except ValueError:
            pass
        else:
            raise AssertionError("a feed-down variant named like a base variant accepted")
        assert _open(tmp, proton_feeddown={}).feeddown == {}


def test_format_checks():
    rng = np.random.default_rng(5)
    with tempfile.TemporaryDirectory() as tmp:
        _set(tmp, "SET_A", [0, 1], rng)
        f = Path(tmp) / "SET_A" / "AMPT_evt0001" / cs.VARIANT_FILES["transport"]
        write_file(f, [_sample(rng, 20, DIRECT) for _ in range(NSAMP)], complete=False)
        c = _open(tmp).load(0)                          # truncated file: skipped, reported
        assert c["meta"]["event_ids"].tolist() == [0]
        assert "truncated" in c["meta"]["skipped_events"][0]
        try:
            cs.STABLE[113] = (0.776, 0)
            write_file(f, [_sample(rng, 200, [113]) for _ in range(NSAMP)])
        finally:
            del cs.STABLE[113]
        c = _open(tmp).load(0)                          # an id outside the table: refused
        assert "113" in c["meta"]["skipped_events"][0]
        assert _open(tmp, anchor={"f": 0.05}).anchor(0) == {"f": 0.05}


def _stream(x0, p, mass, t_end):
    """Positions (t, x, y, z) at t_end of particles emitted at x0 (t, x, y, z)."""
    e = np.sqrt(mass ** 2 + (p ** 2).sum(1))
    dt = t_end - x0[:, 0]
    return np.column_stack([np.full(len(p), t_end), x0[:, 1:] + p / e[:, None] * dt[:, None]])


def test_hbt_sums():
    rng = np.random.default_rng(8)
    mpi = cs.STABLE[211][0]
    hopt = {"y_edges": [-1.0, 0.0, 1.0], "kt_edges": [0.2, 0.4, 0.8], "n_phi": 4}
    with tempfile.TemporaryDirectory() as tmp:
        samples, emitted = [], []
        for _ in range(NSAMP):
            pdg, p, e = _sample(rng, 800, [211, -211, 321, 2212])
            x0 = np.column_stack([rng.uniform(5, 15, len(pdg)), rng.normal(0, 4.0, (len(pdg), 3))])
            m = np.array([cs.STABLE[int(i)][0] for i in pdg])
            samples.append((pdg, p, e, _stream(x0, p, m, 1000.0)))
            emitted.append((pdg, p, x0))
        write_file(Path(tmp) / "SET_A" / "AMPT_evt0004" / cs.VARIANT_FILES["transport"], samples)
        c = _open(tmp, hbt=hopt).load(0)
        h = c["hbt"]
        nq = 260
        assert h["num"].shape == (1, 3, 2, 2, 4, nq) and h["pairs"].shape == (1, 3, 2, 2, 4)
        assert h["N"].shape == (1, 2, 2, 2, 4) and h["species"] == [211, -211]
        np.testing.assert_allclose(h["q"][3 * 20 + 7], 0.075 * np.array([1, 1, 0]) / np.sqrt(2))
        np.testing.assert_allclose(h["q_weight"].sum(), 0.5 * 4 * np.pi / 3 * h["q_shell_edges"][-1] ** 3)
        # brute force over pairs, from the emission points (free-streaming invariance)
        pdg = np.concatenate([e[0] for e in emitted])
        p = np.concatenate([e[1] for e in emitted])
        x0 = np.concatenate([e[2] for e in emitted])
        # the adapter's coordinates from the end-of-run positions agree with the emission points
        xe = np.concatenate([s[3] for s in samples])
        np.testing.assert_allclose(cs.lcms_coordinates(p, xe, mpi)[np.abs(pdg) == 211],
                                   cs.lcms_coordinates(p, x0, mpi)[np.abs(pdg) == 211], atol=1e-6)
        pt, phi = np.hypot(p[:, 0], p[:, 1]), np.arctan2(p[:, 1], p[:, 0])
        y = np.arcsinh(p[:, 2] / np.hypot(pt, mpi))
        sel = (pdg == 211) & (y >= 0) & (y < 1) & (pt >= 0.2) & (pt < 0.4) & (phi >= 0) & (phi < np.pi / 2)
        n = int(sel.sum())
        assert n > 5 and h["N"][0, 0, 1, 0, 2] == n and h["pairs"][0, 0, 1, 0, 2] == n * (n - 1)
        ps, xs = p[sel], x0[sel]
        pts = pt[sel]
        mt = np.hypot(pts, mpi)
        e = np.hypot(mt, ps[:, 2])
        # explicit Lorentz boost along z of each particle's emission point
        bl = ps[:, 2] / e
        g = 1 / np.sqrt(1 - bl ** 2)
        tp, zp = g * (xs[:, 0] - bl * xs[:, 3]), g * (xs[:, 3] - bl * xs[:, 0])
        xo = (xs[:, 1] * ps[:, 0] + xs[:, 2] * ps[:, 1]) / pts
        xsd = (-xs[:, 1] * ps[:, 1] + xs[:, 2] * ps[:, 0]) / pts
        abc = np.column_stack([xo - pts / mt * tp, xsd, zp])
        for iq in (0, 47, 133, 259):
            ph = abc @ h["q"][iq] / cs.HBARC
            d = ph[:, None] - ph[None, :]
            brute = np.cos(d).sum() - n
            np.testing.assert_allclose(h["num"][0, 0, 1, 0, 2, iq], brute, rtol=2e-3, atol=0.05)
        # rows: pi+, pi-, both
        np.testing.assert_allclose(h["num"][0, 2], h["num"][0, 0] + h["num"][0, 1], rtol=1e-5, atol=1e-3)
        np.testing.assert_allclose(h["pairs"][0, 2], h["pairs"][0, 0] + h["pairs"][0, 1])
        assert "hbt" not in _open(tmp).load(0)
        # through the cache
        sim = _open(tmp, hbt=hopt, cache_dir=str(Path(tmp) / "cache"))
        sim.load(0)
        np.testing.assert_array_equal(sim.load(0)["hbt"]["num"], h["num"])
        # the analysis' 3D block accepts it (when it has one)
        ana = Path(__file__).resolve().parents[2] / "soft-sector-data-curation"
        for cand in (ana, Path("/data/Scripts/soft-sector-data-curation")):
            if (cand / "analysis" / "hbt.py").is_file():
                sys.path.insert(0, str(cand))
                from analysis import hbt as ah
                if hasattr(ah, "HBTSums3D"):
                    obj = ah.HBTSums3D(**h)
                    assert obj.window(0, 1).num.shape == (1, 3, 2, 4, nq)
                break


def test_container_contract_if_analysis_present():
    """The analysis repository's validator accepts the arrays (when checked out alongside)."""
    ana = Path(__file__).resolve().parents[2] / "soft-sector-data-curation"
    if not (ana / "analysis" / "sim_package.py").is_file():
        print("  (analysis repository not found; skipped)")
        return
    sys.path.insert(0, str(ana))
    try:
        from analysis.sim_package import build_container
    except Exception as e:            # missing yaml/scipy, or an older analysis checkout
        print(f"  (analysis import failed: {e}; skipped)")
        return
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as tmp:
        _set(tmp, "SET_A", [0, 1], rng)
        obj = build_container(_open(tmp).load(0), "3d")
        assert sorted(obj.grids) == sorted(cs.DEFAULT_SPECIES) and obj.combined is not None
        assert obj.meta["event_ids"].tolist() == [0, 1]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
