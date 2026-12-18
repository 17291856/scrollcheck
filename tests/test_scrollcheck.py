"""Unit checks that run without touching the network.

Run with:  python3 -I -m unittest discover -s tests -v
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from scrollcheck import audit as A, fields as F, refine as R, synthetic as S  # noqa: E402


class TestFields(unittest.TestCase):
    def test_gaussian_is_normalised(self):
        """A constant field must come back unchanged, edges included."""
        self.assertAlmostEqual(float(F.gaussian_kernel(2.0).sum()), 1.0, places=6)
        a = np.full((16, 16, 16), 3.25, dtype=np.float32)
        out = F.gaussian(a, 2.0)
        self.assertLess(float(np.abs(out - 3.25).max()), 1e-4)

    def test_gaussian_smooths(self):
        a = np.random.default_rng(0).random((16, 16, 16)).astype(np.float32)
        self.assertLess(float(F.gaussian(a, 2.0).std()), 0.3 * float(a.std()))

    def test_eigenvalues_match_numpy(self):
        rng = np.random.default_rng(1)
        m = rng.normal(size=(300, 3, 3)).astype(np.float32)
        m = m + m.transpose(0, 2, 1)
        comps = tuple(np.ascontiguousarray(v) for v in
                      (m[:, 0, 0], m[:, 1, 1], m[:, 2, 2], m[:, 0, 1], m[:, 0, 2], m[:, 1, 2]))
        got = np.stack(F.sym_eigvals(comps), axis=1)
        want = np.sort(np.linalg.eigvalsh(m), axis=1)[:, ::-1]
        self.assertLess(float(np.abs(got - want).max()), 1e-4)

    def test_eigenvector_is_an_eigenvector(self):
        rng = np.random.default_rng(2)
        m = rng.normal(size=(200, 3, 3)).astype(np.float32)
        m = m + m.transpose(0, 2, 1)
        comps = tuple(np.ascontiguousarray(v) for v in
                      (m[:, 0, 0], m[:, 1, 1], m[:, 2, 2], m[:, 0, 1], m[:, 0, 2], m[:, 1, 2]))
        l1, l2, l3 = F.sym_eigvals(comps)
        v = F.eigvector_for(comps, l2, l3)
        res = np.einsum("nij,nj->ni", m, v) - l1[:, None] * v
        self.assertLess(float(np.abs(res).max()), 1e-4)

    def test_plateness_fires_on_a_bright_sheet_only(self):
        _, y, _ = np.mgrid[0:32, 0:32, 0:32]
        vol = (((y % 12) < 3).astype(np.float32)) * 180 + 25
        score, normal, _ = F.plateness(vol, 1.0)
        core = (slice(6, 26),) * 3
        centre = ((y % 12) == 1)[core]
        matrix = ((y % 12) == 7)[core]
        self.assertGreater(float(score[core][centre].mean()), 0.5)
        self.assertLess(float(score[core][matrix].mean()), 0.05)
        self.assertGreater(float(np.abs(normal[core][centre][:, 1]).mean()), 0.98)

    def test_dark_gap_is_not_a_plate(self):
        """The gap between two bright sheets must not score as a sheet."""
        _, y, _ = np.mgrid[0:32, 0:32, 0:32]
        vol = (((y % 12) < 3).astype(np.float32)) * 180 + 25
        score, _, _ = F.plateness(vol, 1.0)
        core = (slice(6, 26),) * 3
        gap = ((y % 12) == 7)[core]
        self.assertLess(float(np.percentile(score[core][gap], 99)), 0.1)


class TestAudit(unittest.TestCase):
    def setUp(self):
        self.vol, self.phase, _ = S.phantom(shape=(32, 96, 96), seed=0)
        self.ev, self.evn = F.evidence_field(self.vol, "plate-multi")

    def test_recovers_injected_offset(self):
        for off in (0, 2):
            pred = S.prediction_from_phase(self.phase, 10.0, offset=off)
            r = A.audit(self.ev, self.evn, pred, radius=6, sample_limit=20_000, block=32)
            self.assertAlmostEqual(r.median_abs_offset, float(off), delta=0.6)

    def test_recovers_injected_coverage(self):
        pred = S.prediction_from_phase(self.phase, 10.0, drop_fraction=0.25, seed=2)
        r = A.audit(self.ev, self.evn, pred, radius=6, sample_limit=20_000, block=32)
        self.assertAlmostEqual(r.coverage_rate, 0.75, delta=0.12)

    def test_nearest_peak_prefers_the_near_one(self):
        taps = np.arange(-6, 7, dtype=np.float32)
        prof = np.zeros((1, taps.size), dtype=np.float32)
        prof[0, 7] = 0.6      # t = +1
        prof[0, 1] = 0.9      # t = -5, stronger but further
        off, val, found = A.nearest_peak(prof, taps, 0.4)
        self.assertTrue(bool(found[0]))
        self.assertEqual(float(off[0]), 1.0)
        self.assertAlmostEqual(float(val[0]), 0.6, places=5)

    def test_blocks_are_sorted_worst_first(self):
        pred = S.prediction_from_phase(self.phase, 10.0, drop_fraction=0.4, seed=3)
        r = A.audit(self.ev, self.evn, pred, radius=6, sample_limit=20_000, block=32)
        vals = [b["disagreement"] for b in r.blocks]
        self.assertEqual(vals, sorted(vals, reverse=True))


class TestRefine(unittest.TestCase):
    def test_snap_reduces_the_true_error(self):
        vol, phase, _ = S.phantom(shape=(32, 96, 96), hard=True, seed=0)
        pred = S.prediction_from_phase(phase, 10.0, offset=2.0)
        ev, evn = F.evidence_field(vol, "plate-multi")
        fixed, _, stats = R.snap(pred, ev, evn, radius=6)
        frac = np.mod(phase, 10.0)
        dist = np.minimum(frac, 10.0 - frac).astype(np.float32)

        def err(p):
            c = A._trim(A.band_centres(p, A.prediction_normals(p)), p.shape, 6)
            return float(np.median(dist[tuple(c.T)]))

        self.assertGreater(err(pred), 1.5)
        self.assertLess(err(fixed), 0.8)
        self.assertGreater(stats["n_moved"], 0)

    def test_snap_without_dropping_keeps_the_sheets(self):
        vol, phase, _ = S.phantom(shape=(32, 96, 96), seed=0)
        pred = S.prediction_from_phase(phase, 10.0, offset=1.0)
        ev, evn = F.evidence_field(vol, "plate-multi")
        fixed, _, stats = R.snap(pred, ev, evn, radius=6, drop_unsupported=False)
        self.assertEqual(stats["n_dropped"], 0)
        self.assertGreater(float(fixed.mean()), 0.5 * float(pred.mean()))


    def test_threshold_follows_the_contrast(self):
        """A noisy scan must not simply lose most of its sheets."""
        clean, phase, _ = S.phantom(shape=(32, 96, 96), noise=6.0, seed=1)
        noisy, phase2, _ = S.phantom(shape=(32, 96, 96), noise=26.0, bright=95.0,
                                     base=50.0, hard=True, seed=1)
        self.assertTrue(np.allclose(phase, phase2))
        pred = S.prediction_from_phase(phase, 10.0, offset=2.0)
        moved = {}
        for name, vol in (("clean", clean), ("noisy", noisy)):
            ev, evn = F.evidence_field(vol, "plate-multi")
            _, _, auto = R.snap(pred, ev, evn, radius=6, drop_unsupported=False)
            _, _, hard = R.snap(pred, ev, evn, radius=6, threshold=0.4,
                                drop_unsupported=False)
            moved[name] = (auto["n_moved"] / auto["n_centres"],
                           hard["n_moved"] / hard["n_centres"])
        # Reading the threshold off the data keeps roughly the same share of
        # the surface on both scans, which is the whole point of doing it.
        self.assertLess(abs(moved["clean"][0] - moved["noisy"][0]), 0.15)
        # A hard-coded threshold loses far more of the noisier one.
        self.assertGreater(moved["clean"][1] - moved["noisy"][1],
                           moved["clean"][0] - moved["noisy"][0])

    def test_band_thickness_is_preserved(self):
        vol, phase, _ = S.phantom(shape=(32, 96, 96), seed=2)
        thick = S.prediction_from_phase(phase, 10.0, offset=1.0, half_width=2.5)
        ev, evn = F.evidence_field(vol, "plate-multi")
        fixed, _, stats = R.snap(thick, ev, evn, radius=6, drop_unsupported=False)
        self.assertGreater(stats["half_width"], 1.4)
        self.assertLess(abs(float(fixed.mean()) / float(thick.mean()) - 1.0), 0.25)

    def test_unknown_normal_mode_is_rejected(self):
        vol, phase, _ = S.phantom(shape=(16, 48, 48), seed=3)
        pred = S.prediction_from_phase(phase, 10.0, offset=1.0)
        ev, evn = F.evidence_field(vol, "plate-multi")
        with self.assertRaises(ValueError):
            R.snap(pred, ev, evn, normals="sideways")


class TestZarrGeometry(unittest.TestCase):
    """Crop assembly, with the network stubbed out."""

    def test_crop_assembles_chunks(self):
        from scrollcheck import zarrio

        class Fake(zarrio.ZarrArray):
            def __init__(self):
                self.shape = (20, 20, 20)
                self.chunks = (8, 8, 8)
                self.dtype = np.dtype("uint8")
                self.fill_value = 0
                self.compressor = None
                self.sep = "/"
                self.cache_dir = None
                self.prefix = "fake"
                self.bucket = ""

            def chunk(self, idx):
                z, y, x = np.mgrid[0:8, 0:8, 0:8]
                return ((idx[0] * 8 + z) + (idx[1] * 8 + y) + (idx[2] * 8 + x)).astype(np.uint8)

        a = Fake()
        got = a.crop((3, 5, 7), (10, 6, 4))
        z, y, x = np.mgrid[3:13, 5:11, 7:11]
        want = (z + y + x).astype(np.uint8)
        want[7:, :, :] = 0            # beyond shape 20 on the z axis
        self.assertEqual(got.shape, (10, 6, 4))
        np.testing.assert_array_equal(got[:7], want[:7])
        self.assertEqual(a.chunks_touched((0, 0, 0), (9, 1, 1)), 2)


if __name__ == "__main__":
    unittest.main()
