import unittest
from unittest.mock import patch

import numpy as np
import grid
from main_loop import electric_rz


class GradientBasisTests(unittest.TestCase):
    def test_signed_field_same_gradient(self):
        for bp in (-1., 1.):
            er, ez = electric_rz(2., 4., -.6*bp, .8*bp, bp)
            np.testing.assert_allclose([er, ez], [-.8, 4.4])

    def test_parallel_to_toroidal(self):
        # Identical potential on all planes gives E_parallel = 0. Both rows
        # describe the same physical E, using psi/theta and R/Z respectively.
        nodes = np.broadcast_to(np.array([1, 2])[None, :, None], (3, 2, 2))
        weights = np.full((3, 2, 2), 1./3)
        lengths = np.ones((2, 2))
        ind = np.ones((1, 2), dtype=int)
        count = np.ones(2, dtype=int)
        mesh = dict(nnode=2, nphi=3, min_node=1, max_node=2, basis=np.array([0, 1]),
                    dpot_turb=np.ones((3, 2, 1)), nelement_r=count, nelement_z=count,
                    eindex_r=ind, eindex_z=ind, value_r=np.array([[2., -.8]]),
                    value_z=np.array([[4., 4.4]]), ff_1dp_nd=nodes, ff_1dp_p=weights,
                    ff_1dp_dx=lengths, ff_hdp_nd=nodes, ff_hdp_p=weights, ff_hdp_dx=lengths)
        for bp in (-1., 1.):
            for bt in (-2., 2.):
                B=np.tile([[-.6*bp], [.8*bp], [bt]], (1, 2))
                with patch.multiple(grid, create=True, B=B, bp_sign=bp, **mesh):
                    grid.Eturb("xgc1", True, False, 1, True, False)
                    np.testing.assert_allclose(grid.Ephi, 4*bp/bt)
