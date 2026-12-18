"""Single-triangle CPU/CUDA comparison for gyroaveraged electric drift."""
import unittest
from unittest.mock import patch

import numpy as np
import grid
import main_loop
import orbit
import parameters


class GyroBinTests(unittest.TestCase):
    def test_radius_interpolation(self):
        try:
            import cupy as cp
        except ImportError:
            self.skipTest("CuPy unavailable")
        if not cp.cuda.runtime.getDeviceCount():
            self.skipTest("CUDA device unavailable")

        # Same distribution on every plane, affine in R,Z and constant in velocity.
        f = np.broadcast_to(np.array([1., 2., 4.])[None, :, None, None, None],
                            (3, 3, 3, 3, 2)).copy()
        e = np.broadcast_to([[2., 6., 3.], [4., 4., 4.]], (3, 3, 2, 3)).copy()
        zero = np.zeros(3)
        mesh = dict(bp_sign=-1., nphi=3, nwedge=1, min_node=1, max_node=3, f0_nvp=1, f0_nmu=2,
                    f0_smu_max=2., f0_vp_max=1., f0_dsmu=1., f0_dvp=1.,
                    nd=np.array([[1], [2], [3]]), rz=np.array([[1., 0.], [2., 0.], [1., 1.]]),
                    B=np.tile([[0.], [.6], [.8]], (1, 3)), tempi=np.full(3, 1./1.6022e-19),
                    curlbr=zero, curlbz=zero, curlbphi=zero, nb_curl_nb=zero, df0g=f,
                    Er=e, Ez=-2*e, Ephi=np.zeros_like(e), basis=np.ones(3, dtype=int),
                    itr_save=np.ones((1, 2), dtype=int), p_save=np.full((1, 2, 3), 1./3))
        track = dict(iorb1=1, nt=2, nH=1, nPphi=1, mu_orb=np.zeros(1),
                     R_orb=np.full((1, 2), 1.3), Z_orb=np.full((1, 2), .3),
                     vp_orb=np.zeros((1, 2)), steps_orb=np.array([2]), dt_orb=np.ones(1))
        with patch.multiple(grid, create=True, **mesh), patch.multiple(orbit, create=True, **track), \
             patch.multiple(parameters, mi=1., qi=1., sml_dt=1., xgc="xgc1", gyro_E=True,
                            use_ff=False, nrho=2, rhomax=2.):
            for basis in [0, 1]:
                grid.basis.fill(basis)
                main_loop.copy_data(1, 2, 0)
                try:
                    for radius in [.5, 1., 1.999999]:
                        orbit.mu_orb[0] = radius**2 / 2
                        cpu = main_loop.dF_orb_main(1, 2, 1, 0, 2)
                        gpu = main_loop.dF_orb_main_gpu(1, 1, 2, 1)[0]
                        self.assertTrue(np.all(cpu != 0))
                        np.testing.assert_allclose(gpu, cpu, rtol=1e-10)
                finally:
                    main_loop.clear_data()
