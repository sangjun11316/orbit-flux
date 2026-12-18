from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import Mock

import numpy as np
from orbit_coverage import location_stats, report_locations


class LocationTests(unittest.TestCase):
    def test_endpoints_interior_and_padding(self):
        steps = np.array([4, 3, 3, 3, 3, 2, 0, 1])
        triangles = np.array([[1, 1, 1, 1], [-1, 1, 1, 0], [1, 1, -1, 0],
                              [-1, -1, -1, 0], [1, -1, 1, 0], [1, 1, 0, 0],
                              [0, 0, 0, 0], [-1, 0, 0, 0]])
        weights = np.full((8, 4, 3), 1./3)
        weights[5, 1:, 0] = np.nan  # Only the second point is real.
        flags, counts = location_stats(steps, triangles, weights)
        np.testing.assert_equal(flags, [0, 1, 2, 7, 4, 2, 8, 8])
        self.assertEqual(counts, dict(empty=1, single=1, samples=18, outside=6,
                                      invalid=1, interior=2, entirely_missing=1))

    def test_idle_rank_and_active_outside_rank(self):
        w = np.zeros((1, 2, 3))
        idle = location_stats(np.array([0]), np.zeros((1, 2)), w)
        outside = location_stats(np.array([2]), -np.ones((1, 2)), w)
        comm = Mock()
        comm.Get_rank.return_value = 0
        comm.gather.return_value = [idle, outside]
        with redirect_stdout(StringIO()) as log:
            flags = report_locations(comm, np.array([0]), np.zeros((1, 2)), w, 1)
        np.testing.assert_equal(flags, [8, 3])
        self.assertIn("1/2 idle", log.getvalue())
        self.assertIn("1 active with no usable", log.getvalue())
        self.assertIn("1 missing both", log.getvalue())
        self.assertIn("No usable locations", log.getvalue())
