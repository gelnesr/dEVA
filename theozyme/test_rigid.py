import unittest

import numpy as np

from .rigid import RigidResidue, ideal_cb, local_frame


class RigidResidueTests(unittest.TestCase):
    def setUp(self):
        self.n = np.array([-1.0, 0.0, 0.0])
        self.ca = np.array([0.0, 0.0, 0.0])
        self.c = np.array([0.0, 1.4, 0.0])

    def test_glycine_uses_virtual_cb_without_placing_it(self):
        residue = RigidResidue(1, 'GLY', 'A', {'CA': self.ca},
                               self.n, self.c)

        self.assertTrue(residue.virtual_cb)
        self.assertNotIn('CB', residue.atoms)
        np.testing.assert_allclose(residue.cb_ref, ideal_cb(self.n, self.ca, self.c))
        R, t = residue.transform_for(self.n, self.ca, self.c)
        np.testing.assert_allclose(R, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(t, 0.0, atol=1e-12)
        self.assertEqual(set(residue.placed(R, t)), {'CA'})

    def test_glycine_frame_follows_a_moved_backbone(self):
        residue = RigidResidue(1, 'GLY', 'A', {'CA': self.ca},
                               self.n, self.c)
        angle = np.radians(37.0)
        rotation = np.array([
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ])
        shift = np.array([2.0, -3.0, 4.0])
        n_new = rotation @ self.n + shift
        ca_new = rotation @ self.ca + shift
        c_new = rotation @ self.c + shift

        R, t = residue.transform_for(n_new, ca_new, c_new)

        np.testing.assert_allclose(residue.placed(R, t)['CA'], ca_new,
                                   atol=1e-12)
        np.testing.assert_allclose(R @ residue.cb_ref + t,
                                   ideal_cb(n_new, ca_new, c_new), atol=1e-12)

    def test_residue_with_cb_keeps_observed_frame(self):
        cb = ideal_cb(self.n, self.ca, self.c)
        residue = RigidResidue(2, 'ALA', 'A',
                               {'CA': self.ca, 'CB': cb}, self.n, self.c)

        self.assertFalse(residue.virtual_cb)
        np.testing.assert_array_equal(residue.cb_ref, cb)
        np.testing.assert_array_equal(
            residue.frame_ref, local_frame(self.ca, cb, self.n))


if __name__ == '__main__':
    unittest.main()
