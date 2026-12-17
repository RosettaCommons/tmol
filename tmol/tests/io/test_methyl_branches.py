import unittest

import numpy as np
import torch

from tests.scientific.io.hydrogens import methyl_input
from tmol.io._methyl_branches import (
    build_methyl_branch_plan,
    normalize_methyl_branches,
)


def fixture(residue="VAL"):
    atoms, pose, xyz = methyl_input(torch.as_tensor, residue)
    return atoms, pose, torch.from_numpy(xyz)


class Tests(unittest.TestCase):
    def test_val_leu_identity_and_relabel(self):
        for residue in ["VAL", "LEU"]:
            native, pose, x = fixture(residue)
            plan = build_methyl_branch_plan(native, pose, source=native)
            self.assertEqual(len(plan), 1)
            out, p = normalize_methyl_branches(x, torch.arange(4), plan)
            self.assertTrue(torch.equal(out, x))
            self.assertEqual(p.tolist(), [0, 1, 2, 3])
            swapped = x[[0, 1, 3, 2]]
            out, p = normalize_methyl_branches(swapped, torch.arange(4), plan)
            self.assertTrue(torch.equal(out, x))
            self.assertTrue(torch.equal(out, swapped[p]))
            self.assertTrue(
                torch.equal(
                    normalize_methyl_branches(out, torch.arange(4), plan)[0], out
                )
            )

    def test_distortion_rotation_translation(self):
        native, pose, x = fixture()
        plan = build_methyl_branch_plan(native, pose)
        x = x + torch.tensor(
            [[0, 0, 0], [0.1, 0.2, -0.1], [0.03, -0.05, 0.1], [0.12, 0, 0.03]],
            dtype=x.dtype,
        )
        q = torch.linalg.qr(torch.randn(3, 3, dtype=x.dtype))[0]
        if torch.det(q) < 0:
            q[:, 0] *= -1
        transformed = x @ q + torch.tensor([3.0, 7.0, -2.0])
        swapped = transformed[[0, 1, 3, 2]]
        self.assertTrue(
            torch.equal(
                normalize_methyl_branches(swapped, torch.arange(4), plan)[0],
                transformed,
            )
        )

    def test_gradient_is_permutation_equivariant(self):
        native, pose, x = fixture()
        plan = build_methyl_branch_plan(native, pose)
        x.requires_grad_()
        sw = x.detach()[[0, 1, 3, 2]].clone().requires_grad_()
        w = torch.arange(12, dtype=x.dtype).reshape(4, 3)
        (normalize_methyl_branches(x, torch.arange(4), plan)[0] * w).sum().backward()
        (normalize_methyl_branches(sw, torch.arange(4), plan)[0] * w).sum().backward()
        torch.testing.assert_close(x.grad, sw.grad[[0, 1, 3, 2]], rtol=0, atol=0)

    def test_nontrivial_packed_mapping(self):
        native, pose, x = fixture()
        plan = build_methyl_branch_plan(native, pose)
        order = torch.tensor([3, 0, 2, 1])
        out, _ = normalize_methyl_branches(x[order][[2, 1, 0, 3]], order, plan)
        self.assertTrue(torch.equal(out, x[order]))

    def test_bad_geometry(self):
        native, pose, x = fixture()
        plan = build_methyl_branch_plan(native, pose)
        bad = x.clone()
        bad[2] = bad[0]
        with self.assertRaisesRegex(ValueError, "coincident"):
            normalize_methyl_branches(bad, torch.arange(4), plan)
        bad = x.clone()
        bad[2, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            normalize_methyl_branches(bad, torch.arange(4), plan)
        bad = x.clone()
        bad[3] = bad[2]
        with self.assertRaisesRegex(ValueError, "planar or numerically unresolved"):
            normalize_methyl_branches(bad, torch.arange(4), plan)

    def test_distorted_nonplanar_geometry_remains_scoreable(self):
        native, pose, _ = fixture()
        plan = build_methyl_branch_plan(native, pose)
        for dtype in (torch.float32, torch.float64):
            for v in (
                -0.050001,
                0.050001,
                -0.05,
                0.05,
                -0.04999,
                0.04999,
                -1e-4,
                1e-4,
                -1e-10,
                1e-10,
            ):
                with self.subTest(dtype=dtype, volume=v):
                    x = torch.tensor(
                        [
                            [0.0, 0.0, 0.0],
                            [1.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0],
                            [np.sqrt(1 - v * v), 0.0, v],
                        ],
                        dtype=dtype,
                        requires_grad=True,
                    )
                    swapped = x.detach()[[0, 1, 3, 2]].clone().requires_grad_()
                    out, permutation = normalize_methyl_branches(
                        x, torch.arange(4), plan
                    )
                    other, _ = normalize_methyl_branches(swapped, torch.arange(4), plan)
                    self.assertEqual(out.dtype, dtype)
                    self.assertTrue(torch.equal(out, x[permutation]))
                    self.assertTrue(torch.equal(out, other))
                    self.assertTrue(
                        torch.equal(
                            normalize_methyl_branches(out, torch.arange(4), plan)[0],
                            out,
                        )
                    )
                    weight = torch.arange(12, dtype=dtype).reshape(4, 3)
                    (out * weight).sum().backward()
                    (other * weight).sum().backward()
                    torch.testing.assert_close(
                        x.grad, swapped.grad[[0, 1, 3, 2]], atol=0, rtol=0
                    )

    def test_planar_or_unresolved_orientation_still_fails(self):
        native, pose, _ = fixture()
        plan = build_methyl_branch_plan(native, pose)
        for v in (-1e-15, 0.0, 1e-15):
            x = torch.tensor(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [np.sqrt(1 - v * v), 0.0, v],
                ],
                dtype=torch.float64,
            )
            with self.assertRaisesRegex(ValueError, "planar or numerically unresolved"):
                normalize_methyl_branches(x, torch.arange(4), plan)

    def test_near_planar_orientation_under_rigid_transform(self):
        native, pose, _ = fixture()
        plan = build_methyl_branch_plan(native, pose)
        q, _ = torch.linalg.qr(
            torch.tensor(
                [[1.0, 2.0, 3.0], [4.0, 2.0, 1.0], [1.0, 5.0, 2.0]], dtype=torch.float64
            )
        )
        if torch.det(q) < 0:
            q[:, 0] *= -1
        for v in (-1e-9, 1e-9):
            x = torch.tensor(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, v]],
                dtype=torch.float64,
            )
            original, _ = normalize_methyl_branches(x, torch.arange(4), plan)
            transformed = x @ q + torch.tensor([0.25, -0.125, 0.0625])
            actual, _ = normalize_methyl_branches(transformed, torch.arange(4), plan)
            self.assertTrue(
                torch.equal(actual, original @ q + torch.tensor([0.25, -0.125, 0.0625]))
            )

    def test_bad_mapping_and_overlap(self):
        n, p, x = fixture()
        plan = build_methyl_branch_plan(n, p)
        for mapping in [
            torch.tensor([0, 1, 2, 2]),
            torch.tensor([0, 1, 2, -1]),
            torch.arange(3),
        ]:
            with self.assertRaises(ValueError):
                normalize_methyl_branches(x, mapping, plan)
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            normalize_methyl_branches(x, torch.arange(4), plan + plan)

    def test_no_reference_access(self):
        n, p, x = fixture()
        p.coords = "unrelated reference must not be accessed"
        plan = build_methyl_branch_plan(n, p)
        p.coords = None
        self.assertEqual(plan, build_methyl_branch_plan(n, p))
        self.assertTrue(
            torch.equal(normalize_methyl_branches(x, torch.arange(4), plan)[0], x)
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
