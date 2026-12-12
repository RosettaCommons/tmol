import unittest
from types import SimpleNamespace

import numpy as np
import torch

from tmol.io._methyl_branches import (
    build_methyl_branch_plan,
    normalize_methyl_branches,
)


class Native:
    def __init__(self, residue="VAL"):
        n = (
            ("CB", "CA", "CG1", "CG2", "HB")
            if residue == "VAL"
            else ("CG", "CB", "CD1", "CD2", "HG")
        )
        self.atom_name = np.array([*n, "H11", "H12", "H13", "H21", "H22", "H23"])
        self.element = np.array(["C"] * 4 + ["H"] * 7)
        self.res_name = np.array([residue] * 11)
        self.chain_id = np.array(["A"] * 11)
        self.res_id = np.ones(11, int)
        self.formal_charge = np.zeros(11, int)
        self.isotope = np.zeros(11, int)
        self.edges = np.array(
            [(0, i, 1) for i in (1, 2, 3, 4)]
            + [(2, i, 1) for i in (5, 6, 7)]
            + [(3, i, 1) for i in (8, 9, 10)]
        )
        self.bonds = SimpleNamespace(as_array=lambda: self.edges)

    def __len__(self):
        return len(self.atom_name)

    def get_annotation_categories(self):
        return [
            "atom_name",
            "element",
            "res_name",
            "chain_id",
            "res_id",
            "formal_charge",
            "isotope",
        ] + (["nhyd"] if hasattr(self, "nhyd") else [])

    def get_annotation(self, k):
        return getattr(self, k)


def fixture(residue="VAL"):
    native = Native(residue)
    xyz = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0]],
        dtype=torch.float64,
    )
    bt = SimpleNamespace(
        base_name=residue,
        atom_to_idx={n: i for i, n in enumerate(native.atom_name)},
        icoors_index={n: i for i, n in enumerate(native.atom_name)},
        ideal_coords=np.concatenate([xyz.numpy(), np.zeros((7, 3))]),
    )
    pose = SimpleNamespace(
        block_type_ind64=torch.tensor([[0]]),
        block_coord_offset=torch.tensor([[0]]),
        packed_block_types=SimpleNamespace(active_block_types=[bt]),
    )
    return native, pose, xyz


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

    def test_chemistry_guards(self):
        for modification in [
            "isotope",
            "charge",
            "hcharge",
            "element",
            "order",
            "extra",
            "resname",
        ]:
            n, p, x = fixture()
            if modification == "isotope":
                n.isotope[5] = 2
            if modification == "charge":
                n.formal_charge[2] = 1
            if modification == "hcharge":
                n.formal_charge[5] = 1
            if modification == "element":
                n.element[5] = "D"
            if modification == "order":
                n.edges[0, 2] = 2
            if modification == "extra":
                n.edges = np.concatenate([n.edges, [[5, 6, 1]]])
            if modification == "resname":
                n.res_name[2] = "MOD"
            self.assertEqual(build_methyl_branch_plan(n, p), (), modification)

    def test_source_guards(self):
        n, p, x = fixture()
        s = Native()
        s.isotope[5] = 2
        self.assertEqual(build_methyl_branch_plan(n, p, source=s), ())
        s = Native()
        s.formal_charge[5] = 1
        self.assertEqual(build_methyl_branch_plan(n, p, source=s), ())
        s = Native()
        s.element[5] = "D"
        self.assertEqual(build_methyl_branch_plan(n, p, source=s), ())

    def test_heavy_only_source_and_single_pose(self):
        n, p, x = fixture()
        s = Native()
        for k in s.get_annotation_categories():
            setattr(s, k, getattr(s, k)[:4])
        s.edges = s.edges[(s.edges[:, :2] < 4).all(1)]
        diag = {}
        self.assertEqual(
            len(build_methyl_branch_plan(n, p, source=s, diagnostics=diag)), 1
        )
        self.assertEqual(diag["qualified_residues"], 1)
        self.assertEqual(diag["skipped_residues"], 0)
        p.block_type_ind64 = torch.tensor([[0], [0]])
        with self.assertRaisesRegex(ValueError, "single"):
            build_methyl_branch_plan(n, p)

    def test_invalid_template_and_source_identity(self):
        n, p, x = fixture()
        p.packed_block_types.active_block_types[0].ideal_coords[2, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            build_methyl_branch_plan(n, p)
        n, p, x = fixture()
        s = Native()
        s.res_name[2] = "MOD"
        self.assertEqual(build_methyl_branch_plan(n, p, source=s), ())

    def test_icoor_order_differs_from_atom_order(self):
        n, p, x = fixture()
        bt = p.packed_block_types.active_block_types[0]
        original = build_methyl_branch_plan(n, p)
        order = np.array([4, 2, 7, 0, 8, 1, 9, 3, 10, 5, 6])
        bt.ideal_coords = bt.ideal_coords[order]
        bt.icoors_index = {
            name: int(np.flatnonzero(order == index)[0])
            for name, index in bt.atom_to_idx.items()
        }
        self.assertEqual(build_methyl_branch_plan(n, p), original)

    def test_explicit_and_implicit_h_contract(self):
        n, p, x = fixture()
        s = Native()
        s.nhyd = np.zeros(len(s), int)
        self.assertEqual(len(build_methyl_branch_plan(n, p, source=s)), 1)
        s.nhyd[:] = 3
        s.nhyd[0] = (
            1  # Stale source nhyd cannot override complete explicit branch graph.
        )
        self.assertEqual(len(build_methyl_branch_plan(n, p, source=s)), 1)
        for k in s.get_annotation_categories():
            setattr(s, k, getattr(s, k)[:4])
        s.edges = s.edges[(s.edges[:, :2] < 4).all(1)]
        self.assertEqual(len(build_methyl_branch_plan(n, p, source=s)), 1)
        s.nhyd[2] = 0
        self.assertEqual(build_methyl_branch_plan(n, p, source=s), ())
        s.nhyd[2] = 3
        s.nhyd[0] = 0
        self.assertEqual(build_methyl_branch_plan(n, p, source=s), ())

    def test_native_formal_charge_neutrality(self):
        n, p, x = fixture()
        n.formal_charge[2:4] = 1
        self.assertEqual(build_methyl_branch_plan(n, p), ())

    def test_source_hidden_substituents(self):
        for change in [
            "renamed_deuterium",
            "extra_bond",
            "changed_order",
            "missing_bond",
            "partial_h",
        ]:
            n, p, x = fixture()
            s = Native()
            if change == "renamed_deuterium":
                s.atom_name[5] = "D11"
                s.element[5] = "D"
            if change == "extra_bond":
                s.edges = np.concatenate([s.edges, [[2, 1, 1]]])
            if change == "changed_order":
                s.edges[1, 2] = 2
            if change == "missing_bond":
                s.edges = np.delete(s.edges, 1, axis=0)
            if change == "partial_h":
                s.edges = np.delete(s.edges, 4, axis=0)
            self.assertEqual(build_methyl_branch_plan(n, p, source=s), (), change)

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
