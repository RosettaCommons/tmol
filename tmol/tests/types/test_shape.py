import unittest


class testShape(unittest.TestCase):
    def test(self):
        from tmol.types._shape import Shape

        s = Shape.spec

        class AssertInvalidSpec:
            def __init__(self, case):
                self.case = case

            def __getitem__(self, v):
                with self.case.assertRaises(ValueError, msg=repr(v)):
                    v = s[v]
                    self.case.fail(repr(v))
                return None

        inv = AssertInvalidSpec(self)

        invalid_specs = [
            inv[::1],
            inv[:, ::1],
            inv[3:],
            inv["test"],
            inv[1, "test"],
            inv[::1, ::1],
            inv[3, ...],
            inv[..., ...],
        ]

        assert not any(invalid_specs)

        examples = [
            # ndim and shape
            {
                "spec": s[:],
                "valid": [(1,), (10,)],
                "invalid": [(), (2, 2), (10, 10, 10)],
            },
            {
                "spec": s[:, :],
                "valid": [(10, 3), (2, 2), (1, 10)],
                "invalid": [(1,), (3,), (10, 10, 3)],
            },
            {"spec": s[3], "valid": [(3,)], "invalid": [(1,), (1, 3), (3, 3)]},
            {
                "spec": s[:, 3],
                "valid": [(1, 3), (3, 3), (10, 3)],
                "invalid": [(1,), (3,), (3, 1), (1, 1, 1)],
            },
            {
                "spec": s[1, 3],
                "valid": [(1, 3)],
                "invalid": [(3,), (3, 3), (3, 1), (1, 3, 3)],
            },
            {
                "spec": s[..., 3],
                "valid": [(3,), (100, 1, 3), (1, 3)],
                "invalid": [(3, 1), (1,)],
            },
            {
                "spec": s[..., :, 3],
                "valid": [(100, 1, 3), (1, 3)],
                "invalid": [(3, 1), (1,), (3,)],
            },
        ]

        for e in examples:
            spec = e["spec"]

            for v in e["valid"]:
                self.assertValid(spec, v)

            for v in e["invalid"]:
                self.assertInvalid(spec, v)

        # Equal dimensions must compare by value, including integers outside
        # CPython's small-integer cache.
        large_dim = int("1000")
        self.assertValid(s[large_dim], (int("1000"),))

    def assertValid(self, spec, array, msg=None):
        spec.validate(array)

    def assertInvalid(self, spec, array, msg=None):
        with self.assertRaises(ValueError):
            spec.validate(array)
            self.fail("spec: %r matched invalid array shape: %s" % (spec, array.shape))


def test_shape_and_dim_value_semantics():
    import copy
    import pickle
    import weakref
    import attr
    import pytest
    from tmol.types._shape import Dim, Shape

    shape = Shape.spec[..., 3]
    dim = Dim(3)

    assert weakref.ref(shape)() is shape
    assert weakref.ref(dim)() is dim
    assert pickle.loads(pickle.dumps(shape)) == shape
    assert pickle.loads(pickle.dumps(dim)) == dim
    assert copy.copy(shape) == shape
    assert copy.copy(dim) == dim
    assert Shape.spec[2] < Shape.spec[3]
    assert Dim(2) < Dim(3)
    assert Dim(None) <= Dim(None)
    assert shape.validate(iter([2, 3]))

    class UnitDim(Dim):
        def __init__(self):
            super().__init__(3)

    assert type(copy.copy(UnitDim())) is UnitDim
    assert copy.copy(UnitDim()).size == 3
    assert str(attr.evolve(Shape.spec[3], dims=(4,))) == "[4]"

    restored = Shape.__new__(Shape)
    restored.__setstate__({"dims": (Dim(Ellipsis), Dim(3))})
    assert restored == shape
    assert restored.validate((2, 3))

    with pytest.raises(AttributeError):
        del shape.dims
    with pytest.raises(AttributeError):
        del dim.size
