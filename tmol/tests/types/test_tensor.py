import attr
import numpy
import pytest
import torch

import tmol.types._tensor as tensor
from tmol.tests import requires_cuda
from tmol.types._array import Casting, NDArray
from tmol.types._shape import Shape
from tmol.types._tensor import TensorGroup
from tmol.types._torch import Tensor, _like_kwargs
from tmol.types._validators import _get_validator


@attr.s(auto_attribs=True, frozen=True, slots=True)
class SubGroup(TensorGroup):
    a: Tensor[float][...]
    b: Tensor[float][..., 5]


@attr.s(auto_attribs=True, frozen=True, slots=True)
class MultiGroup(TensorGroup):
    g1: SubGroup
    g2: SubGroup
    idx: Tensor[int][..., 2]


@attr.s(auto_attribs=True, frozen=True)
class _HetSubGroup(TensorGroup):
    s: Tensor[torch.float32][..., 3, 3]


@attr.s(auto_attribs=True, frozen=True)
class _HetGroup(TensorGroup):
    s: Tensor[torch.float32][..., 3]
    d: Tensor[torch.float64][...]
    sub: _HetSubGroup


def _assert_multi_shapes(group, batch_shape):
    assert group.g1.a.shape == batch_shape
    assert group.g1.b.shape == (*batch_shape, 5)
    assert group.g2.a.shape == batch_shape
    assert group.g2.b.shape == (*batch_shape, 5)
    assert group.idx.shape == (*batch_shape, 2)


def _assert_het_kwargs(group, s_kw, d_kw, sub_kw):
    assert _like_kwargs(group.s) == s_kw
    assert _like_kwargs(group.d) == d_kw
    assert _like_kwargs(group.sub.s) == sub_kw


def _like(dtype, device):
    return dict(dtype=dtype, layout=torch.strided, device=device)


def test_attr_checking():
    @attr.s(auto_attribs=True, frozen=True, slots=True)
    class NoBroadcastShape(TensorGroup):
        no_broadcast: NDArray[int][:]
        broadcast: NDArray[int][..., 2]

    @attr.s(auto_attribs=True, frozen=True, slots=True)
    class NonFixedShape(TensorGroup):
        non_fixed: NDArray[int][..., :]
        broadcast: NDArray[int][..., 2]

    # Safely initialize with manual input
    inv = NoBroadcastShape(numpy.arange(10), numpy.arange(20).reshape(10, 2))
    r = inv[:5]
    numpy.testing.assert_allclose(r.no_broadcast, numpy.arange(5))
    numpy.testing.assert_allclose(r.broadcast, numpy.arange(20).reshape(10, 2)[:5])

    # Require broadcast shape for constructors
    for cls in (NoBroadcastShape, NonFixedShape):
        with pytest.raises(TypeError):
            cls.empty(5)

    @attr.s(auto_attribs=True, frozen=True, slots=True)
    class InvalidAttrType(TensorGroup):
        array: NDArray[int][...]
        other: str

    # Detect attribute type errors on indexing
    v = InvalidAttrType(numpy.arange(10), "arange")
    with pytest.raises(TypeError):
        v[:5]


def test_nested_group():
    s = MultiGroup.ones((3, 5))
    _assert_multi_shapes(s, (3, 5))
    _assert_multi_shapes(s[0], (5,))

    sg = SubGroup.full((5), numpy.pi)
    numpy.testing.assert_allclose(sg.a, torch.full((5,), numpy.pi))
    numpy.testing.assert_allclose(sg.b, torch.full((5, 5), numpy.pi))

    # FrozenInstance prevents direct assignment to members; slice assignment updates them.
    with pytest.raises(attr.exceptions.FrozenInstanceError):
        s[0].g1 = sg
    s[0].g1[:] = sg

    numpy.testing.assert_allclose(s.g1.a[0], torch.full((5,), numpy.pi))
    numpy.testing.assert_allclose(s.g1.b[0], torch.full((5, 5), numpy.pi))
    numpy.testing.assert_allclose(s.g1.a[1], torch.full((5,), 1.0))
    numpy.testing.assert_allclose(s.g1.b[1], torch.full((5, 5), 1.0))


def test_tensor_group_reshape():
    start = MultiGroup.full(10, numpy.pi)
    _assert_multi_shapes(start, (10,))

    reshape = start.reshape((2, 5))
    _assert_multi_shapes(reshape, (2, 5))
    _assert_multi_shapes(start.reshape(5, -1), (5, 2))
    _assert_multi_shapes(reshape.reshape(-1), (10,))


def test_tensor_group_invalid_reshape():
    @attr.s(auto_attribs=True)
    class InvalidType(TensorGroup):
        a: int  # Invalid non-tensor member
        b: Tensor[float][...]
        c: Tensor[float][..., 2]

    inv = InvalidType(a=1, b=torch.empty(10), c=torch.empty((10, 2)))
    with pytest.raises(TypeError):
        inv.reshape((5, 2))

    valid_tensor = SubGroup.empty(10)
    valid_tensor.reshape(5, 2)
    with pytest.raises(RuntimeError):
        valid_tensor.reshape(20)


@pytest.mark.parametrize(
    ("array_type", "backend"),
    [(NDArray, numpy), (Tensor, torch)],
    ids=["numpy", "torch"],
)
def test_tensorgroup_smoke(array_type, backend):
    @attr.s(auto_attribs=True, frozen=True, slots=True)
    class SimpleGroup(TensorGroup):
        a: array_type[float][...]
        coord: array_type[float][..., 3]

    for ctor, ref_fn, arg, extra in (
        (SimpleGroup.zeros, backend.zeros, (10,) if backend is numpy else 10, ()),
        (SimpleGroup.ones, backend.ones, 10, ()),
        (SimpleGroup.full, backend.full, 10, (numpy.pi,)),
    ):
        val = ctor(arg, *extra)
        numpy.testing.assert_allclose(val.a, ref_fn((10,), *extra))
        numpy.testing.assert_allclose(val.coord, ref_fn((10, 3), *extra))

    for shape in ((10,), (10, 100)):
        val = SimpleGroup.empty(shape[0] if len(shape) == 1 else shape)
        assert val.a.shape == shape
        assert val.coord.shape == (*shape, 3)


def test_tensorgroup_cat():
    @attr.s(auto_attribs=True, frozen=True, slots=True)
    class S(TensorGroup):
        a: Tensor[float][...]
        b: NDArray[float][..., 5]

    @attr.s(auto_attribs=True, frozen=True, slots=True)
    class M(TensorGroup):
        s: S
        foo: Tensor[int][..., 2]

    m1, m2 = M.full((3, 3), 1), M.full((3, 7), 2)
    for dim in (1, -1):
        m3 = tensor._cat((m1, m2), dim=dim)
        assert len(m3) == 3
        assert m3.foo.shape == (3, 10, 2)
        assert m3.s.shape == (3, 10)
        numpy.testing.assert_array_equal(
            m3.foo, numpy.concatenate((m1.foo, m2.foo), axis=1)
        )
        numpy.testing.assert_array_equal(
            m3.s.a, numpy.concatenate((m1.s.a, m2.s.a), axis=1)
        )
        numpy.testing.assert_array_equal(
            m3.s.b, numpy.concatenate((m1.s.b, m2.s.b), axis=1)
        )

    for exc, kw in (
        (RuntimeError, {}),
        (IndexError, {"dim": 3}),
        (ValueError, {"dim": -5}),
    ):
        with pytest.raises(exc):
            tensor._cat((m1, m2), **kw)


def test_tensorgroup_to_dtypes():
    cpu = torch.device("cpu")
    cpu_f, cpu_d = _like(torch.float, cpu), _like(torch.double, cpu)

    cpu_het = _HetGroup.full(10, numpy.pi)
    _assert_het_kwargs(cpu_het, cpu_f, cpu_d, cpu_f)

    cpu_float = cpu_het.to(torch.float)
    _assert_het_kwargs(cpu_float, cpu_f, cpu_f, cpu_f)
    _assert_het_kwargs(cpu_het.to(torch.double), cpu_d, cpu_d, cpu_d)

    # Assert noop if no changes needed.
    assert cpu_het.to(torch.float) is not cpu_het
    assert cpu_float.to(torch.float) is cpu_float


@requires_cuda
def test_tensorgroup_to_device():
    cpu = torch.device("cpu")
    cuda = torch.device("cuda", torch.cuda.current_device())
    cpu_f, cpu_d = _like(torch.float, cpu), _like(torch.double, cpu)
    cuda_f, cuda_d = _like(torch.float, cuda), _like(torch.double, cuda)

    cpu_het = _HetGroup.full(10, numpy.pi)
    _assert_het_kwargs(cpu_het, cpu_f, cpu_d, cpu_f)

    cuda_het = cpu_het.to(torch.device("cuda"))
    _assert_het_kwargs(cuda_het, cuda_f, cuda_d, cuda_f)

    cuda_float = cpu_het.to(torch.device("cuda"), torch.float)
    _assert_het_kwargs(cuda_float, cuda_f, cuda_f, cuda_f)
    _assert_het_kwargs(cuda_float.to(torch.double), cuda_d, cuda_d, cuda_d)


def test_tensor_subclass_overrides_and_cache_isolation():
    class PositiveArray(NDArray[int][:]):
        @classmethod
        def validate(cls, value):
            super().validate(value)
            if (value < 0).any():
                raise ValueError("negative")
            return True

    neg = numpy.array([-1])
    assert not isinstance(neg, PositiveArray)
    with pytest.raises(ValueError, match="negative"):
        _get_validator(PositiveArray)(neg)

    class FixedTrailing(Tensor[torch.int64]):
        shape = Shape.spec[..., 3]

    z = FixedTrailing.zeros(2)
    assert tuple(z.shape) == (2, 3)
    assert FixedTrailing.validate(z)

    # Cache keys distinguish dtype metadata, int vs float slices, and mutated casting.
    for unit in ("foo", "bar"):
        dt = numpy.dtype("i4", metadata={"unit": unit})
        assert NDArray[dt].zeros(1).dtype.metadata == {"unit": unit}

    assert str(Tensor[torch.double][:, :3].shape) == "[:,3]"
    with pytest.raises(ValueError):
        _ = Tensor[torch.double][:, :3.0]

    strict_arr = NDArray[numpy.int32][:]
    other_arr = NDArray[numpy.int32][:]
    strict_arr.casting = Casting.safe
    assert other_arr.convert(numpy.array([1.5])).tolist() == [1]

    parent_arr = NDArray[numpy.int32]
    parent_arr.casting = Casting.unsafe
    child_arr = parent_arr[:]
    parent_arr.casting = Casting.safe
    assert child_arr.convert(numpy.array([1.5])).tolist() == [1]

    # Mutating shape, parent validate, Shape.validate subclass, and staticmethod validate.
    class ParentT(Tensor[torch.float32][...]):
        pass

    class ChildT(ParentT):
        pass

    assert isinstance(torch.tensor(-1.0), ChildT)
    ParentT.validate = classmethod(lambda _cls, _v: (_ for _ in ()).throw(ValueError()))
    assert not isinstance(torch.tensor(-1.0), ChildT)

    mut_t = Tensor[torch.int64][2]
    check_mut = _get_validator(mut_t)
    mut_t.shape = Shape.spec[3]
    with pytest.raises(TypeError):
        check_mut(torch.zeros(2, dtype=torch.int64))

    class EvenShape(Shape):
        def validate(self, shape):
            super().validate(shape)
            if shape[-1] % 2:
                raise ValueError("must be even")
            return True

    class EvenTensor(Tensor[float]):
        shape = EvenShape((None,))

    assert not isinstance(torch.ones(3), EvenTensor)
    with pytest.raises(TypeError, match="must be even"):
        _get_validator(EvenTensor)(torch.ones(3))

    class StaticValid(Tensor[int][:]):
        @staticmethod
        def validate(_v):
            return True

    assert isinstance(torch.ones(3), StaticValid)


def test_tensorgroup_custom_ctor_and_empty_shape():
    @attr.s(auto_attribs=True, init=False)
    class Swapped(TensorGroup):
        a: Tensor[int][...]
        b: Tensor[int][...]

        def __init__(self, b, a):
            self.b = b
            self.a = a

    s = Swapped(a=torch.tensor([1]), b=torch.tensor([2]))
    assert (s[0].a.item(), s[0].b.item()) == (1, 2)

    @attr.s(auto_attribs=True)
    class DeferredGroup(TensorGroup):
        v: "Tensor[torch.float32][...]"

    dg = DeferredGroup(torch.ones(3))
    dg[1] = DeferredGroup(torch.tensor(7.0))
    assert dg.v.tolist() == [1.0, 7.0, 1.0]
    with pytest.raises(TypeError):
        _ = dg[0]
    attr.resolve_types(DeferredGroup, localns={"Tensor": Tensor, "torch": torch})
    assert dg[0].v.item() == 1.0

    @attr.s(auto_attribs=True)
    class EmptyGroup(TensorGroup):
        pass

    with pytest.raises(AssertionError):
        _ = EmptyGroup().shape
