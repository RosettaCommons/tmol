"""Type annotations for multidimensional tensors."""

import collections.abc
import functools
import inspect
from operator import attrgetter
import typing

import attr

from ._converters import _register_converter
from ._shape import Shape, _compile_shape_spec
from ._subscriptable import SubscriptableType
from ._validators import _register_validator

_NOTHING = object()


def _make_tensor_matcher(cls):
    tensortype = cls._tensortype
    dtype = cls.dtype
    has_ellipsis, min_ndim, fixed = _compile_shape_spec(cls.shape.dims)

    if has_ellipsis:

        def match(v):
            if not (isinstance(v, tensortype) and v.dtype == dtype):
                return False
            s = v.shape
            if len(s) < min_ndim:
                return False
            for axis, expected in fixed:
                if s[axis] != expected:
                    return False
            return True

    else:

        def match(v):
            if not (isinstance(v, tensortype) and v.dtype == dtype):
                return False
            s = v.shape
            if len(s) != min_ndim:
                return False
            for axis, expected in fixed:
                if s[axis] != expected:
                    return False
            return True

    return match


def _lookup_validate(cls):
    for base in cls.__mro__:
        if "validate" in base.__dict__:
            return base.__dict__["validate"]
    return None


def _uses_default_validate(cls) -> bool:
    return (
        _lookup_validate(cls) is _TensorType.__dict__["validate"]
        and type(cls.shape) is Shape
    )


def _make_tensor_validator(cls):
    if not _uses_default_validate(cls):
        return cls.validate

    def validate(value):
        return True if cls._get_matcher()(value) else cls.validate(value)

    validate._isinstance_type = cls
    return validate


class _TensorTypeMeta(SubscriptableType):
    def _get_matcher(self):
        validate_attr = _lookup_validate(self)
        cached = self.__dict__.get("_match_cache")
        if (
            cached is not None
            and cached[0] is self.dtype
            and cached[1] is self.shape
            and cached[2] is self._tensortype
            and cached[3] is validate_attr
        ):
            return cached[4]
        if (
            validate_attr is _TensorType.__dict__["validate"]
            and type(self.shape) is Shape
        ):
            match_fn = _make_tensor_matcher(self)
        else:

            def match_fn(v):
                try:
                    self.validate(v)
                    return True
                except (TypeError, ValueError):
                    return False

        self._match_cache = (
            self.dtype,
            self.shape,
            self._tensortype,
            validate_attr,
            match_fn,
        )
        return match_fn

    def __instancecheck__(self, instance):
        return self._get_matcher()(instance)

    def __repr__(self):
        return f"{self.__name__}[{self.dtype!r}]{self.shape!s}"


class _TensorType(metaclass=_TensorTypeMeta):
    _module: typing.ClassVar
    _tensortype: typing.ClassVar

    _dtype_arg: typing.ClassVar = _NOTHING
    _shape_arg: typing.ClassVar = _NOTHING

    dtype: typing.ClassVar = None
    shape: typing.ClassVar = Shape.spec[...]

    @classmethod
    def _shape_meta(cls):
        shape = cls.shape
        cached = cls.__dict__.get("_tmol_shape_meta")
        if cached is not None and cached[0] is shape:
            return cached
        dims = shape.dims
        is_scalar_1 = len(dims) == 1 and dims[0].size == 1
        subshape = tuple(d.size for d in dims[1:])
        fixed_subshape = all(isinstance(i, int) for i in subshape)
        meta = (shape, is_scalar_1, subshape, fixed_subshape)
        cls._tmol_shape_meta = meta
        return meta

    @classmethod
    def _after_subscription(cls, item):
        if cls._dtype_arg is _NOTHING:
            cls._dtype_arg = item
            cls.dtype = cls._convert_dtype(item)
        elif cls._shape_arg is _NOTHING:
            cls._shape_arg = item
            cls.shape = Shape(item if isinstance(item, tuple) else (item,))
            cls._shape_meta()
        else:
            raise TypeError(f"{cls} is not a generic class, fully specified.")

        return cls

    @classmethod
    def _convert_dtype(cls, dtype):
        raise NotImplementedError(f"{cls}._convert_dtype")

    @classmethod
    def validate(cls, value):
        if not isinstance(value, cls._tensortype):
            raise TypeError(f"expected {cls._tensortype!r}, received {type(value)!r}")
        if value.dtype != cls.dtype:
            raise TypeError(f"expected {cls.dtype!r}, received {value.dtype!r}")
        try:
            cls.shape.validate(value.shape)
        except ValueError as err:
            raise TypeError(f"Tensor shape validation failed {err}") from err
        return True

    @classmethod
    def _expanded_shape(cls, shape):
        if isinstance(shape, int):
            shape = (shape,)
        elif not isinstance(shape, tuple):
            shape = tuple(shape)

        spec, _, subshape, fixed_subshape = cls._shape_meta()
        if not _compile_shape_spec(spec.dims)[0]:
            raise TypeError(f"Tensor must be of broadcast shape: {cls}")
        if not fixed_subshape:
            raise TypeError(f"Tensor must be fixed size in non-broadcast dims: {cls}")

        return shape + subshape

    @classmethod
    def zeros(cls, shape, **kwargs):
        return cls._module.zeros(cls._expanded_shape(shape), dtype=cls.dtype, **kwargs)

    @classmethod
    def ones(cls, shape, **kwargs):
        return cls._module.ones(cls._expanded_shape(shape), dtype=cls.dtype, **kwargs)

    @classmethod
    def empty(cls, shape, **kwargs):
        return cls._module.empty(cls._expanded_shape(shape), dtype=cls.dtype, **kwargs)

    @classmethod
    def full(cls, shape, fill_value, **kwargs):
        return cls._module.full(
            cls._expanded_shape(shape), fill_value, dtype=cls.dtype, **kwargs
        )

    @classmethod
    def _broadcasted_shape(cls, instance):
        """Get the "broadcast" dimensions of a given instance."""
        spec, _, subshape, _ = cls._shape_meta()
        if not _compile_shape_spec(spec.dims)[0]:
            raise TypeError(f"Tensor must be of broadcast shape: {cls}")

        instance_shape = instance.shape
        if not subshape:
            return instance_shape
        assert len(instance_shape) >= len(subshape)
        return instance_shape[: -len(subshape)]


class TensorGroup:
    """Mixin for immutable structures whose fields are tensors or tensor groups."""

    @classmethod
    def _group_meta(cls):
        attrs = cls.__attrs_attrs__
        types_sig = tuple(a.type for a in attrs)
        cached = cls.__dict__.get("_tmol_group_meta")
        if cached is not None and cached[0] == types_sig:
            return cached[1]
        fields_info = tuple((a.name, attrgetter(a.name), a.type) for a in attrs)
        is_pure = all(issubclass(a.type, (_TensorType, TensorGroup)) for a in attrs)
        init_params = tuple(inspect.signature(cls.__init__).parameters.values())[1:]
        can_positional = (
            all(a.init and not a.kw_only for a in attrs)
            and len(init_params) == len(attrs)
            and all(
                p.name == a.name
                and p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
                for p, a in zip(init_params, attrs)
            )
        )
        meta = (fields_info, is_pure, can_positional)
        cls._tmol_group_meta = (types_sig, meta)
        return meta

    @classmethod
    def _construct(cls, values):
        fields_info, _, can_positional = cls._group_meta()
        if can_positional:
            return cls(*values)
        return cls(**{name: v for (name, _, _), v in zip(fields_info, values)})

    def _rebuild(self, values):
        cls = type(self)
        fields_info, _, can_positional = cls._group_meta()
        if can_positional:
            return cls(*values)
        return attr.evolve(
            self, **{name: v for (name, _, _), v in zip(fields_info, values)}
        )

    @property
    def _pure_tensor(self):
        return type(self)._group_meta()[1]

    def _check_pure_tensor(self):
        if not type(self)._group_meta()[1]:
            raise TypeError("All fields must be TensorType or TensorGroup.")

    @classmethod
    def _field_getters(cls):
        attrs = cls.__attrs_attrs__
        cached = cls.__dict__.get("_tmol_field_getters")
        if cached is not None and cached[0] is attrs:
            return cached[1]
        getters = tuple(attrgetter(a.name) for a in attrs)
        cls._tmol_field_getters = (attrs, getters)
        return getters

    def __getitem__(self, idx):
        fields_info, is_pure, _ = type(self)._group_meta()
        if not is_pure:
            raise TypeError("All fields must be TensorType or TensorGroup.")
        return self._rebuild([getter(self)[idx] for _, getter, _ in fields_info])

    def __setitem__(self, idx, value):
        for getter in type(self)._field_getters():
            getter(self)[idx] = getter(value)

    def reshape(self, *shape):
        fields_info, is_pure, _ = type(self)._group_meta()
        if not is_pure:
            raise TypeError("All fields must be TensorType or TensorGroup.")
        if len(shape) == 1 and isinstance(shape[0], collections.abc.Sequence):
            shape = tuple(shape[0])
        return self._rebuild(
            [
                getter(self).reshape(ftype._expanded_shape(shape))
                for _, getter, ftype in fields_info
            ]
        )

    @property
    def shape(self):
        return self._broadcasted_shape(self)

    def __len__(self):
        return self.shape[0]

    @classmethod
    def full(cls, shape, fill_value, **kwargs):
        return cls._construct(
            [
                ftype.full(shape, fill_value, **kwargs)
                for _, _, ftype in cls._group_meta()[0]
            ]
        )

    @classmethod
    def zeros(cls, shape, **kwargs):
        return cls._construct(
            [ftype.zeros(shape, **kwargs) for _, _, ftype in cls._group_meta()[0]]
        )

    @classmethod
    def ones(cls, shape, **kwargs):
        return cls._construct(
            [ftype.ones(shape, **kwargs) for _, _, ftype in cls._group_meta()[0]]
        )

    @classmethod
    def empty(cls, shape, **kwargs):
        return cls._construct(
            [ftype.empty(shape, **kwargs) for _, _, ftype in cls._group_meta()[0]]
        )

    @classmethod
    def _broadcasted_shape(cls, instance):
        fields_info = cls._group_meta()[0]
        if not fields_info:
            raise AssertionError("Group contained inconsistent shapes: set()")
        _, first_getter, first_type = fields_info[0]
        shape = first_type._broadcasted_shape(first_getter(instance))
        for _, getter, ftype in fields_info[1:]:
            other = ftype._broadcasted_shape(getter(instance))
            if other != shape:
                raise AssertionError(
                    f"Group contained inconsistent shapes: {set((shape, other))}"
                )
        return shape

    @classmethod
    def _expanded_shape(cls, shape):
        return shape

    def to(self, *args, **kwargs):
        """Perform dtype/device conversion for all subtensors.

        Note that this may be an invalid operations if the TensorGroup contains
        heterogenous tensor dtypes.

        Performs Tensor dtype and/or device conversion. A :class:`torch.dtype`
        and :class:`torch.device` are inferred from the arguments of
        ``self.to(*args, **kwargs)``.

        If all subtensors already have the correct dtype and device then
        ``self`` is returned.
        """
        fields_info, is_pure, _ = type(self)._group_meta()
        if not is_pure:
            raise TypeError("All fields must be TensorType or TensorGroup.")

        changed = False
        values = []
        for _, getter, _ in fields_info:
            val = getter(self)
            new_val = val.to(*args, **kwargs)
            if new_val is not val:
                changed = True
            values.append(new_val)

        return self._rebuild(values) if changed else self


def _cat(seq, dim=0, out=None):
    """Concatenate tensors or compatible tensor groups along a dimension."""
    first, *rest = seq
    return _cat_internal(first, rest, dim=dim, out=out)


@functools.singledispatch
def _cat_internal(first_element, rest, dim=0, out=None):
    raise NotImplementedError(
        f"Unknown tensor type for cat, needs _cat_internal overload: {first_element}"
    )


@_cat_internal.register(TensorGroup)
def _cat_tensorgroup(first, rest, dim=0, out=None):
    if out is not None:
        raise NotImplementedError("TensorGroup cat does not support 'out' parameter.")
    cls = type(first)
    fields_info = cls._group_meta()[0]

    if dim < 0:
        ndim = len(cls._broadcasted_shape(first))
        for v in rest:
            if len(type(v)._broadcasted_shape(v)) != ndim:
                raise ValueError("Can not broadcast cat with negative dimension.")

        real_dim = ndim + dim
        if real_dim < 0:
            raise ValueError(f"Specified dim: {dim} execeeding ndim: {ndim}")
        dim = real_dim

    return cls._construct(
        [
            _cat([getter(first), *(getter(e) for e in rest)], dim=dim)
            for _, getter, _ in fields_info
        ]
    )


_register_validator(
    lambda t: inspect.isclass(t) and issubclass(t, _TensorType),
    _make_tensor_validator,
)
_register_converter(
    lambda t: inspect.isclass(t) and issubclass(t, _TensorType), lambda t: t.convert
)
