"""Mixins for attrs-class type conversion and validation."""

from operator import attrgetter

from . import _converters as converters
from . import _validators as validators


class ConvertAttrs:
    """Convert attrs fields according to their declared annotations."""

    def __attrs_post_init__(self) -> None:
        cls = type(self)
        attrs = cls.__attrs_attrs__
        types_sig = tuple(a.type for a in attrs)
        gen = (converters._registry_generation, validators._registry_generation)
        cached = cls.__dict__.get("_tmol_convert_plan")
        if cached is not None and cached[0] == gen and cached[1] == types_sig:
            plan = cached[2]
        else:
            plan = tuple(
                (a.name, attrgetter(a.name), converters._get_converter(a.type))
                for a in attrs
                if not a.converter
            )
            cls._tmol_convert_plan = (gen, types_sig, plan)
        setattr_ = object.__setattr__
        for name, getter, convert in plan:
            value = getter(self)
            converted = convert(value)
            if converted is not value:
                setattr_(self, name, converted)


class ValidateAttrs:
    """Validate attrs fields according to their declared annotations."""

    def __attrs_post_init__(self) -> None:
        cls = type(self)
        attrs = cls.__attrs_attrs__
        types_sig = tuple(a.type for a in attrs)
        gen = validators._registry_generation
        cached = cls.__dict__.get("_tmol_validate_plan")
        if cached is not None and cached[0] == gen and cached[1] == types_sig:
            plan = cached[2]
        else:
            plan = tuple(
                (a.name, attrgetter(a.name), validators._get_validator(a.type))
                for a in attrs
                if not a.validator
            )
            cls._tmol_validate_plan = (gen, types_sig, plan)
        for name, getter, validate in plan:
            try:
                validate(getter(self))
            except TypeError as e:
                raise TypeError(f"Failed to validate attribute '{name}': {e}") from e
