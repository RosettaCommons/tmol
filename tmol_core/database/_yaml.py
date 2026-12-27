"""Load scoring YAML, avoiding constructor bookkeeping for plain strings."""

import yaml
from yaml.constructor import SafeConstructor
from yaml.nodes import ScalarNode

from tmol_core._yaml import _SAFE_LOADER


class _ParameterLoader(_SAFE_LOADER):
    def __init__(self, stream):
        super().__init__(stream)
        self._scalar_tags = {}

    def resolve(self, kind, value, implicit):
        # Repeated keys, atom names and coefficients have the same implicit
        # tag within this document unless a path-specific resolver is active.
        if kind is ScalarNode and implicit[0] and not self.yaml_path_resolvers:
            tag = self._scalar_tags.get(value)
            if tag is None:
                tag = self._scalar_tags[value] = super().resolve(kind, value, implicit)
            return tag
        return super().resolve(kind, value, implicit)

    def construct_object(self, node, deep=False):
        # The stock string constructor returns the node's value unchanged.
        # Aliases refer to the same node. Other tags, custom constructors and
        # complex nodes must retain the normal SafeLoader dispatch.
        if (
            type(node) is ScalarNode
            and node.tag == self.DEFAULT_SCALAR_TAG
            and self.yaml_constructors.get(node.tag)
            is SafeConstructor.construct_yaml_str
        ):
            return node.value
        return super().construct_object(node, deep)


def _load_yaml(path):
    with open(path) as stream:
        return yaml.load(stream, Loader=_ParameterLoader)
