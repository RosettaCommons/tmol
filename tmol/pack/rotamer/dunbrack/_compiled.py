from tmol._load_ext import _load_bridge

_bridge = _load_bridge()


def _dun_sample_chi(*args):
    return _bridge.dun_sample_chi(list(args[:-1]), int(args[-1]))
