"""Public Python API for UC_AutoMaiL."""

from importlib import import_module as _import_module

import diy_automl as _implementation

__version__ = _implementation.__version__
__all__ = _implementation.__all__


def __getattr__(name):
    if name == "root_pkg":
        return _import_module(".root_pkg", __name__)
    if not name.startswith("_"):
        try:
            return getattr(_implementation, name)
        except AttributeError:
            pass
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__) | {"root_pkg"})
