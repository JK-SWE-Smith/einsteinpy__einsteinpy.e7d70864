"""Just-in-time compiler.

Wraps numba if it is available as a module, uses an identity
decorator instead.

"""
import inspect
import warnings

__all__ = ["jit"]


def ijit(first=None, *args, **kwargs):
    """Identity JIT, returns unchanged function."""
    if first is not None:
        # Called as @jit (without parentheses) - first is the function
        return first
    else:
        # Called as @jit() or @jit(options) - returns a decorator
        def decorator(func):
            return func
        return decorator


try:
    import numba

    jit = numba.njit
except ImportError:
    warnings.warn(
        "Could not import numba package. All einsteinpy "
        "functions will work properly but the CPU intensive "
        "algorithms will be slow. Consider installing numba to "
        "boost performance."
    )
    jit = ijit
