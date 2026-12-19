"""Environment variable helpers."""

from __future__ import annotations

import os


_FALSE = frozenset(('0', 'false', 'no', 'off'))
_TRUE = frozenset(('1', 'true', 'yes', 'on'))


def env_flag_enabled(name: str) -> bool:
    """Return True unless the variable is explicitly set to a falsy value."""
    raw = os.environ.get(name)
    return raw is None or raw.strip().lower() not in _FALSE


def env_flag_strict_on(name: str) -> bool:
    """Return True when the variable is unset or explicitly set to a truthy value."""
    raw = os.environ.get(name)
    return raw is None or raw.strip().lower() in _TRUE


def env_mode_with_fallback(primary: str, fallback: str) -> str:
    """Read ``primary``, falling back to ``fallback`` (default ``'1'``)."""
    raw = os.environ.get(primary, '').strip().lower()
    return raw or os.environ.get(fallback, '').strip().lower() or '1'


def env_int(
        name: str,
        default: int | None,
        *,
        minimum: int | None = None,
        clamp: bool = False,
) -> int | None:
    """Parse an integer environment variable, falling back to ``default``.

    When ``minimum`` is given and the parsed value is smaller, returns
    ``minimum`` if ``clamp`` is True and ``default`` otherwise.
    """
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    if minimum is not None and value < minimum:
        return minimum if clamp else default
    return value
