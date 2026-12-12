"""
Route decorators that keep endpoint handlers small and readable.

- ``require_service``  : return 503 when the inference service isn't ready.
- ``timed``            : log how long a request took.
- ``handle_errors``    : convert unexpected exceptions into a generic 500
                         (details stay in the server log).
"""

import functools
import logging
import time

from fastapi import HTTPException

logger = logging.getLogger(__name__)


def require_service(service_getter):
    """
    Decorator factory: 503 if ``service_getter()`` returns None.

    Usage::

        @require_service(lambda: service)
        async def search(...): ...
    """
    def decorator(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            if service_getter() is None:
                raise HTTPException(status_code=503, detail="Service not initialized")
            return await func(*args, **kwargs)
        return wrapper
    return decorator


def timed(label: str = None):
    """Log request duration for the wrapped endpoint."""
    def decorator(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            name = label or func.__name__
            start = time.perf_counter()
            try:
                return await func(*args, **kwargs)
            finally:
                logger.info("%s took %.3fs", name, time.perf_counter() - start)
        return wrapper
    return decorator


def handle_errors(func):
    """
    Catch unexpected exceptions, log them, and return a generic 500 so
    internal details are never leaked to clients.
    """
    @functools.wraps(func)
    async def wrapper(*args, **kwargs):
        try:
            return await func(*args, **kwargs)
        except HTTPException:
            raise
        except Exception:
            logger.exception("Unhandled error in %s", func.__name__)
            raise HTTPException(status_code=500, detail="Internal server error")
    return wrapper
