from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, TypeVar

from src.util.logging_utils import bind_current_context

_T = TypeVar("_T")


def call_with_timeout(fn: Callable[..., _T], *args: Any, timeout: float) -> _T:
    """fn(*args) in a worker thread, raising concurrent.futures.TimeoutError at the
    deadline. Leaving a `with ThreadPoolExecutor` block would wait for the call."""
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        return executor.submit(bind_current_context(fn), *args).result(timeout=timeout)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
