""" 
RETRY UTILITY
=============

Calls a function and, if it raises, retries a few times with exponential backoff.
Used for Groq and Tavily API calls to temporary rate limits or networks blips
don't immediately fail the request.

Example:
    response = with_retry(lambda: groq_client.chat(...), max_retries=3, initial_deley=1.0)
"""

import logging
import time
from typing import TypeVar,Callable


logger = logging.getLogger("D.E.X")

# Type variable: with_retry returns whatever the callable returns.
T = TypeVar("T")


def with_retry(
    fn: Callable[[], T],
    max_retries: int = 2,
    initial_delay: float = 0.5,
) -> T:
    """ 
    Execite fn(). IF it raises, wait initial_delay seconds and try again; delay doubles each retry.
    After  max_retries attempts (including the first), reraise the last exception.
    """
    last_exc: Exception = RuntimeError("with_retry called with max_retries < 1")
    
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:
            last_exc = e
            if attempt < max_retries - 1:
                logger.debug("[RETRY] Attempt %d/%d failed: %s - retrying in %.1fs",
                attempt + 1, max_retries, e, initial_delay)
                time.sleep(initial_delay)

            else:
                logger.debug("[RETRY] Attempt %d/%d failed: %s - giving up",
                attempt + 1, max_retries, e)
            
    raise last_exc