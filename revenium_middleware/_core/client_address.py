"""Reading an OpenAI-compatible client's base URL without letting a failure reach the caller's call."""
import logging
from typing import Any, Optional

logger = logging.getLogger("revenium_middleware")


def client_base_url(client: Any) -> Optional[Any]:
    """The client's base URL, or None when it has none or reading it raises."""
    try:
        return getattr(client, "base_url", None)
    except Exception as e:
        logger.debug("Could not read a client's base URL, so its calls are handled as not going to Perplexity "
                     "and as naming no provider from the address: %s", e)
        return None
