"""The Gemini images a LangChain ``ChatVertexAI`` answer generated, read from its generations.

``ChatVertexAI`` copies Gemini's raw usage, split by modality, into each
generation's ``generation_info["usage_metadata"]``; ``message.usage_metadata``
holds only the totals. A streamed chunk carries that usage empty, so a
streamed answer reads as having no image output and stays a chat record.
"""

import logging
from collections.abc import Mapping
from typing import Any, Dict, Iterator, Optional

from revenium_middleware._core.image_split import ImageOutput

from ._model_call import _provider_key

logger = logging.getLogger("revenium_middleware.langchain")

_VERTEX_PROVIDER = "google_vertexai"
_IMAGE_MODALITY = "IMAGE"
_IMAGE_DATA_URL = "data:image/"


def _generations(response: Any) -> Iterator[Any]:
    for group in getattr(response, "generations", None) or ():
        yield from (group if isinstance(group, (list, tuple)) else (group,))


def _response_usage(generations) -> Optional[Mapping]:
    """The response's raw usage; every candidate's generation holds the same one, so the first is read."""
    for generation in generations:
        usage = (getattr(generation, "generation_info", None) or {}).get("usage_metadata")
        if isinstance(usage, Mapping) and usage:
            return usage
    return None


def _is_image_share(detail: Any) -> bool:
    # ChatVertexAI converts the usage with use_integers_for_enums=False, so the modality is its name.
    return isinstance(detail, Mapping) and str(detail.get("modality")).upper().endswith(_IMAGE_MODALITY)


def _image_tokens(usage: Optional[Mapping]) -> int:
    details = (usage or {}).get("candidates_tokens_details") or ()
    counts = (detail.get("token_count") for detail in details if _is_image_share(detail))
    return sum(count for count in counts if isinstance(count, int) and count > 0)


def _content_blocks(generation: Any) -> list:
    content = getattr(getattr(generation, "message", None), "content", None)
    return content if isinstance(content, list) else []


def _is_generated_image(block: Any) -> bool:
    if not isinstance(block, Mapping) or block.get("type") != "image_url":
        return False
    image_url = block.get("image_url")
    url = image_url.get("url") if isinstance(image_url, Mapping) else None
    return isinstance(url, str) and url.startswith(_IMAGE_DATA_URL)


def _is_thinking(block: Any) -> bool:
    return isinstance(block, Mapping) and block.get("type") == "thinking"


def _counted_images(generation: Any, thoughts_requested: bool) -> int:
    """The generation's images; at most one when it may hold thought images.

    LangChain does not mark Gemini's interim thought images, which come back
    only when thoughts were requested or beside a thinking block.
    """
    blocks = _content_blocks(generation)
    images = sum(1 for block in blocks if _is_generated_image(block))
    if thoughts_requested or any(_is_thinking(block) for block in blocks):
        return min(images, 1)
    return images


def vertex_image_output(response: Any, serialized: Dict[str, Any], invocation_params: Dict[str, Any],
                        run_metadata: Optional[Dict[str, Any]]) -> Optional[ImageOutput]:
    """The Gemini images a ``ChatVertexAI`` answer generated, or None when its record stays chat only."""
    try:
        invocation_params = invocation_params or {}
        if _provider_key(serialized or {}, invocation_params, run_metadata or {}) != _VERTEX_PROVIDER:
            return None
        generations = list(_generations(response))
        image_tokens = _image_tokens(_response_usage(generations))
        thoughts_requested = invocation_params.get("include_thoughts") is True
        image_count = sum(_counted_images(generation, thoughts_requested) for generation in generations)
        if not image_count or not image_tokens:
            if image_count or image_tokens:
                logger.debug("ChatVertexAI answer has %d image(s) and %d image token(s); recording it as chat only",
                             image_count, image_tokens)
            return None
        return ImageOutput(image_count, image_tokens)
    except Exception as e:
        logger.warning("Could not read the images of a ChatVertexAI answer; recording it as chat only: %s", e)
        return None
