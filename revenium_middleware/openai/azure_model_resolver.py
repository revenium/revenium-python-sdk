"""
Azure OpenAI model name resolution.

This module maps Azure deployment names to LiteLLM-compatible model names
for accurate pricing. Uses heuristic pattern matching.

Failures cannot break primary AI calls.
"""

import logging
import threading
import time
from collections import OrderedDict
from typing import Optional, Dict, Any
import re

from .exceptions import ModelResolutionError, handle_exception_safely

logger = logging.getLogger("revenium_middleware.extension")

# Global model name cache - deployment_name -> litellm_model_name
_azure_model_cache: Dict[str, str] = {}
_cache_lock = threading.Lock()

_MAX_WARNED_DEPLOYMENT_NAMES = 1024
_warned_deployment_names: "OrderedDict[str, None]" = OrderedDict()

# Real OpenAI model ids only: a custom deployment name must reach the family
# heuristics so it is recorded under a priced id.
_OPENAI_MODEL_IDS = frozenset({
    'gpt-3.5-turbo', 'gpt-3.5-turbo-16k', 'gpt-3.5-turbo-instruct',
    'gpt-4', 'gpt-4-32k', 'gpt-4-turbo', 'gpt-4-turbo-preview', 'gpt-4-vision-preview',
    'gpt-4-1106-preview', 'gpt-4-1106-vision-preview', 'gpt-4-0125-preview',
    'gpt-4o', 'gpt-4o-mini', 'gpt-4o-audio-preview', 'gpt-4o-mini-audio-preview',
    'gpt-4o-realtime-preview', 'gpt-4o-mini-realtime-preview',
    'gpt-4o-search-preview', 'gpt-4o-mini-search-preview',
    'gpt-4o-transcribe', 'gpt-4o-mini-transcribe', 'gpt-4o-mini-tts', 'chatgpt-4o-latest',
    'gpt-4.1', 'gpt-4.1-mini', 'gpt-4.1-nano', 'gpt-4.5-preview',
    'o1', 'o1-mini', 'o1-preview', 'o1-pro',
    'o3', 'o3-mini', 'o3-pro', 'o3-deep-research',
    'o4-mini', 'o4-mini-deep-research',
})
_SNAPSHOT_DATE = re.compile(r'-\d{4}(?:-\d{2}-\d{2})?$')


def _is_openai_model_id(name: str) -> bool:
    return name in _OPENAI_MODEL_IDS or _SNAPSHOT_DATE.sub('', name) in _OPENAI_MODEL_IDS


def resolve_azure_model_name(deployment_name: str) -> str:
    """
    Resolve Azure deployment name to LiteLLM-compatible model name.
    
    Never raises; on any failure it returns deployment_name.
    
    Args:
        deployment_name: Azure deployment name from API response
        
    Returns:
        LiteLLM model name or original deployment_name if no match found
    """
    logger.debug(f"Resolving Azure model name for deployment: {deployment_name}")
    
    try:
        # 1. Check in-memory cache first
        with _cache_lock:
            if deployment_name in _azure_model_cache:
                cached_name = _azure_model_cache[deployment_name]
                logger.debug(f"Found cached mapping: {deployment_name} -> {cached_name}")
                return cached_name
        
        # 2. Try heuristic matching first (fast, reliable for common cases)
        heuristic_name = _heuristic_model_mapping(deployment_name)
        if heuristic_name:
            logger.debug(f"Heuristic mapping successful: {deployment_name} -> {heuristic_name}")
            with _cache_lock:
                _azure_model_cache[deployment_name] = heuristic_name
            return heuristic_name
        
        _log_unmatched_deployment(deployment_name)
        return deployment_name
        
    except Exception as e:
        # CRITICAL: Never let this break the main AI call
        logger.warning(f"Azure model resolution failed for '{deployment_name}': {str(e)}. "
                      f"Using deployment name as fallback.")
        return deployment_name


def _first_unmatched_sighting(deployment_name: str) -> bool:
    with _cache_lock:
        if deployment_name in _warned_deployment_names:
            return False
        if len(_warned_deployment_names) >= _MAX_WARNED_DEPLOYMENT_NAMES:
            _warned_deployment_names.popitem(last=False)
        _warned_deployment_names[deployment_name] = None
        return True


def _log_unmatched_deployment(deployment_name: str) -> None:
    if _first_unmatched_sighting(deployment_name):
        logger.warning(f"Azure deployment '{deployment_name}' names no model Revenium recognises, so calls on it "
                       f"are recorded under that name and may show $0 until it is mapped to its model in "
                       f"Revenium. Logged once per deployment name.")
    else:
        logger.debug(f"Azure deployment '{deployment_name}' recorded under its own name")


def recognised_azure_model_name(deployment_name: str) -> Optional[str]:
    """The model name ``resolve_azure_model_name`` maps ``deployment_name`` to,
    from its cache or its heuristics, or None when neither recognises it.
    Logs nothing."""
    try:
        with _cache_lock:
            cached_name = _azure_model_cache.get(deployment_name)
        if cached_name:
            return cached_name
        heuristic_name = _heuristic_model_mapping(deployment_name)
        if heuristic_name:
            with _cache_lock:
                _azure_model_cache[deployment_name] = heuristic_name
        return heuristic_name
    except Exception as error:
        logger.debug(f"Azure model recognition failed for '{deployment_name}': {error}")
        return None


def _gpt4o_audio_model(name_lower: str) -> Optional[str]:
    if not re.search(r'gpt-?4o', name_lower):
        return None
    if 'transcribe' in name_lower:
        if 'diarize' in name_lower:
            return 'gpt-4o-transcribe-diarize'
        return 'gpt-4o-mini-transcribe' if 'mini' in name_lower else 'gpt-4o-transcribe'
    if 'tts' in name_lower:
        return 'gpt-4o-mini-tts'
    return None


def _dashed_model_spelling(name_lower: str) -> str:
    dashed = re.sub(r'gpt4o', 'gpt-4o', name_lower)
    return re.sub(r'(?<![a-z0-9])(o[1-9])(mini|pro)(?![a-z0-9])', r'\1-\2', dashed)


def _longest_listed_id_in(name_lower: str, prefix: str) -> Optional[str]:
    dashed = _dashed_model_spelling(name_lower)
    named = [
        model_id for model_id in _OPENAI_MODEL_IDS
        if model_id.startswith(prefix) and re.search(rf'(?:^|-){re.escape(model_id)}(?:-|$)', dashed)
    ]
    return max(named, key=len, default=None)


def _heuristic_model_mapping(deployment_name: str) -> Optional[str]:
    """
    Fast pattern matching for common Azure deployment naming patterns.
    
    Based on LiteLLM model names: azure_ai/gpt-4, azure_ai/gpt-35-turbo, etc.
    
    Args:
        deployment_name: Azure deployment name
        
    Returns:
        LiteLLM model name if pattern matched, None otherwise
    """
    name = deployment_name.lower()
    if _is_openai_model_id(name):
        return name

    # Normalize deployment name for pattern matching
    name_lower = name.replace('_', '-').replace('.', '-')
    
    audio_model = _gpt4o_audio_model(name_lower)
    if audio_model:
        return audio_model

    # GPT-4o family patterns (highest priority - newest models)
    if re.search(r'gpt-?4o', name_lower):
        named_model = _longest_listed_id_in(name_lower, 'gpt-4o')
        if named_model is not None and named_model != 'gpt-4o':
            return named_model
        if 'mini' in name_lower:
            return 'gpt-4o-mini'
        return 'gpt-4o'

    o_series = re.search(r'(?<![a-z0-9])o([1-9])-?(mini|pro)?(?![a-z0-9])', name_lower)
    if o_series:
        o_model = f'o{o_series[1]}-{o_series[2]}' if o_series[2] else f'o{o_series[1]}'
        if o_model not in _OPENAI_MODEL_IDS:
            return None
        return _longest_listed_id_in(name_lower, o_model) or o_model

    if re.search(r'gpt-?4-?1(?!\d)', name_lower):
        for size in ('mini', 'nano'):
            if size in name_lower:
                return f'gpt-4.1-{size}'
        return 'gpt-4.1'

    if re.search(r'gpt-?4-?5(?!\d)', name_lower):
        return 'gpt-4.5-preview'

    # GPT-4 family patterns
    if re.search(r'gpt-?4', name_lower):
        # Check for specific variants first
        if any(variant in name_lower for variant in ['turbo', '1106', '0125']):
            return 'gpt-4-turbo'
        if any(variant in name_lower for variant in ['vision', 'preview']):
            return 'gpt-4-vision-preview'
        if '32k' in name_lower:
            return 'gpt-4-32k'
        # Default GPT-4
        return 'gpt-4'
    
    # GPT-3.5 family patterns  
    if any(pattern in name_lower for pattern in ['gpt-35', 'gpt-3-5', 'gpt3-5', 'gpt35']):
        if '16k' in name_lower:
            return 'gpt-3.5-turbo-16k'
        if 'instruct' in name_lower:
            return 'gpt-3.5-turbo-instruct'
        return 'gpt-3.5-turbo'
    
    # Embedding model patterns
    if 'embedding' in name_lower or 'embed' in name_lower:
        if 'ada-002' in name_lower or 'ada002' in name_lower:
            return 'text-embedding-ada-002'
        if '3-large' in name_lower or 'large' in name_lower:
            return 'text-embedding-3-large'
        if '3-small' in name_lower or 'small' in name_lower:
            return 'text-embedding-3-small'
    
    # DALL-E patterns
    if 'dall' in name_lower or 'dalle' in name_lower:
        if '3' in name_lower:
            return 'dall-e-3'
        if '2' in name_lower:
            return 'dall-e-2'
    
    # Whisper patterns
    if 'whisper' in name_lower:
        return 'whisper-1'
    
    # TTS patterns
    if 'tts' in name_lower:
        if 'hd' in name_lower:
            return 'tts-1-hd'
        return 'tts-1'
    
    # No pattern matched
    logger.debug(f"No heuristic pattern matched for deployment: {deployment_name}")
    return None


def get_model_cache_stats() -> Dict[str, Any]:
    """
    Get statistics about the model name cache.
    
    Returns:
        Dictionary with cache statistics
    """
    with _cache_lock:
        return {
            'cache_size': len(_azure_model_cache),
            'cached_models': dict(_azure_model_cache),
            'cache_hit_rate': 'N/A'  # Could be implemented with counters
        }


def clear_model_cache():
    """Clear the model name cache. Useful for testing."""
    with _cache_lock:
        _azure_model_cache.clear()
        _warned_deployment_names.clear()
    logger.debug("Azure model cache cleared")
