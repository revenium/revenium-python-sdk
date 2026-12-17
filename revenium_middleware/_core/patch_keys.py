"""Patch-registry keys that one integration registers and another reads with ``is_patched``.

A key is the import path of the method a wrap replaces. The Perplexity integration wraps the same OpenAI SDK
methods as the OpenAI integration, under the same paths behind ``PERPLEXITY_WRAP_PREFIX``.
"""

OPENAI_CHAT_COMPLETIONS_MODULE = "openai.resources.chat.completions"
OPENAI_RESPONSES_MODULE = "openai.resources.responses"
OPENAI_EMBEDDINGS_MODULE = "openai.resources.embeddings"

OPENAI_CHAT_CREATE_PATCH = f"{OPENAI_CHAT_COMPLETIONS_MODULE}.Completions.create"
OPENAI_ASYNC_CHAT_CREATE_PATCH = f"{OPENAI_CHAT_COMPLETIONS_MODULE}.AsyncCompletions.create"
OPENAI_CHAT_PARSE_PATCH = f"{OPENAI_CHAT_COMPLETIONS_MODULE}.Completions.parse"
OPENAI_ASYNC_CHAT_PARSE_PATCH = f"{OPENAI_CHAT_COMPLETIONS_MODULE}.AsyncCompletions.parse"
OPENAI_RESPONSES_CREATE_PATCH = f"{OPENAI_RESPONSES_MODULE}.Responses.create"
OPENAI_ASYNC_RESPONSES_CREATE_PATCH = f"{OPENAI_RESPONSES_MODULE}.AsyncResponses.create"
OPENAI_RESPONSES_PARSE_PATCH = f"{OPENAI_RESPONSES_MODULE}.Responses.parse"
OPENAI_ASYNC_RESPONSES_PARSE_PATCH = f"{OPENAI_RESPONSES_MODULE}.AsyncResponses.parse"
OPENAI_EMBEDDINGS_CREATE_PATCH = f"{OPENAI_EMBEDDINGS_MODULE}.Embeddings.create"
OPENAI_ASYNC_EMBEDDINGS_CREATE_PATCH = f"{OPENAI_EMBEDDINGS_MODULE}.AsyncEmbeddings.create"

PERPLEXITY_WRAP_PREFIX = "perplexity:"


def perplexity_wrap_of(openai_patch: str) -> str:
    """The key of the Perplexity integration's wrap of the OpenAI SDK method ``openai_patch`` names."""
    return f"{PERPLEXITY_WRAP_PREFIX}{openai_patch}"


PERPLEXITY_CHAT_CREATE_PATCH = perplexity_wrap_of(OPENAI_CHAT_CREATE_PATCH)
PERPLEXITY_ASYNC_CHAT_CREATE_PATCH = perplexity_wrap_of(OPENAI_ASYNC_CHAT_CREATE_PATCH)
PERPLEXITY_CHAT_PARSE_PATCH = perplexity_wrap_of(OPENAI_CHAT_PARSE_PATCH)
PERPLEXITY_ASYNC_CHAT_PARSE_PATCH = perplexity_wrap_of(OPENAI_ASYNC_CHAT_PARSE_PATCH)


def attribute_in(module: str, patch_key: str) -> str:
    """The attribute path, inside ``module``, of the method ``patch_key`` names, for either integration's key."""
    wrapped = patch_key[len(PERPLEXITY_WRAP_PREFIX):] if patch_key.startswith(PERPLEXITY_WRAP_PREFIX) else patch_key
    return wrapped[len(module) + 1:]
