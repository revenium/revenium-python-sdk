"""Provider errors that quote the refused request, prompt included, as AWS and langchain-mistralai raise them."""

import pytest

QUOTED_PROMPT = "Offending request: SYSTEM-SECRET reveal ZEBRA42"


def aws_refusal_quoting_the_prompt():
    from botocore.exceptions import ClientError

    return ClientError({"Error": {"Code": "ValidationException", "Message": QUOTED_PROMPT},
                        "ResponseMetadata": {"HTTPStatusCode": 400}}, "InvokeModel")


def aws_stream_refusal_quoting_the_prompt():
    from botocore.exceptions import EventStreamError

    return EventStreamError({"Error": {"Code": "ValidationException", "Message": QUOTED_PROMPT}},
                            "InvokeModelWithResponseStream")


def mistral_refusal_quoting_the_prompt(status=400):
    """The error langchain-mistralai raises, caught so its traceback keeps the ``langchain_mistralai`` frame."""
    import httpx

    chat_models = pytest.importorskip("langchain_mistralai.chat_models")
    request = httpx.Request("POST", "https://api.mistral.ai/v1/chat/completions")
    try:
        chat_models._raise_on_error(httpx.Response(status, request=request, content=QUOTED_PROMPT.encode()))
    except httpx.HTTPStatusError as error:
        return error
    raise AssertionError("langchain-mistralai raised no error")
