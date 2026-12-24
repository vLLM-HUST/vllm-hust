# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
from pydantic import TypeAdapter, ValidationError

from vllm.entrypoints.pooling.embed.protocol import EmbeddingRequest


@pytest.mark.parametrize("value", [None, "float", {"type": "base64"}])
@pytest.mark.parametrize("options", [{}, {"encoding_format": "base64"}])
def test_reject_output_format(value, options):
    with pytest.raises(ValidationError, match="output_format"):
        TypeAdapter(EmbeddingRequest).validate_python(
            {"input": ["hello"], "output_format": value, **options}
        )


@pytest.mark.parametrize("encoding", [None, "float", "base64"])
def test_embedding_encoding_format(encoding):
    options = {} if encoding is None else {"encoding_format": encoding}
    request: EmbeddingRequest = TypeAdapter(EmbeddingRequest).validate_python(
        {"input": ["hello"], **options}
    )
    assert request.encoding_format == (encoding or "float")
