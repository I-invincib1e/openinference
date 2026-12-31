from typing import Any

import pytest

from openinference.instrumentation.langchain._tracer import (
    _is_lc_usage_metadata,
    _is_raw_anthropic_usage,
    _token_counts_from_lc_usage_metadata,
    _token_counts_from_raw_anthropic_usage,
)
from openinference.semconv.trace import SpanAttributes


@pytest.mark.parametrize(
    "usage_metadata,expected,is_valid",
    [
        pytest.param(
            {
                "input_tokens": 10,
                "output_tokens": 20,
                "total_tokens": 30,
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 10,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 20,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 30,
            },
            True,
            id="basic",
        ),
        pytest.param(
            {
                "input_tokens": 10,
                "output_tokens": 20,
                "total_tokens": 35,
                "input_token_details": {"cache_creation": 3, "cache_read": 2},
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 15,  # 10 + 3 + 2
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 20,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 35,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE: 3,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: 2,
            },
            True,
            id="bedrock_converse",
        ),
        pytest.param(
            {
                "input_tokens": 5,
                "output_tokens": 10,
                "total_tokens": 15,
                "input_token_details": {"cache_creation": 20, "cache_read": 10},
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 35,  # 5 + 20 + 10
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 10,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 45,  # adjusted
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE: 20,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: 10,
            },
            True,
            id="bedrock_invokemodel",
        ),
        pytest.param(
            {
                "input_tokens": 10,
                "output_tokens": 20,
                "total_tokens": 30,
                "input_token_details": {"audio": 5},
                "output_token_details": {"reasoning": 3},
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 10,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 20,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 30,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_AUDIO: 5,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION_DETAILS_REASONING: 3,
            },
            True,
            id="non_cache_details",
        ),
        pytest.param(
            {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 0,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 0,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 0,
            },
            True,
            id="zeros",
        ),
        pytest.param(
            {
                "input_tokens": 10,
                "output_tokens": 20,
                "total_tokens": 30,
                "input_token_details": {"cache_creation": 0, "cache_read": 0},
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 10,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 20,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 30,
            },
            True,
            id="zero_cache_no_details",
        ),
        pytest.param(
            {
                "input_tokens": 10,
                "output_tokens": 20,
                "total_tokens": 30,
                "input_token_details": {},
                "output_token_details": {},
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 10,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 20,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 30,
            },
            True,
            id="empty_details",
        ),
        pytest.param(
            {"input_tokens": 10, "output_tokens": 20},
            {},
            False,
            id="missing_total",
        ),
        pytest.param(
            {"input_tokens": "10", "output_tokens": 20, "total_tokens": 30},
            {},
            False,
            id="wrong_type",
        ),
        pytest.param(
            {"output_tokens": 20, "total_tokens": 30},
            {},
            False,
            id="missing_field",
        ),
    ],
)
def test_token_counts_from_lc_usage_metadata(
    usage_metadata: dict[str, Any], expected: dict[str, int], is_valid: bool
) -> None:
    """Test _token_counts_from_lc_usage_metadata with various inputs."""
    assert _is_lc_usage_metadata(usage_metadata) == is_valid
    if _is_lc_usage_metadata(usage_metadata):
        result = dict(_token_counts_from_lc_usage_metadata(usage_metadata))
        assert result == expected


@pytest.mark.parametrize(
    "usage,expected,is_valid",
    [
        pytest.param(
            {
                "input_tokens": 10,
                "output_tokens": 20,
                "cache_creation_input_tokens": 5,
                "cache_read_input_tokens": 3,
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 18,  # 10 + 5 + 3
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 20,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 38,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE: 5,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: 3,
            },
            True,
            id="both",
        ),
        pytest.param(
            {"input_tokens": 15, "output_tokens": 25, "cache_creation_input_tokens": 8},
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 23,  # 15 + 8
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 25,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 48,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE: 8,
            },
            True,
            id="write",
        ),
        pytest.param(
            {"input_tokens": 12, "output_tokens": 18, "cache_read_input_tokens": 6},
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 18,  # 12 + 6
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 18,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 36,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: 6,
            },
            True,
            id="read",
        ),
        pytest.param(
            {"input_tokens": 10, "output_tokens": 20, "cache_creation_input_tokens": 0},
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 10,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 20,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 30,
            },
            True,
            id="zero_cache_write",
        ),
        pytest.param(
            {
                "input_tokens": 10,
                "output_tokens": 20,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 10,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 20,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 30,
            },
            True,
            id="zero_both_cache",
        ),
        pytest.param(
            {
                "input_tokens": 10,
                "output_tokens": 5,
                "cache_creation_input_tokens": 20,
                "cache_read_input_tokens": 30,
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 60,  # 10 + 20 + 30
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 5,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 65,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE: 20,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: 30,
            },
            True,
            id="cache_split_10_20_30",
        ),
        pytest.param(
            {
                "input_tokens": 40,
                "output_tokens": 5,
                "cache_creation_input_tokens": 10,
                "cache_read_input_tokens": 10,
            },
            {
                # Same inclusive prompt count (60) with a different
                # ordinary/cached split, so the total must stay 65.
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 60,  # 40 + 10 + 10
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 5,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 65,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_WRITE: 10,
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT_DETAILS_CACHE_READ: 10,
            },
            True,
            id="cache_split_40_10_10",
        ),
        pytest.param(
            {"input_tokens": 10, "output_tokens": 20},
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 10,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 20,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 30,
            },
            True,
            id="no_cache_fields",
        ),
        pytest.param(
            {
                "input_tokens": 10,
                "output_tokens": 20,
                "cache_creation_input_tokens": None,
                "cache_read_input_tokens": None,
            },
            {
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 10,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 20,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 30,
            },
            True,
            id="null_cache_fields",
        ),
        pytest.param(
            # LangChain usage_metadata carries a total and is handled by
            # _token_counts_from_lc_usage_metadata, not as raw Anthropic usage.
            {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30},
            {},
            False,
            id="lc_usage_metadata",
        ),
        pytest.param(
            # Token details without a total are still LangChain-shaped usage,
            # not raw Anthropic usage; treating them as raw would undercount
            # cached prompt tokens and drop the cache detail.
            {
                "input_tokens": 10,
                "output_tokens": 20,
                "input_token_details": {"cache_read": 30, "cache_creation": 20},
            },
            {},
            False,
            id="input_token_details_without_total",
        ),
        pytest.param(
            {"input_tokens": 10, "output_tokens": 20, "cache_read_input_tokens": "5"},
            {},
            False,
            id="wrong_cache_type",
        ),
        pytest.param(
            {"input_tokens": "10", "output_tokens": 20, "cache_read_input_tokens": 5},
            {},
            False,
            id="wrong_type",
        ),
        pytest.param(
            {"output_tokens": 20, "cache_read_input_tokens": 5},
            {},
            False,
            id="missing_field",
        ),
    ],
)
def test_token_counts_from_raw_anthropic_usage(
    usage: dict[str, Any], expected: dict[str, int], is_valid: bool
) -> None:
    """Test raw Anthropic usage, with and without cache fields."""
    assert _is_raw_anthropic_usage(usage) == is_valid
    if _is_raw_anthropic_usage(usage):
        result = dict(_token_counts_from_raw_anthropic_usage(usage))
        assert result == expected
