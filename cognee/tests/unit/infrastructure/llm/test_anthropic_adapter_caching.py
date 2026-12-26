"""Unit tests for AnthropicAdapter prompt caching and system block handling."""

import importlib
import importlib.machinery
import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import instructor
import pytest
from pydantic import BaseModel

ADAPTER_PACKAGE = (
    "cognee.infrastructure.llm.structured_output_framework.litellm_instructor.llm.anthropic"
)
ADAPTER_MODULE = f"{ADAPTER_PACKAGE}.adapter"


class _ExtractedEntity(BaseModel):
    """Minimal structured output schema for AnthropicAdapter tests."""

    name: str


class _StubUsage(BaseModel):
    """Stub for anthropic.types.Usage supporting prompt-cache token counters."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


class _StubMessage:
    """Stub for anthropic.types.Message so instructor recognizes fake SDK responses."""

    def __init__(
        self,
        content: list[Any],
        stop_reason: str = "tool_use",
        usage: _StubUsage | None = None,
    ) -> None:
        self.content = content
        self.stop_reason = stop_reason
        self.usage = usage or _StubUsage(input_tokens=10, output_tokens=5)


def _make_stub_module(name: str, *, is_package: bool = False) -> Any:
    """Create a ModuleType with a valid ModuleSpec so importlib.util.find_spec succeeds."""
    module = ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=is_package)
    if is_package:
        module.__path__ = []
    return module


@pytest.fixture
def anthropic_env(monkeypatch: pytest.MonkeyPatch):
    """Import AnthropicAdapter with a mocked AsyncAnthropic SDK client (works with or without anthropic installed)."""
    had_adapter = ADAPTER_MODULE in sys.modules
    try:
        anthropic_mod = importlib.import_module("anthropic")
        types_mod = importlib.import_module("anthropic.types")
        message_cls: type[Any] = getattr(types_mod, "Message", _StubMessage)
    except ImportError:
        anthropic_mod = _make_stub_module("anthropic", is_package=True)
        types_mod = _make_stub_module("anthropic.types", is_package=True)
        beta_mod = _make_stub_module("anthropic.types.beta")
        types_mod.Message = _StubMessage
        types_mod.Usage = _StubUsage
        beta_mod.BetaMessage = _StubMessage
        types_mod.beta = beta_mod
        anthropic_mod.types = types_mod
        monkeypatch.setitem(sys.modules, "anthropic", anthropic_mod)
        monkeypatch.setitem(sys.modules, "anthropic.types", types_mod)
        monkeypatch.setitem(sys.modules, "anthropic.types.beta", beta_mod)
        sys.modules.pop(ADAPTER_MODULE, None)
        message_cls = _StubMessage

    mock_async_anthropic = MagicMock()
    mock_messages_create = AsyncMock()
    mock_async_anthropic.return_value.messages.create = mock_messages_create
    monkeypatch.setattr(anthropic_mod, "AsyncAnthropic", mock_async_anthropic, raising=False)
    monkeypatch.setattr(anthropic_mod, "DefaultAsyncHttpxClient", MagicMock(), raising=False)

    adapter_mod = importlib.import_module(ADAPTER_MODULE)
    try:
        yield adapter_mod.AnthropicAdapter, mock_messages_create, message_cls
    finally:
        if not had_adapter:
            sys.modules.pop(ADAPTER_MODULE, None)
            parent_pkg = sys.modules.get(ADAPTER_PACKAGE)
            if parent_pkg is not None and hasattr(parent_pkg, "adapter"):
                delattr(parent_pkg, "adapter")


@pytest.mark.asyncio
async def test_structured_output_places_system_prompt_in_cached_system_block(anthropic_env):
    """Non-empty system_prompt is sent in system with ephemeral cache_control and excluded from user content."""
    adapter_cls, _, _ = anthropic_env
    adapter = adapter_cls(
        api_key="test-key",
        model="anthropic/claude-sonnet-4-5",
        max_completion_tokens=1024,
    )
    adapter.aclient = AsyncMock(return_value=_ExtractedEntity(name="Cognee"))

    system_prompt = "Extract all named entities and relationships from the chunk."
    text_input = "Cognee builds knowledge graphs for AI memory."

    result = await adapter.acreate_structured_output(
        text_input=text_input,
        system_prompt=system_prompt,
        response_model=_ExtractedEntity,
    )

    assert result == _ExtractedEntity(name="Cognee")
    adapter.aclient.assert_awaited_once()
    call_kwargs = adapter.aclient.await_args.kwargs

    assert call_kwargs["model"] == "claude-sonnet-4-5"
    assert call_kwargs["max_tokens"] == 1024
    assert call_kwargs["max_retries"] == 2
    assert call_kwargs["response_model"] is _ExtractedEntity
    assert call_kwargs["system"] == [
        {
            "type": "text",
            "text": system_prompt,
            "cache_control": {"type": "ephemeral"},
        }
    ]
    assert call_kwargs["messages"] == [
        {
            "role": "user",
            "content": f"Use the given format to extract information from the following input: {text_input}",
        }
    ]
    assert system_prompt not in call_kwargs["messages"][0]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_prompt", ["", "   ", "\n\t  "])
async def test_structured_output_omits_system_block_when_system_prompt_is_empty_or_whitespace(
    anthropic_env,
    empty_prompt: str,
):
    """Empty or whitespace-only system_prompt omits system so Anthropic never receives an empty text block."""
    adapter_cls, _, _ = anthropic_env
    adapter = adapter_cls(
        api_key="test-key",
        model="claude-sonnet-4-5",
        max_completion_tokens=1024,
    )
    adapter.aclient = AsyncMock(return_value=_ExtractedEntity(name="Cognee"))

    await adapter.acreate_structured_output(
        text_input="Sample chunk",
        system_prompt=empty_prompt,
        response_model=_ExtractedEntity,
    )

    call_kwargs = adapter.aclient.await_args.kwargs
    assert "system" not in call_kwargs
    assert call_kwargs["messages"] == [
        {
            "role": "user",
            "content": "Use the given format to extract information from the following input: Sample chunk",
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "custom_system",
    [
        "Explicit string system override",
        [{"type": "text", "text": "Explicit block override"}],
    ],
)
async def test_structured_output_respects_caller_supplied_system_kwarg(
    anthropic_env,
    custom_system: Any,
):
    """Explicit system in kwargs overrides system_prompt without raising duplicate-keyword TypeError."""
    adapter_cls, _, _ = anthropic_env
    adapter = adapter_cls(
        api_key="test-key",
        model="claude-sonnet-4-5",
        max_completion_tokens=1024,
    )
    adapter.aclient = AsyncMock(return_value=_ExtractedEntity(name="Cognee"))

    await adapter.acreate_structured_output(
        text_input="Sample chunk",
        system_prompt="Default extraction instructions",
        response_model=_ExtractedEntity,
        system=custom_system,
    )

    call_kwargs = adapter.aclient.await_args.kwargs
    assert call_kwargs["system"] == custom_system
    assert "Default extraction instructions" not in call_kwargs["messages"][0]["content"]


@pytest.mark.asyncio
async def test_structured_output_respects_system_in_llm_args(anthropic_env):
    """Explicit system in adapter llm_args is preserved without duplicate-keyword TypeError."""
    adapter_cls, _, _ = anthropic_env
    configured_system = [{"type": "text", "text": "Configured via llm_args"}]
    adapter = adapter_cls(
        api_key="test-key",
        model="claude-sonnet-4-5",
        max_completion_tokens=1024,
        llm_args={"system": configured_system, "temperature": 0.0},
    )
    adapter.aclient = AsyncMock(return_value=_ExtractedEntity(name="Cognee"))

    await adapter.acreate_structured_output(
        text_input="Sample chunk",
        system_prompt="Default extraction instructions",
        response_model=_ExtractedEntity,
    )

    call_kwargs = adapter.aclient.await_args.kwargs
    assert call_kwargs["system"] == configured_system
    assert call_kwargs["temperature"] == 0.0


@pytest.mark.asyncio
async def test_cached_adapter_instance_does_not_leak_system_across_calls(anthropic_env):
    """Per-call system blocks do not mutate self.llm_args across consecutive calls on the same adapter."""
    adapter_cls, _, _ = anthropic_env
    adapter = adapter_cls(
        api_key="test-key",
        model="claude-sonnet-4-5",
        max_completion_tokens=1024,
    )
    adapter.aclient = AsyncMock(return_value=_ExtractedEntity(name="Cognee"))

    await adapter.acreate_structured_output("chunk 1", "Prompt A", _ExtractedEntity)
    first_kwargs = adapter.aclient.await_args.kwargs
    assert first_kwargs["system"][0]["text"] == "Prompt A"

    await adapter.acreate_structured_output("chunk 2", "Prompt B", _ExtractedEntity)
    second_kwargs = adapter.aclient.await_args.kwargs
    assert second_kwargs["system"][0]["text"] == "Prompt B"

    await adapter.acreate_structured_output("chunk 3", "", _ExtractedEntity)
    third_kwargs = adapter.aclient.await_args.kwargs
    assert "system" not in third_kwargs
    assert "system" not in adapter.llm_args


@pytest.mark.asyncio
async def test_instructor_patched_client_forwards_cached_system_and_tools_to_sdk(anthropic_env):
    """End-to-end check through instructor.patch that messages.create receives tools + cached system prefix."""
    adapter_cls, mock_messages_create, message_cls = anthropic_env
    tool_block = SimpleNamespace(type="tool_use", id="toolu_01", input={"name": "Cognee"})
    if message_cls is _StubMessage:
        fake_response = _StubMessage(content=[tool_block], stop_reason="tool_use")
    else:
        fake_response = MagicMock(spec=message_cls)
        fake_response.content = [tool_block]
        fake_response.stop_reason = "tool_use"
        fake_response.usage = None
    mock_messages_create.return_value = fake_response

    adapter = adapter_cls(
        api_key="test-key",
        model="claude-sonnet-4-5",
        max_completion_tokens=1024,
    )

    system_prompt = "Extract entities using the schema."
    text_input = "Cognee indexes documents into a graph."
    result = await adapter.acreate_structured_output(
        text_input=text_input,
        system_prompt=system_prompt,
        response_model=_ExtractedEntity,
    )

    assert adapter.instructor_mode == instructor.Mode.TOOLS.value
    assert isinstance(result, _ExtractedEntity)
    assert result.name == "Cognee"
    mock_messages_create.assert_awaited_once()
    sdk_kwargs = mock_messages_create.await_args.kwargs
    assert sdk_kwargs["system"] == [
        {
            "type": "text",
            "text": system_prompt,
            "cache_control": {"type": "ephemeral"},
        }
    ]
    assert sdk_kwargs["tools"]
    assert sdk_kwargs["tools"][0]["name"] == "_ExtractedEntity"
    user_content = sdk_kwargs["messages"][0]["content"]
    rendered_user = (
        " ".join(block["text"] for block in user_content if isinstance(block, dict))
        if isinstance(user_content, list)
        else user_content
    )
    assert text_input in rendered_user
    assert system_prompt not in rendered_user
