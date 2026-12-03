"""Anthropic <-> OpenAI translating provider for fleet models.

Ported client logic from claude-code-proxy (streaming, cooperative
cancellation, error classification), with the addition of a per-provider CA
bundle via a dedicated ``httpx.AsyncClient``. The incoming Claude request is
parsed by a pydantic model and translated to one of two OpenAI endpoints
based on ``cfg.api_flavor``: ``chat`` -> /v1/chat/completions,
``responses`` -> /v1/responses.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import re
import time
import uuid
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Mapping,
)
from pathlib import Path
from typing import Any, TypeVar, cast

import httpx
from openai import (
    APIError,
    APIStatusError,
    AsyncOpenAI,
    AsyncStream,
    AuthenticationError,
    BadRequestError,
    RateLimitError,
)
from openai.types.chat import ChatCompletionChunk
from openai.types.responses import ResponseStreamEvent
from pydantic import BaseModel, SecretStr, ValidationError

from auth.chatgpt_oauth import (
    SUBSCRIPTION_ENDPOINT,
    ChatGPTAuthError,
    ChatGPTOAuthProvider,
    ChatGPTTokenStore,
)
from const import (
    CAPABILITY_REJECTED_HEADER,
    CLAUDE_BUILTIN_TOOL_NAMES,
    CONTEXT_WINDOW_RESERVE_TOKENS,
    DROPPED_TOOLS_LOG_SAMPLE,
    MIN_COMPLETION_TOKENS,
    MIN_USEFUL_COMPLETION_TOKENS,
    UPSTREAM_MAX_RETRIES,
    Constants,
)
from conversion.request_converter import convert_claude_to_openai, convert_claude_to_responses
from conversion.response_converter import (
    convert_openai_streaming_to_claude_with_cancellation,
    convert_openai_to_claude_response,
    convert_responses_streaming_to_claude_with_cancellation,
    convert_responses_to_claude_response,
)
from errors import ProviderError, anthropic_error_body
from log import get_logger
from models.claude import (
    ClaudeContentBlockToolAddition,
    ClaudeMessage,
    ClaudeMessagesRequest,
    ClaudeThread,
    ClaudeTokenCountRequest,
    ClaudeTool,
)
from providers.base import ClientChannel, ProviderResult
from routing.schema import ProviderCfg, ReasoningEffort, RouteLimits
from services.http_transport import build_upstream_transport, build_upstream_verify
from services.keepalive import with_keepalive
from services.reasoning_cache import ReasoningCache
from services.thread_store import ThreadMissError, ThreadStore
from services.token_estimator import estimate_openai_request_tokens
from services.tool_visibility import resolve_visible
from services.upstream_quota import QuotaGate, quota_retry_after, retry_after_header
from settings import UpstreamSettings

logger = get_logger(__name__)

_CallResult = TypeVar("_CallResult")

# Transient 401 from OpenAI on reasoning models gpt-5.6-*: the upstream
# fluctuates with "insufficient permissions" even with a valid key. Retried
# before the stream starts.
_TRANSIENT_401_MARKER = "insufficient permissions"
_MAX_STREAM_401_RETRIES = 2  # 2 extra attempts (3 total)
_STREAM_401_RETRY_DELAY_S = 0.3

# Upstream 400 texts that mean the prompt overflowed the model's context
# window (OpenAI, vLLM/SGLang-style gateways, DeepSeek, Anthropic-shaped
# wrappers). Matched case-insensitively on BadRequestError only, BEFORE
# ``classify_error``, so the client gets the Anthropic-shaped
# invalid_request_error with the stable token Claude Code parses. "too
# many tokens" is absent: it also appears in 429 texts.
_CONTEXT_LENGTH_ERROR_MARKERS: tuple[str, ...] = (
    "maximum context length",
    "context length exceeded",
    "context_length_exceeded",
    "prompt is too long",
    "exceeds the model's maximum context",
)
# Stable token from the Claude Code gateway protocol: its recovery path
# (retry with a smaller max_tokens, then compact) keys on this substring.
_PROMPT_TOO_LONG_TOKEN = "capability_rejected: prompt_too_long"

# Message threads (Claude Code v2.1.278+, beta message-threads-2026-08-12):
# sent whenever the CLI believes it talks to api.anthropic.com, i.e. through
# the forward-proxy, never behind a custom ANTHROPIC_BASE_URL. The first
# request of a turn carries the whole conversation with ``thread: {"type":
# "create"}``; the tool-result steps that follow carry only the delta -- the
# attribution block as the entire ``system``, the new tool results, no
# earlier messages, no tools -- with ``thread: {"type": "continue",
# "previous_message_id": ...}``, expecting the upstream to hold the rest
# under the id of the previous response. Anthropic does; here the router
# does (``services.thread_store``): every response handed out under a
# ``thread`` field is recorded, and a continuation is rebuilt into the full
# request before translation. Forwarding the delta as a conversation of its
# own would make the upstream answer a request with no system prompt and no
# question -- on a gateway that fills in a default prompt of its own, a
# greeting in the middle of a tool loop. A continuation the store cannot
# resume (restart, eviction, TTL) is answered with this 400 instead:
# measured on 2.1.278, it makes the CLI resend the same step as a full
# ``create`` request at once, whatever the error wording, and finish the
# turn.
_THREAD_CONTINUE_REJECTED = "thread_continue"
_THREAD_CONTINUE_MESSAGE = (
    "message-thread continuation (thread.type=continue) names a response this "
    "router no longer holds: resend the full conversation"
)


def apply_param_compat(
    openai_request: dict[str, Any], cfg: ProviderCfg
) -> dict[str, Any]:
    """Adapt request parameters to upstream requirements (GPT-5.x reasoning models).

    Modifies and returns the same ``openai_request`` dict: renames the
    ``max_tokens`` key to the name from ``cfg.token_param`` (when it
    differs) and drops parameters listed in ``cfg.drop_params``. Values of
    ``cfg.drop_params`` are already validated by the ``ProviderCfg`` schema.

    The rename is driven by ``cfg.token_param`` rather than a hardcoded
    literal, so the limit's name in the request always matches the
    provider's configuration. For the Responses API the call is a no-op:
    ``convert_claude_to_responses`` sets ``max_output_tokens`` directly and
    never creates a ``max_tokens`` key, so no double rename occurs, while
    ``drop_params`` remains a working emergency lever for both endpoint
    flavors.

    Args:
        openai_request: OpenAI request dict (Chat Completions or Responses).
        cfg: provider configuration.

    Returns:
        The same dict with compatibility applied.
    """
    if cfg.token_param != "max_tokens" and "max_tokens" in openai_request:
        openai_request[cfg.token_param] = openai_request.pop("max_tokens")
    for name in cfg.drop_params:
        openai_request.pop(name, None)
    return openai_request


def visible_tools(
    tools: list[ClaudeTool] | None,
    messages: list[ClaudeMessage],
    provider_name: str,
    *,
    log_issues: bool = True,
) -> list[ClaudeTool] | None:
    """Keep the tools the model could see on the Claude API.

    Claude Code's MCP tool search marks most MCP tools ``defer_loading``:
    the Claude API hides such a tool from the model until the conversation
    carries a ``tool_addition`` block referencing it by name (beta
    ``mid-conversation-tool-changes-2026-07-01``; Claude Code puts the block
    into a system-role message at the point where ToolSearch surfaced the
    tool), and the ``DeferredToolPlaceholder`` entry -- deferred and never
    referenced -- only keeps that machinery active. An OpenAI-format
    upstream has no deferral, so the same visibility rule is applied here:
    a non-deferred tool always goes upstream, a deferred one once
    referenced, the placeholder never (by name, not only by its flag).
    Sending everything instead shows the model every deferred schema and
    lets it call a tool Claude Code has not loaded, which the CLI rejects.

    A block that carries a full definition rather than a reference (a newer
    shape) counts as a reference to its name, and its definition is used
    only for a tool the request does not define; an invalid definition, and
    a reference to a name the request does not define, are logged and
    skipped rather than failing the request.

    Args:
        tools: the request's ``tools`` (or None).
        messages: the conversation, scanned for ``tool_addition`` blocks.
        provider_name: provider name for logging.
        log_issues: whether an unresolved reference or an invalid definition
            is worth a warning; ``False`` for ``count_tokens``, which follows
            the same path.

    Returns:
        The tools to send upstream, in the request's order, with the
        definitions carried by ``tool_addition`` blocks for tools the
        request does not define appended; ``None`` when the request had none.
    """
    if tools is None:
        return None

    def from_definition(definition: Mapping[str, Any]) -> ClaudeTool | None:
        try:
            return ClaudeTool.model_validate(definition)
        except ValidationError:
            return None

    outcome = resolve_visible(
        tools,
        (
            block.tool
            for message in messages
            if isinstance(message.content, list)
            for block in message.content
            if isinstance(block, ClaudeContentBlockToolAddition)
        ),
        name_of=lambda tool: tool.name,
        deferred_of=lambda tool: bool(tool.defer_loading),
        from_definition=from_definition,
    )
    if log_issues:
        for name in outcome.invalid:
            logger.warning("tool_addition_invalid", provider=provider_name, name=name)
        if outcome.unresolved:
            logger.warning(
                "tool_addition_unresolved",
                provider=provider_name,
                names=outcome.unresolved[:DROPPED_TOOLS_LOG_SAMPLE],
                unresolved_count=len(outcome.unresolved),
            )
    return outcome.visible


def cap_tools(
    tools: list[ClaudeTool] | None,
    tools_max: int,
    provider_name: str,
    *,
    log_dropped: bool = True,
) -> list[ClaudeTool] | None:
    """Truncate the ``tools`` array to the provider's limit, keeping builtins.

    OpenAI hard-limits the ``tools`` array to 128 elements. When exceeded,
    all Claude Code builtin tools (Bash, Read, Edit, ...) are kept, MCP
    tools are filled up to the cap in their original order, and the tail is
    dropped. If ``tools_max <= 0``, no truncation is applied.

    Args:
        tools: array of tools from the Claude request (or None).
        tools_max: maximum number of elements; 0 = no limit.
        provider_name: provider name for logging.
        log_dropped: whether a truncation is worth a warning; ``False`` for
            ``count_tokens``, which sends nothing upstream.

    Returns:
        Truncated tools array (or the original, or None).
    """
    if tools is None or tools_max <= 0 or len(tools) <= tools_max:
        return tools

    builtins = [t for t in tools if t.name in CLAUDE_BUILTIN_TOOL_NAMES]
    mcp_tools = [t for t in tools if t.name not in CLAUDE_BUILTIN_TOOL_NAMES]

    slots_for_mcp = max(0, tools_max - len(builtins))
    kept_mcp = mcp_tools[:slots_for_mcp]
    dropped = mcp_tools[slots_for_mcp:]

    if dropped and log_dropped:
        dropped_names = [t.name for t in dropped[:DROPPED_TOOLS_LOG_SAMPLE]]
        logger.warning(
            "tools array capped for openai provider",
            provider=provider_name,
            tools_max=tools_max,
            total_tools=len(tools),
            builtin_tools=len(builtins),
            mcp_tools=len(mcp_tools),
            dropped_count=len(dropped),
            dropped_sample=dropped_names,
        )

    # builtins first, then MCP tools in original order; result <= tools_max.
    return builtins + kept_mcp


def _describe_failure(exc: BaseException) -> str:
    """Render an SDK exception together with the explicit causes behind it.

    ``str()`` of ``openai.APIConnectionError`` is the fixed text
    "Connection error." (``APITimeoutError``: "Request timed out."): the
    transport failure that actually happened -- an expired upstream
    certificate, a refused port, a DNS miss -- sits in ``__cause__``, where
    httpx and the SDK put it with an explicit ``raise ... from``. Without
    the chain the router's log and the client's 502 read the same for a
    certificate incident and for a network outage.

    Only ``__cause__`` is followed, never the implicit ``__context__``: the
    latter would drag in whatever exception happened to be active in an
    ``except`` block. A cause whose text repeats the one above it (httpx
    wraps ``ssl`` errors with the same message) is left out.

    Args:
        exc: exception raised by the OpenAI SDK.

    Returns:
        ``str(exc)``, followed by ``Type: message`` of each explicit cause
        in brackets, outermost first; ``str(exc)`` alone when there is none.
    """
    message = str(exc)
    causes: list[str] = []
    seen_text = {message}
    seen_ids = {id(exc)}
    cause = exc.__cause__
    while cause is not None and id(cause) not in seen_ids:
        seen_ids.add(id(cause))
        text = str(cause)
        if text not in seen_text:
            seen_text.add(text)
            causes.append(f"{type(cause).__name__}: {text}")
        cause = cause.__cause__
    if not causes:
        return message
    return f"{message} [caused by {'; '.join(causes)}]"


def _error_result(exc: ProviderError) -> ProviderResult:
    """Render a provider error as the client's JSON response.

    Args:
        exc: the terminal provider error.

    Returns:
        Anthropic-format error body with the error's status; a
        ``retry-after`` header when the error carries a wait.
    """
    headers = (
        {"retry-after": retry_after_header(exc.retry_after_s)}
        if exc.retry_after_s is not None
        else None
    )
    return _json_result(
        exc.status_code,
        anthropic_error_body(exc.error_type, exc.message),
        extra_headers=headers,
    )


def _json_result(
    status_code: int,
    content: dict[str, Any],
    *,
    extra_headers: Mapping[str, str] | None = None,
) -> ProviderResult:
    """Build a ProviderResult with a JSON body, matching fastapi.JSONResponse serialization.

    The ``json.dumps`` parameters match ``starlette.responses.JSONResponse``,
    so the provider's move to ProviderResult does not change the response
    bytes.

    Args:
        status_code: HTTP status of the response.
        content: response body (Anthropic-compatible JSON).
        extra_headers: response headers beyond ``content-type``.

    Returns:
        ProviderResult with a UTF-8 JSON body and a ``content-type`` header.
    """
    body = json.dumps(
        content, ensure_ascii=False, allow_nan=False, indent=None, separators=(",", ":")
    ).encode("utf-8")
    return ProviderResult(
        status_code=status_code,
        headers={"content-type": "application/json", **(extra_headers or {})},
        body=body,
    )


def _invalid_request(exc: ValidationError) -> ProviderResult:
    """The 400 for a client body the Anthropic request schema rejects."""
    error = exc.errors(include_input=False, include_url=False)[0]
    loc = error["loc"]
    detail = error["msg"]
    if loc[:1] == ("messages",) and loc[2:4] == ("content", "blocks"):
        # Pydantic includes the list union branch and the discriminator tag in
        # the location. Only the index and field names exist in the request.
        loc = loc[:3] + loc[4:5] + loc[6:]
        if error["type"] == "union_tag_invalid":
            tag = (error.get("ctx") or {}).get("tag", "")
            label = f" '{tag}'" if re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", str(tag)) else ""
            detail = (
                f"This route cannot translate content block{label}. "
                "Resume on a route that supports this block, or start a new conversation "
                "with a summary of the task."
            )
        elif error["type"] == "union_tag_not_found":
            detail = "A content block must have a type."
        elif error["type"] == "list_type":
            detail = "Expected a string or an array of content blocks."
    path = "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in loc)
    message = f"{path.lstrip('.') or 'request'}: {detail}"
    return _json_result(400, anthropic_error_body("invalid_request_error", message))


async def _encode_sse(chunks: AsyncIterator[str]) -> AsyncIterator[bytes]:
    """Encode a response_converter SSE-string stream into a ProviderResult byte stream.

    Args:
        chunks: async iterator of Anthropic SSE lines from response_converter.

    Yields:
        The same frames, encoded as UTF-8.
    """
    async for chunk in chunks:
        yield chunk.encode("utf-8")


class OpenAITranslateProvider:
    """Translating provider on top of an OpenAI-compatible upstream."""

    def __init__(
        self,
        name: str,
        cfg: ProviderCfg,
        api_key: SecretStr | None,
        ca_bundle_path: Path | None,
        upstream: UpstreamSettings,
    ) -> None:
        """Create the provider, the httpx client with the CA bundle, and AsyncOpenAI.

        Args:
            name: provider name in the registry.
            cfg: provider configuration.
            api_key: upstream API key, or None with ``chatgpt_oauth`` --
                the provider then authenticates with the stored ChatGPT
                subscription credential (auth.chatgpt_oauth) instead.
            ca_bundle_path: path to the CA bundle, or None for system roots.
            upstream: outbound connection settings (IPv4 binding, pool
                limits).
        """
        self.name = name
        self.cfg = cfg
        timeout = httpx.Timeout(
            connect=10.0,
            read=float(cfg.stream_read_timeout_s),
            write=60.0,
            pool=10.0,
        )
        verify = build_upstream_verify(ca_bundle_path, cfg.tls_verify_hostname)
        self._oauth: ChatGPTOAuthProvider | None = None
        if cfg.chatgpt_oauth:
            self._oauth = ChatGPTOAuthProvider(ChatGPTTokenStore(Path("state/chatgpt_auth.json")))
            self._http_client = httpx.AsyncClient(
                timeout=timeout,
                transport=build_upstream_transport(upstream, verify),
                auth=self._oauth_auth(),
            )
        else:
            self._http_client = httpx.AsyncClient(
                timeout=timeout,
                transport=build_upstream_transport(upstream, verify),
            )
        # max_retries is set explicitly: the SDK default (2) was exhausted in
        # ~1.5s and dropped the client on 429/5xx that outlived that window.
        # Retries happen inside the SDK before AsyncStream is created, so the
        # streaming response never risks splicing two different generations
        # together.
        self._client = AsyncOpenAI(
            # With chatgpt_oauth the real Authorization header comes from
            # the httpx auth hook; the SDK still requires some api_key, so
            # the placeholder keeps it constructor-happy. The hook overwrites
            # authorization, so the placeholder never reaches the wire.
            api_key=api_key.get_secret_value() if api_key is not None else "chatgpt-oauth",
            base_url=cfg.base_url,
            default_headers=dict(cfg.extra_headers),
            http_client=self._http_client,
            max_retries=UPSTREAM_MAX_RETRIES,
        )
        self.active_requests: dict[str, asyncio.Event] = {}
        # Lives as long as the provider (the registry is created at process
        # startup), so a tool call chain outlives individual requests.
        # Populated only on the Responses API path.
        self._reasoning_cache = ReasoningCache()
        # Same lifetime: a client continues a thread across requests, and
        # both listeners share the registry, so they share the store.
        self._threads = ThreadStore(name)
        # The gateway meters output tokens per key, so the window is the
        # provider's, not the request's: one gate for all of its requests.
        self._quota = QuotaGate(name)

    def _oauth_auth(self) -> httpx.Auth:
        """httpx auth that injects the live subscription headers per request.

        Only called when ``cfg.chatgpt_oauth`` set the holder. The hook
        runs on every outgoing request, so a token refreshed mid-session
        lands on the next request; the refresh itself is coordinated per
        credential store (auth.chatgpt_oauth). The destination is
        re-checked on every request before the bearer is attached --
        schema validation pins base_url at startup, this is the runtime
        half of that guarantee.
        """
        oauth = cast(ChatGPTOAuthProvider, self._oauth)

        class _SubscriptionAuth(httpx.Auth):
            # The callback belongs to the hook, not to the provider; the
            # underscore name keeps ruff's self-convention check quiet.
            async def async_auth_flow(
                _self, request: httpx.Request  # noqa: N805
            ) -> AsyncGenerator[httpx.Request, httpx.Response]:
                if request.url != httpx.URL(f"{SUBSCRIPTION_ENDPOINT}/responses"):
                    raise APIError(
                        "refusing to attach the ChatGPT subscription credential to this endpoint",
                        request,
                        body=None,
                    )
                try:
                    headers = await oauth.get_auth_headers()
                except ChatGPTAuthError as exc:
                    raise APIError(str(exc), request, body=None) from exc
                for key, value in headers.items():
                    request.headers[key] = value
                yield request

        return _SubscriptionAuth()

    async def create_chat_completion(
        self,
        request: dict[str, Any],
        request_id: str | None = None,
        *,
        client_channel: ClientChannel | None = None,
    ) -> dict[str, Any]:
        """Perform a non-streaming request to the upstream with cancellation support.

        Endpoint is selected by ``cfg.api_flavor``: ``chat`` -> chat
        completions, ``responses`` -> responses.

        Args:
            request: OpenAI request body (Chat Completions or Responses).
            request_id: identifier for cooperative cancellation.
            client_channel: transport status while aggregating a subscription response.

        Returns:
            OpenAI response as a dict.

        Raises:
            ProviderError: on upstream error or cancellation (499).
        """
        if request_id:
            cancel_event = asyncio.Event()
            self.active_requests[request_id] = cancel_event

        if self.cfg.chatgpt_oauth:
            if not request_id:
                return await self._aggregate_subscription(request, None)
            cancel_event = self.active_requests[request_id]
            work = asyncio.create_task(self._aggregate_subscription(request, request_id))
            cancelled = asyncio.create_task(
                self._wait_for_subscription_cancel(cancel_event, client_channel)
            )
            try:
                subscription_done, _ = await asyncio.wait(
                    (work, cancelled), return_when=asyncio.FIRST_COMPLETED
                )
                if cancelled in subscription_done:
                    cancelled.result()
                    raise ProviderError("Request cancelled by client", 499)
                if cancel_event.is_set():
                    raise ProviderError("Request cancelled by client", 499)
                return await work
            finally:
                cancel_event.set()
                work.cancel()
                cancelled.cancel()
                await asyncio.gather(work, cancelled, return_exceptions=True)
                self.active_requests.pop(request_id, None)

        try:
            # The SDK overload cannot be inferred from a dict argument, but
            # in the non-streaming branch both create coroutines return a
            # pydantic model -- the cast is warranted.
            completion_task = asyncio.create_task(
                cast(
                    "Coroutine[Any, Any, BaseModel]",
                    self._within_quota(
                        lambda: self._client.responses.create(**request)
                        if self.cfg.api_flavor == "responses"
                        else self._client.chat.completions.create(**request),
                        request_id,
                    ),
                )
            )
            if request_id:
                cancel_task = asyncio.create_task(self.active_requests[request_id].wait())
                done, pending = await asyncio.wait(
                    [completion_task, cancel_task],
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
                if cancel_task in done:
                    completion_task.cancel()
                    raise ProviderError(
                        message="Request cancelled by client", status_code=499
                    )
                completion = await completion_task
            else:
                completion = await completion_task
            result: dict[str, Any] = completion.model_dump()
            return result
        except APIError as exc:
            raise self._to_provider_error(exc) from exc
        finally:
            if request_id and request_id in self.active_requests:
                del self.active_requests[request_id]

    @staticmethod
    async def _wait_for_subscription_cancel(
        event: asyncio.Event, channel: ClientChannel | None
    ) -> None:
        if channel is None:
            await event.wait()
            return
        while not event.is_set():
            if await channel.is_disconnected():
                return
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(event.wait(), timeout=0.1)

    async def _aggregate_subscription(
        self, request: dict[str, Any], request_id: str | None
    ) -> dict[str, Any]:
        """Consume the streaming-only backend, closing it on cancellation or exit."""
        stream = None
        try:
            stream = await self.create_stream(request, request_id)
            async for event in stream:
                event_type = getattr(event, "type", None)
                if event_type == "error":
                    raise ProviderError(getattr(event, "message", None) or "upstream error", 502)
                if event_type in (
                    "response.completed",
                    "response.incomplete",
                    "response.failed",
                ):
                    response_obj = getattr(event, "response", None)
                    if response_obj is None:
                        break
                    if event_type == "response.failed":
                        err = getattr(response_obj, "error", None)
                        detail = getattr(err, "message", None) or "upstream response failed"
                        raise ProviderError(detail, 502)
                    # completed and incomplete both carry the full
                    # response object, which is exactly what a
                    # non-streaming ``responses.create`` would have
                    # returned; incomplete keeps the partial answer
                    # and its own status/finish reason.
                    aggregated: dict[str, Any] = response_obj.model_dump()
                    return aggregated
        except ProviderError:
            raise
        except APIError as exc:
            # SDK SSE errors flow through the normal provider error
            # mapping, same as the ordinary request path.
            raise self._to_provider_error(exc) from exc
        except Exception as exc:
            raise ProviderError(f"subscription stream failed: {exc}", 502) from exc
        finally:
            if stream is not None:
                await stream.close()
        raise ProviderError("upstream closed the stream without a terminal event", 502)


    async def _within_quota(
        self, call: Callable[[], Awaitable[_CallResult]], request_id: str | None
    ) -> _CallResult:
        """Make one upstream call, riding out the provider's quota window.

        A quota refusal (``services.upstream_quota.quota_retry_after``)
        closes the provider's gate for the hinted window, and the call is
        repeated once the gate lets it through; a request arriving while
        the gate is closed waits the same way before its first attempt. The
        whole wait is bounded by ``cfg.quota_wait_max_s``; past it the
        client gets ``429 rate_limit_error`` with ``retry-after`` (capped at
        60 s, see ``services.upstream_quota``) -- a status Claude Code
        retries by itself, unlike the gateway's ``422``, which ends the
        turn. Every other error propagates unchanged.

        Args:
            call: factory of the SDK coroutine, invoked once per attempt.
            request_id: identifier for cooperative cancellation.

        Returns:
            The SDK call's result.

        Raises:
            ProviderError: 429 when the window outlasts the wait budget, 499
                when the client leaves while waiting.
        """

        async def cancelled() -> bool:
            event = self.active_requests.get(request_id) if request_id else None
            return event is not None and event.is_set()

        deadline = time.monotonic() + self.cfg.quota_wait_max_s
        last_refusal = ""
        while True:
            if not await self._quota.wait_turn(deadline - time.monotonic(), cancelled):
                if await cancelled():
                    raise ProviderError(message="Request cancelled by client", status_code=499)
                remaining = self._quota.remaining_s()
                logger.warning(
                    "upstream_quota_exhausted",
                    provider=self.name,
                    request_id=request_id,
                    retry_after_s=round(remaining, 1),
                )
                raise ProviderError(
                    message=(
                        f"Output-token quota of provider '{self.name}' is spent; "
                        f"the window reopens in {math.ceil(remaining)} s."
                        + (f" Upstream: {last_refusal}" if last_refusal else "")
                    ),
                    status_code=429,
                    error_type="rate_limit_error",
                    retry_after_s=remaining,
                )
            try:
                return await call()
            except APIStatusError as exc:
                retry_after_s = quota_retry_after(exc.status_code, str(exc))
                if retry_after_s is None:
                    raise
                last_refusal = str(exc)
                self._quota.close(retry_after_s)

    async def create_stream(
        self, request: dict[str, Any], request_id: str | None
    ) -> AsyncStream[ChatCompletionChunk] | AsyncStream[ResponseStreamEvent]:
        """Establish a streaming connection to OpenAI, retrying on a transient 401.

        The first contact with the upstream happens BEFORE handing a
        StreamingResponse to the client: a 401 is raised synchronously as
        ``AuthenticationError`` during ``await create(stream=True)`` (via
        ``raise_for_status`` in ``_base_client``), before ``AsyncStream`` is
        created. A transient 401 with the text "insufficient permissions" is
        retried; invalid_api_key is not. If all attempts are exhausted,
        ``ProviderError(401)`` is raised (the response has not started yet,
        the status is valid).

        This loop does not retry 429 or 5xx: the SDK itself does that inside
        ``create`` (budget ``UPSTREAM_MAX_RETRIES``, exponential backoff with
        jitter, respecting ``Retry-After``). The mechanisms are kept separate
        because 401 is not part of the SDK's retryable status set and also
        requires inspecting the error text to avoid hammering a genuinely
        broken key uselessly; merging the two policies would reduce both to
        the worse of the two.

        Cooperative cancellation is checked between attempts via
        ``client_channel.is_disconnected()``.

        The endpoint is selected by ``cfg.api_flavor``; 401 classification is
        based on the SDK exception class and the error text, so it is the
        same for both flavors.

        Args:
            request: OpenAI request body, Chat Completions or Responses
                (stream=True already set).
            request_id: identifier for cooperative cancellation.

        Returns:
            ``AsyncStream`` for further iteration.

        Raises:
            ProviderError: 401 when retries are exhausted; 499 on client
                cancellation; other statuses via ``_to_provider_error``.
        """
        if request_id and request_id not in self.active_requests:
            self.active_requests[request_id] = asyncio.Event()

        last_exc: ProviderError | None = None
        for attempt in range(_MAX_STREAM_401_RETRIES + 1):
            if (
                request_id
                and request_id in self.active_requests
                and self.active_requests[request_id].is_set()
            ):
                raise ProviderError(message="Request cancelled by client", status_code=499)
            try:
                # request["stream"]=True; the SDK overload returns
                # AsyncStream, but mypy cannot infer that from a dict
                # argument -- the cast is warranted.
                if self.cfg.api_flavor == "responses":
                    return cast(
                        "AsyncStream[ResponseStreamEvent]",
                        await self._within_quota(
                            lambda: self._client.responses.create(**request), request_id
                        ),
                    )
                return cast(
                    "AsyncStream[ChatCompletionChunk]",
                    await self._within_quota(
                        lambda: self._client.chat.completions.create(**request), request_id
                    ),
                )
            except AuthenticationError as exc:
                last_exc = self._to_provider_error(exc)
                # Only transient 401 "insufficient permissions" is retried:
                # invalid_api_key / unauthorized means the key is genuinely
                # broken.
                if _TRANSIENT_401_MARKER not in str(exc).lower():
                    raise last_exc from exc
                if attempt < _MAX_STREAM_401_RETRIES:
                    logger.warning(
                        "transient 401 from openai; retrying",
                        provider=self.name,
                        attempt=attempt + 1,
                        max_retries=_MAX_STREAM_401_RETRIES,
                    )
                    await asyncio.sleep(_STREAM_401_RETRY_DELAY_S)
                    continue
                raise last_exc from exc
            except APIError as exc:
                raise self._to_provider_error(exc) from exc

        # unreachable: the loop either returns or raises on every iteration.
        if last_exc is not None:  # pragma: no cover
            raise last_exc
        raise ProviderError(  # pragma: no cover
            message="Unexpected stream creation failure", status_code=502
        )

    async def create_chat_completion_stream(
        self,
        streaming_completion: AsyncStream[ChatCompletionChunk]
        | AsyncStream[ResponseStreamEvent],
        request_id: str | None = None,
    ) -> AsyncGenerator[str]:
        """Iterate an already-established ``AsyncStream``, yielding OpenAI SSE lines.

        Accepts an already-established stream connection (created via
        ``create_stream``), so a 401 is caught BEFORE the response stream
        starts for the client. Every event flavor is a pydantic model, so
        serialization is shared; only stream termination differs.

        Args:
            streaming_completion: ``AsyncStream`` from ``create(stream=True)``.
            request_id: identifier for cooperative cancellation.

        Yields:
            Lines of the form ``data: {json}``; for chat completions, a
            final ``data: [DONE]``.

        Raises:
            ProviderError: on upstream error or cancellation (499).
        """
        try:
            async for chunk in streaming_completion:
                if (
                    request_id
                    and request_id in self.active_requests
                    and self.active_requests[request_id].is_set()
                ):
                    raise ProviderError(
                        message="Request cancelled by client", status_code=499
                    )
                yield f"data: {json.dumps(chunk.model_dump(), ensure_ascii=False)}"
            # The Responses API does not send a [DONE] sentinel: the stream
            # terminates with a response.completed / response.incomplete /
            # response.failed event.
            if self.cfg.api_flavor == "chat":
                yield "data: [DONE]"
        except APIError as exc:
            raise self._to_provider_error(exc) from exc
        finally:
            if request_id and request_id in self.active_requests:
                del self.active_requests[request_id]

    def _to_provider_error(self, exc: APIError) -> ProviderError:
        """Map an OpenAI upstream error into a ProviderError.

        A ``BadRequestError`` whose text names a context-length overflow
        (``_CONTEXT_LENGTH_ERROR_MARKERS``) is remapped before
        ``classify_error`` into ``invalid_request_error`` with the
        ``capability_rejected: prompt_too_long`` token; other statuses are
        never remapped, so a 429 mentioning tokens keeps its meaning.

        A transport failure is rendered with its httpx cause chain (see
        ``_describe_failure``): the SDK's own text is the fixed
        "Connection error.", which cannot tell an expired upstream
        certificate from a network outage -- neither in the ``upstream
        error`` log entry nor in the 502 the client receives.

        Args:
            exc: OpenAI SDK exception.

        Returns:
            ProviderError with an appropriate status code and a readable
            message.
        """
        if isinstance(exc, BadRequestError) and any(
            marker in exc.message.lower() for marker in _CONTEXT_LENGTH_ERROR_MARKERS
        ):
            return ProviderError(
                message=f"prompt is too long: {exc.message} ({_PROMPT_TOO_LONG_TOKEN})",
                status_code=400,
                error_type="invalid_request_error",
            )
        detail = self.classify_error(_describe_failure(exc))
        if isinstance(exc, AuthenticationError):
            return ProviderError(message=detail, status_code=401)
        if isinstance(exc, RateLimitError):
            return ProviderError(message=detail, status_code=429)
        if isinstance(exc, BadRequestError):
            return ProviderError(message=detail, status_code=400)
        status_code = getattr(exc, "status_code", 502) or 502
        return ProviderError(message=detail, status_code=status_code)

    def classify_error(self, error_detail: str) -> str:
        """Produce a readable message for common upstream error patterns.

        Args:
            error_detail: upstream error string.

        Returns:
            Human-readable message (or the original, if unrecognized).
        """
        error_str = error_detail.lower()
        if "invalid_api_key" in error_str or "unauthorized" in error_str:
            return f"Invalid API key for provider '{self.name}'."
        if "rate_limit" in error_str or "quota" in error_str:
            return f"Rate limit exceeded for provider '{self.name}'."
        if "model" in error_str and ("not found" in error_str or "does not exist" in error_str):
            return f"Model not found on provider '{self.name}'."
        if "billing" in error_str or "payment" in error_str:
            return f"Billing issue on provider '{self.name}'."
        return error_detail

    def cancel_request(self, request_id: str) -> bool:
        """Cancel an active request by identifier.

        Args:
            request_id: request identifier.

        Returns:
            True if the request was active and marked for cancellation.
        """
        event = self.active_requests.get(request_id)
        if event is not None:
            event.set()
            return True
        return False

    def _resume_continuation(
        self, raw_body: bytes, thread: ClaudeThread, model: str
    ) -> tuple[bytes, dict[str, Any]] | ProviderResult:
        """Rebuild a thread continuation into the full request it stands for.

        Args:
            raw_body: the continuation as the client sent it.
            thread: its ``thread`` field.
            model: the model the client named, for the log.

        Returns:
            The rebuilt request, as bytes for validation and as the mapping
            to record the response under -- or, when the store holds nothing
            under ``previous_message_id``, the 400 that makes the client
            resend the full conversation (see ``_THREAD_CONTINUE_MESSAGE``).
            The marker header keeps that reply out of the monitor's error
            counters.
        """
        try:
            held = self._threads.resume(thread.previous_message_id, json.loads(raw_body))
        except ThreadMissError as miss:
            logger.info(
                "thread_continue_rejected",
                provider=self.name,
                model=model,
                previous_message_id=thread.previous_message_id,
                reason=miss.reason,
            )
            return _json_result(
                400,
                anthropic_error_body("invalid_request_error", _THREAD_CONTINUE_MESSAGE),
                extra_headers={CAPABILITY_REJECTED_HEADER: _THREAD_CONTINUE_REJECTED},
            )
        logger.info(
            "thread_resumed",
            provider=self.name,
            model=model,
            previous_message_id=thread.previous_message_id,
            messages=len(held.get("messages") or []),
        )
        return json.dumps(held, ensure_ascii=False).encode("utf-8"), held

    async def handle_messages(  # noqa: PLR0911
        self,
        raw_body: bytes,
        client_headers: Mapping[str, str],
        client_channel: ClientChannel,
        upstream_model: str | None,
        limits: RouteLimits,
        *,
        query: str = "",
        bridge_reasoning_effort: ReasoningEffort | None = None,
    ) -> ProviderResult:
        """Translate ``/v1/messages`` into OpenAI and return an Anthropic response.

        ``query`` is accepted for the provider contract and ignored: the
        OpenAI-format upstream has no counterpart for the Anthropic target's
        query string.
        """
        try:
            parsed = ClaudeMessagesRequest.model_validate_json(raw_body)
        except ValidationError as exc:
            return _invalid_request(exc)

        # The conversation to record the response under, when the client
        # threads: the body itself on ``create``, the rebuilt one on
        # ``continue`` (validated again -- it is what goes upstream). Parsed
        # from the bytes rather than dumped from the model: the record must
        # be what the client sent, extra fields the schema ignores included.
        held: dict[str, Any] | None = None
        if parsed.thread is not None:
            if parsed.thread.type == "continue":
                resumed = self._resume_continuation(raw_body, parsed.thread, parsed.model)
                if isinstance(resumed, ProviderResult):
                    return resumed
                raw_body, held = resumed
                try:
                    parsed = ClaudeMessagesRequest.model_validate_json(raw_body)
                except ValidationError as exc:
                    return _invalid_request(exc)
            else:
                held = json.loads(raw_body)

        request_id = str(uuid.uuid4())
        is_responses = self.cfg.api_flavor == "responses"
        openai_request = self._build_openai_request(
            parsed,
            upstream_model,
            limits,
            bridge_reasoning_effort=bridge_reasoning_effort,
        )

        if limits.context_window is not None:
            rejected = self._enforce_context_window(openai_request, limits.context_window)
            if rejected is not None:
                return rejected

        if parsed.stream:
            if not is_responses:
                # stream_options is a chat-completions-only parameter (usage
                # is read from it there). The Responses API rejects it as an
                # unknown parameter; usage arrives in the terminal event
                # instead.
                openai_request.setdefault("stream_options", {})
                openai_request["stream_options"]["include_usage"] = True

            # First contact with OpenAI happens BEFORE the stream is handed
            # to the client: transient 401 is retried; exhaustion produces a
            # proper JSON response (the response has not started yet).
            try:
                streaming_completion = await self.create_stream(
                    openai_request, request_id
                )
            except BaseException as exc:
                self.active_requests.pop(request_id, None)
                if not isinstance(exc, ProviderError):
                    raise
                # Terminal failure before the stream starts: SDK attempts are
                # exhausted. Without this log entry, the incident is only
                # visible as a client-side failure.
                logger.warning(
                    "upstream error before stream start; returning error response",
                    provider=self.name,
                    request_id=request_id,
                    status_code=exc.status_code,
                    detail=exc.message,
                )
                return _error_result(exc)

            stream = self.create_chat_completion_stream(
                streaming_completion, request_id
            )
            # Branching instead of picking a function: the Responses
            # converter needs the reasoning cache, which the chat converter
            # does not have.
            converted = (
                convert_responses_streaming_to_claude_with_cancellation(
                    stream,
                    parsed,
                    logger,
                    client_channel,
                    self,
                    request_id,
                    reasoning_cache=self._reasoning_cache,
                    require_terminal_event=self.cfg.chatgpt_oauth,
                )
                if is_responses
                else convert_openai_streaming_to_claude_with_cancellation(
                    stream, parsed, logger, client_channel, self, request_id
                )
            )
            if held is not None:
                converted = self._threads.record_stream(held, converted)

            async def release() -> None:
                # The SDK stream closes its httpx response only in the
                # finally of its own generator, which never runs when the
                # body is not iterated; the cancellation entry is otherwise
                # dropped by create_chat_completion_stream's finally.
                if request_id:
                    self.active_requests.pop(request_id, None)
                await streaming_completion.close()

            return ProviderResult(
                status_code=200,
                headers={
                    "content-type": "text/event-stream",
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                },
                body=_encode_sse(with_keepalive(converted, provider=self.name)),
                release=release,
            )

        try:
            openai_response = await self.create_chat_completion(
                openai_request, request_id, client_channel=client_channel
            )
        except ProviderError as exc:
            logger.warning(
                "upstream error on non-streaming request; returning error response",
                provider=self.name,
                request_id=request_id,
                status_code=exc.status_code,
                detail=exc.message,
            )
            return _error_result(exc)
        claude_response = (
            convert_responses_to_claude_response(
                openai_response, parsed, reasoning_cache=self._reasoning_cache
            )
            if is_responses
            else convert_openai_to_claude_response(openai_response, parsed)
        )
        if held is not None:
            self._threads.record(claude_response["id"], held, claude_response["content"])
        # An upstream that closes the turn with no text and no tool call
        # (DeepSeek on a chat array ending in a system message) is otherwise
        # indistinguishable from a normal end_turn in the log. Text that is
        # only whitespace counts as none: the client sees a blank turn.
        if not any(
            block["type"] == Constants.CONTENT_TOOL_USE
            or (block["type"] == Constants.CONTENT_TEXT and block["text"].strip())
            for block in claude_response["content"]
        ):
            logger.warning(
                "empty_completion",
                provider=self.name,
                model=parsed.model,
                upstream_model=openai_request["model"],
                stream=False,
                finish_reason=(
                    openai_response.get("status")
                    if is_responses
                    else openai_response["choices"][0].get("finish_reason")
                ),
            )
        return _json_result(200, claude_response)

    def _build_openai_request(
        self,
        parsed: ClaudeMessagesRequest,
        upstream_model: str | None,
        limits: RouteLimits,
        *,
        log_dropped_tools: bool = True,
        bridge_reasoning_effort: ReasoningEffort | None = None,
    ) -> dict[str, Any]:
        """Translate a parsed Claude request into the upstream wire body.

        Shared by ``handle_messages`` and ``count_tokens`` so the token
        estimate is computed on exactly the payload that would be sent:
        tools capped to ``cfg.tools_max``, converted for ``cfg.api_flavor``,
        parameter names adapted by ``apply_param_compat``, and an explicit
        ``stream`` bool.

        Args:
            parsed: validated Anthropic request; its ``tools`` are capped in place.
            upstream_model: upstream model name, or ``None`` to keep ``parsed.model``.
            limits: the route's effective token limits.
            log_dropped_tools: whether a tools cap is worth a warning (see ``cap_tools``).
            bridge_reasoning_effort: explicit effort from a Responses bridge request,
                used instead of the parsed Anthropic ``output_config.effort``.

        Returns:
            OpenAI request dict (Chat Completions or Responses).
        """
        # What the model could see on the Claude API: a deferred tool stays
        # hidden until a tool_addition block in the conversation surfaces it
        # (see visible_tools). Applied before the cap, so the cap counts
        # only tools that go upstream.
        parsed.tools = visible_tools(
            parsed.tools, parsed.messages, self.name, log_issues=log_dropped_tools
        )
        # Tools array truncated to the openai upstream limit (128 for
        # OpenAI). Applied BEFORE conversion: works with ClaudeTool models
        # (the .name field); the logic does not touch the passthrough
        # provider (byte-for-byte forwarding).
        if self.cfg.tools_max > 0 and parsed.tools is not None:
            parsed.tools = cap_tools(
                parsed.tools, self.cfg.tools_max, self.name, log_dropped=log_dropped_tools
            )

        # The schema validator guarantees that openai-translate sets
        # max_tokens_limit, and a rule override is an int too, so the
        # effective value is never None. The cast is warranted:
        # OpenAITranslateProvider is only constructed for openai-translate.
        max_tokens_limit = cast(int, limits.max_tokens_limit)
        if self.cfg.api_flavor == "responses":
            openai_request = convert_claude_to_responses(
                parsed,
                upstream_model if upstream_model is not None else parsed.model,
                max_tokens_limit=max_tokens_limit,
                reasoning_effort_fallback=self.cfg.reasoning_effort,
                reasoning_cache=self._reasoning_cache,
            )
        else:
            openai_request = convert_claude_to_openai(
                parsed, upstream_model, max_tokens_limit=max_tokens_limit
            )
            effort = bridge_reasoning_effort
            if effort is None and parsed.output_config is not None:
                effort = parsed.output_config.effort
            if self.cfg.forward_chat_reasoning_effort and effort is not None:
                openai_request["reasoning_effort"] = effort
        apply_param_compat(openai_request, self.cfg)

        # Always an explicit bool: some OpenAI-compatible gateways answer 400
        # to a body whose ``stream`` is missing or ``null``, and the SDK
        # serializes a ``None`` kwarg as ``null`` instead of dropping it.
        openai_request["stream"] = bool(parsed.stream)
        if self.cfg.chatgpt_oauth:
            # The subscription backend is streaming-only ("Stream must be
            # set to true"); force it and aggregate for non-streaming
            # clients. It also rejects a stored response ("Store must be
            # set to false"). Scoped here, NOT in the shared converter:
            # the base Responses API defaults store to true for ordinary
            # API-key routes, and that upstream behavior must not change.
            openai_request["stream"] = True
            openai_request["store"] = False
            # The documented field for carrying reasoning across stateless
            # turns: the router replays the returned reasoning item (from
            # its tool-call cache) before the corresponding tool call on
            # the next turn.
            openai_request.setdefault("include", []).append("reasoning.encrypted_content")
        return openai_request

    def _enforce_context_window(
        self, openai_request: dict[str, Any], context_window: int
    ) -> ProviderResult | None:
        """Reject or clamp the request so prompt plus completion fits the window.

        Runs on the converted wire body before any upstream call, for the
        streaming and non-streaming paths alike. The budget is the window
        minus ``CONTEXT_WINDOW_RESERVE_TOKENS``; a prompt that leaves less
        than ``MIN_USEFUL_COMPLETION_TOKENS`` of it is rejected with the
        Anthropic-shaped ``invalid_request_error`` carrying the stable
        ``capability_rejected: prompt_too_long`` token (Claude Code then
        retries with a smaller ``max_tokens`` and compacts when nothing
        fits); otherwise the completion budget is lowered to what remains.

        Args:
            openai_request: converted wire body; its token-limit key is
                lowered in place when clamped.
            context_window: the route's effective ``context_window`` (the
                rule's override, or the provider's own value).

        Returns:
            The 400 ProviderResult for the client, or ``None`` when the
            request may proceed.
        """
        budget = context_window - CONTEXT_WINDOW_RESERVE_TOKENS
        estimate = estimate_openai_request_tokens(openai_request)
        model = openai_request.get("model")
        # The only protection for upstreams that answer an overflow with a
        # retried 500 instead of a context-length 400 (MiniMax-M3).
        if estimate + MIN_USEFUL_COMPLETION_TOKENS > budget:
            logger.warning(
                "context_window_reject",
                provider=self.name,
                model=model,
                estimate=estimate,
                context_window=context_window,
            )
            message = (
                f"prompt is too long: {estimate} tokens > "
                f"{budget - MIN_USEFUL_COMPLETION_TOKENS} maximum "
                f"({_PROMPT_TOO_LONG_TOKEN})"
            )
            return _json_result(400, anthropic_error_body("invalid_request_error", message))

        # The Responses converter writes max_output_tokens directly, while
        # apply_param_compat renames the chat converter's max_tokens to
        # cfg.token_param -- so the key differs per flavor.
        token_key = (
            "max_output_tokens" if self.cfg.api_flavor == "responses" else self.cfg.token_param
        )
        requested = openai_request[token_key]
        clamped = min(requested, budget - estimate)
        if clamped != requested:
            openai_request[token_key] = clamped
            logger.info(
                "context_window_clamp",
                provider=self.name,
                model=model,
                estimate=estimate,
                requested=requested,
                clamped=clamped,
            )
        return None

    async def count_tokens(
        self,
        raw_body: bytes,
        client_headers: Mapping[str, str],
        upstream_model: str | None,
        limits: RouteLimits,
        *,
        query: str = "",
    ) -> ProviderResult:
        """Estimate the input token count locally (the upstream has no count_tokens).

        The count request is wrapped into a ``ClaudeMessagesRequest`` with
        the minimum completion budget and pushed through the same builder
        as ``handle_messages``, so the number reflects the converted wire
        payload (capped tools, tool definitions, tool-call arguments)
        rather than the raw Anthropic text. The tools cap still applies --
        the count must match the request that follows -- but stays silent:
        nothing is sent upstream, so no tool is actually dropped.
        """
        try:
            parsed = ClaudeTokenCountRequest.model_validate_json(raw_body)
        except ValidationError as exc:
            return _invalid_request(exc)
        # A continuation counts as the conversation it stands for; a delta
        # on its own would put a tiny number on the client's /context.
        if parsed.thread is not None and parsed.thread.type == "continue":
            resumed = self._resume_continuation(raw_body, parsed.thread, parsed.model)
            if isinstance(resumed, ProviderResult):
                return resumed
            try:
                parsed = ClaudeTokenCountRequest.model_validate_json(resumed[0])
            except ValidationError as exc:
                return _invalid_request(exc)
        messages_request = ClaudeMessagesRequest(
            max_tokens=MIN_COMPLETION_TOKENS, **parsed.model_dump()
        )
        openai_request = self._build_openai_request(
            messages_request, upstream_model, limits, log_dropped_tools=False
        )
        return _json_result(200, {"input_tokens": estimate_openai_request_tokens(openai_request)})

    async def aclose(self) -> None:
        """Close the OpenAI and httpx clients."""
        await self._client.close()
        await self._http_client.aclose()
