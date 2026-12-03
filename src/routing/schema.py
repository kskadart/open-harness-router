"""Pydantic schema for the ``routing.yaml`` routing file.

Describes providers, model-matching rules, and the default route. The
validator guarantees referential integrity and key safety invariants: the
default route must lead to a passthrough provider with
``forward_client_auth: true``, so the orchestrator never falls back to a
fleet model or a third-party vendor billed on its own key.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from auth.chatgpt_oauth import SUBSCRIPTION_ENDPOINT as CHATGPT_SUBSCRIPTION_ENDPOINT
from const import (
    CONTEXT_WINDOW_RESERVE_TOKENS,
    MIN_USEFUL_COMPLETION_TOKENS,
    QUOTA_WAIT_MAX_S,
)
from routing.matcher import match_model

ProviderType = Literal["passthrough", "openai-translate"]
MatchType = Literal["exact", "prefix", "contains", "regex"]
TokenParam = Literal["max_tokens", "max_completion_tokens", "max_output_tokens"]
ApiFlavor = Literal["chat", "responses"]
ReasoningEffort = Literal["none", "low", "medium", "high", "xhigh", "max"]
AuthHeaderStyle = Literal["bearer", "x-api-key"]

# Top-level OpenAI request parameters allowed to be dropped. messages/model
# are intentionally excluded: dropping them breaks the request's semantics.
_DROPPABLE_PARAMS: frozenset[str] = frozenset({"temperature", "top_p", "stop"})


class MatchRule(BaseModel):
    """A model-name matching rule."""

    type: MatchType
    value: str


class PricingCfg(BaseModel):
    """List prices of one model, in USD per million tokens.

    Read by the dashboard only (``services.monitor``): the router never
    bills anything, it multiplies the ``usage`` it sees on responses by
    these numbers so the ``/dashboard`` cost column means something. On a
    subscription-billed passthrough route the result is what the same
    traffic would cost at API prices. Unset cache prices count at the
    ``input`` price -- an upper bound; set them for a vendor that discounts
    the cache.

    Attributes:
        input: uncached prompt tokens.
        output: completion tokens.
        cache_write: prompt tokens written to the cache; ``None`` -> ``input``.
        cache_read: prompt tokens served from the cache; ``None`` -> ``input``.
    """

    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cache_write: float | None = Field(default=None, ge=0)
    cache_read: float | None = Field(default=None, ge=0)

    def rates(self) -> dict[str, float]:
        """Return the effective per-million prices, with cache fallbacks applied.

        ``cost_usd`` charges an unset cache rate at the ``input`` price --
        an upper bound, since only a vendor that discounts the cache would
        set the rate below it. The dashboard shows the same numbers the
        cost column is billed at, so the fallback is resolved here once
        instead of at every call site.

        Returns:
            The four effective rates in USD per million tokens, keyed
            ``input``, ``output``, ``cache_write`` and ``cache_read``; the
            cache rates equal ``input`` when left unset.
        """
        return {
            "input": self.input,
            "output": self.output,
            "cache_write": self.input if self.cache_write is None else self.cache_write,
            "cache_read": self.input if self.cache_read is None else self.cache_read,
        }

    def cost_usd(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        cache_write_tokens: int,
        cache_read_tokens: int,
    ) -> float:
        """Price one response's usage.

        Args:
            input_tokens: uncached prompt tokens.
            output_tokens: completion tokens.
            cache_write_tokens: prompt tokens written to the cache.
            cache_read_tokens: prompt tokens served from the cache.

        Returns:
            The cost in USD.
        """
        rates = self.rates()
        return (
            input_tokens * rates["input"]
            + output_tokens * rates["output"]
            + cache_write_tokens * rates["cache_write"]
            + cache_read_tokens * rates["cache_read"]
        ) / 1_000_000


class CodexModelCfg(BaseModel):
    """Optional capabilities advertised to Codex, independent of Messages limits."""

    display_name: str | None = None
    context_window: int | None = Field(default=None, gt=0)
    reasoning_efforts: list[ReasoningEffort] = Field(default_factory=list)
    default_reasoning_effort: ReasoningEffort | None = None
    input_modalities: list[Literal["text", "image"]] = ["text"]

    @model_validator(mode="after")
    def _validate_default_effort(self) -> CodexModelCfg:
        """A default must be one of the advertised reasoning levels."""
        if (
            self.default_reasoning_effort is not None
            and self.default_reasoning_effort not in self.reasoning_efforts
        ):
            raise ValueError("default_reasoning_effort must be included in reasoning_efforts")
        return self


class RoutingRule(BaseModel):
    """A routing rule: match -> provider (+ model substitution and limits).

    ``client_models`` lists the exact model ids a client may send for this
    rule; an ``exact`` rule falls back to its own match value.
    ``max_tokens_limit`` and ``context_window`` override the provider's
    values for the models this rule serves; ``None`` keeps the provider's,
    and both are rejected on a rule pointing at ``passthrough``. Checked by
    ``RoutingConfig._validate_client_models`` and ``_validate_rule_limits``.
    ``pricing`` overrides the provider's prices for the dashboard's cost
    column the same way (``effective_pricing``); it is allowed on either
    provider type, since it changes nothing on the wire.
    """

    match: MatchRule
    provider: str
    upstream_model: str | None = None
    max_tokens_limit: int | None = None
    context_window: int | None = None
    client_models: list[str] = Field(default_factory=list)
    codex: CodexModelCfg | None = None
    pricing: PricingCfg | None = None


def effective_pricing(provider: ProviderCfg, rule: RoutingRule | None) -> PricingCfg | None:
    """Return the prices one resolved route is costed at.

    Args:
        provider: configuration of the provider the route lands on.
        rule: the matched rule, or ``None`` for the default route.

    Returns:
        The rule's ``pricing`` when set, else the provider's, else ``None``
        (the dashboard shows tokens only).
    """
    if rule is not None and rule.pricing is not None:
        return rule.pricing
    return provider.pricing


def advertised_model_ids(rule: RoutingRule) -> list[str]:
    """Return the model ids a client may send for one rule.

    The single source of truth for what a rule offers: the validator checks
    exactly the ids ``cli.sync_client_config`` writes into the picker.

    Args:
        rule: the routing rule.

    Returns:
        The rule's ``client_models``, or the match value of an ``exact``
        rule when the list is empty; an empty list for a
        ``prefix``/``contains``/``regex`` rule that names no ids -- its
        match value is a pattern and cannot be sent as a model id.
    """
    if rule.client_models:
        return list(rule.client_models)
    return [rule.match.value] if rule.match.type == "exact" else []


def minimum_context_window(max_tokens_limit: int) -> int:
    """Return the smallest window the pre-flight can serve a request under.

    The guard in ``providers.openai_translate`` subtracts
    ``CONTEXT_WINDOW_RESERVE_TOKENS`` from the window and rejects a request
    that cannot still carry ``MIN_USEFUL_COMPLETION_TOKENS``, so a window
    merely larger than the completion cap would reject every request. This
    check uses the same floor as the guard, so a configuration that starts
    can serve at least one request.

    Args:
        max_tokens_limit: the effective cap on the completion budget.

    Returns:
        The value ``context_window`` must exceed.
    """
    return max_tokens_limit + CONTEXT_WINDOW_RESERVE_TOKENS + MIN_USEFUL_COMPLETION_TOKENS


def _window_too_small_message(context_window: int, max_tokens_limit: int) -> str:
    """Describe a window the completion cap, the reserve and the floor together fill."""
    return (
        "context_window must be greater than max_tokens_limit plus the pre-flight "
        f"reserve plus the minimum completion budget (got context_window={context_window}, "
        f"max_tokens_limit={max_tokens_limit}, reserve={CONTEXT_WINDOW_RESERVE_TOKENS}, "
        f"minimum useful completion={MIN_USEFUL_COMPLETION_TOKENS})"
    )


@dataclass(frozen=True, slots=True)
class RouteLimits:
    """The token limits one resolved route runs under.

    Carried from ``ProviderRegistry.resolve`` to the provider instead of two
    loose ints: a provider serves several rules, so neither number can be
    read off ``self.cfg`` at request time any more.

    Attributes:
        max_tokens_limit: the effective cap on the outgoing completion
            budget; ``None`` only for ``passthrough`` (no conversion).
        context_window: the effective total window, or ``None`` when
            neither the rule nor the provider declares one (no pre-flight).
    """

    max_tokens_limit: int | None
    context_window: int | None

    @classmethod
    def resolve(cls, provider: ProviderCfg, rule: RoutingRule | None) -> RouteLimits:
        """Fold a rule's overrides onto the provider's defaults.

        Args:
            provider: configuration of the provider the route lands on.
            rule: the matched rule, or ``None`` for the default route.

        Returns:
            The limits this route's requests are built and checked against.
        """
        if rule is None:
            return cls(provider.max_tokens_limit, provider.context_window)
        return cls(
            provider.max_tokens_limit
            if rule.max_tokens_limit is None
            else rule.max_tokens_limit,
            provider.context_window if rule.context_window is None else rule.context_window,
        )


class ProviderCfg(BaseModel):
    """Configuration for a single provider.

    The ``token_param`` and ``drop_params`` fields manage compatibility with
    OpenAI-compatible upstreams, where reasoning models (e.g. GPT-5.x)
    require ``max_completion_tokens`` instead of ``max_tokens`` and reject
    ``temperature``/``top_p``.

    ``max_tokens_limit`` -- the cap on the outgoing request's ``max_tokens``.
    For reasoning upstreams (GLM-5.x) a low cap is dangerous: reasoning
    tokens burn through the budget and the upstream returns empty
    ``content`` with ``stop_reason max_tokens``. Required for
    ``openai-translate``: there's intentionally no default, so a forgotten
    value fails at startup instead of silently truncating responses. Not
    applicable to ``passthrough`` (byte-for-byte forwarding without
    conversion) and stays ``None`` there. Serves as the default for every
    rule on this provider; a rule may override it for its own models
    (``RoutingRule.max_tokens_limit``).

    ``context_window`` -- the upstream model's total context (prompt plus
    completion), for ``openai-translate`` only: it drives the pre-flight
    estimate. Must exceed ``minimum_context_window(max_tokens_limit)``; a
    rule may override it. See README, "Context window and token counting".

    ``tools_max`` -- the cap on the ``tools`` array size for openai-translate
    providers. OpenAI's hard limit is 128 elements; over that, extra MCP
    tools are dropped while built-in Claude Code tools are kept. ``0`` means
    no limit (passthrough/providers with no known limit).

    ``api_flavor`` -- which OpenAI endpoint Messages translation uses: ``chat`` (the classic
    /v1/chat/completions) or ``responses`` (/v1/responses). ``responses`` is
    only valid for ``openai-translate``: on /v1/chat/completions the GPT-5.6
    family can't combine function tools with reasoning (the upstream returns
    400).

    ``reasoning_effort`` -- the reasoning level for the Responses API.
    Applied only when ``api_flavor="responses"``; ignored for ``chat``.

    ``forward_chat_reasoning_effort`` -- sends the client's explicit output
    effort as ``reasoning_effort`` to a compatible Chat Completions upstream.

    ``forward_client_auth`` -- passthrough auth mode; only applies to
    ``passthrough`` -- an explicit value on ``openai-translate`` (which
    always uses its own ``api_key_env``) is a startup error, not a silent
    no-op. Defaults to ``true``: before this field had any effect, every
    passthrough provider unconditionally forwarded the client's headers, so
    the default preserves that behavior for configs that don't set it
    explicitly. ``true`` forwards the client's own credentials unchanged
    (native Anthropic, billed through the Claude Code subscription).
    ``false`` strips the client's ``authorization``/``x-api-key`` and
    injects the provider's own key from ``api_key_env`` instead, so a
    third-party Anthropic-compatible upstream never sees the client's OAuth
    token -- Anthropic bans using a subscription credential with
    third-party products (Feb 2026 policy update).

    ``auth_header`` -- which header carries the injected key when
    ``forward_client_auth=false``: ``bearer`` sets
    ``authorization: Bearer <key>``, ``x-api-key`` sets the raw key in
    ``x-api-key``. Third-party Anthropic-compatible upstreams disagree on
    this (e.g. Kimi's Moonshot-branded endpoint expects Bearer, its Claude
    Code subscription endpoint expects x-api-key). An explicit value
    anywhere else (passthrough with ``forward_client_auth=true``, or
    ``openai-translate``) is a startup error, same reasoning as
    ``forward_client_auth`` above.

    ``fold_tool_additions`` -- resolve Claude's deferred-tool visibility in
    the router instead of forwarding ``tool_addition`` blocks. Claude Code
    (beta ``mid-conversation-tool-changes-2026-07-01``) puts them into the
    conversation from the second turn of an agent loop, and an upstream that
    does not know the block type answers 400 (Kimi: "Invalid request
    Error"). When set, passthrough removes the blocks and sends the tools
    the model could see (``services.tool_visibility``) -- the one deliberate
    exception to byte-for-byte forwarding. Only valid on passthrough with
    ``forward_client_auth=false``: a native Anthropic upstream must never be
    rewritten, and ``openai-translate`` always applies the rule. Defaults to
    ``false``.

    ``tls_verify_hostname`` -- when false, the outbound TLS connection
    skips only the hostname match against the leaf certificate; the
    certificate chain is still FULLY verified against ``ca_bundle`` (or the
    system roots): ``check_hostname=False`` with ``verify_mode`` kept at
    ``CERT_REQUIRED``, never ``verify=False``. Exists for internal dev
    gateways whose leaf certificate does not cover their FQDN.

    ``ca_bundle`` and ``extra_headers`` apply to both provider types:
    ``ca_bundle`` verifies the upstream against a private CA (a
    corporate/self-hosted Anthropic-compatible gateway); ``extra_headers``
    is merged in after this provider's own auth handling on EITHER type
    (client forwarding or own-key injection for passthrough; the
    ``api_key_env``-derived key for openai-translate) and may not name
    ``authorization``/``x-api-key`` -- on either type, that would silently
    override the auth header/key this provider forwards, injects, or
    resolves.

    ``quota_wait_max_s`` -- openai-translate only: how long a request may
    wait for the provider's output-token quota window to reopen (see
    ``services.upstream_quota``). A gateway that meters completion tokens
    per key refuses with a "retry in N minutes" hint; the router holds the
    request (and every other one to the same provider) until then and
    retries, instead of passing on a status Claude Code treats as final.
    Past this budget the client gets ``429`` with ``retry-after``. ``0``
    turns the wait off and leaves only that translation.

    ``pricing`` -- list prices for the dashboard's cost column
    (``PricingCfg``); the default for every rule on this provider, a rule
    may override it. Optional on either type and never sent anywhere.
    """

    type: ProviderType
    base_url: str
    # Explicit opt-in to native Codex/Responses forwarding. Includes the API
    # version prefix, e.g. https://api.kimi.com/coding/v1.
    responses_base_url: str | None = None
    responses_forward_client_auth: bool = False
    responses_custom_tools_as_functions: list[str] = Field(default_factory=list)
    # Compatibility for third-party native Responses upstreams that reject zero-length text.
    responses_omit_empty_text: bool = False
    api_key_env: str | None = None
    # ChatGPT subscription OAuth: the provider authenticates with the
    # credential from state/chatgpt_auth.json (cli.chatgpt_login) instead
    # of a static key. Only valid on openai-translate with
    # api_flavor="responses" targeting chatgpt.com/backend-api/codex.
    chatgpt_oauth: bool = False
    ca_bundle: str | None = None
    tls_verify_hostname: bool = True
    timeout_s: int = 120
    stream_read_timeout_s: int = 600
    extra_headers: dict[str, str] = Field(default_factory=dict)
    forward_client_auth: bool = True
    auth_header: AuthHeaderStyle = "bearer"
    fold_tool_additions: bool = False
    token_param: TokenParam = "max_tokens"
    drop_params: list[str] = Field(default_factory=list)
    max_tokens_limit: int | None = None
    context_window: int | None = None
    tools_max: int = 0
    quota_wait_max_s: float = Field(default=QUOTA_WAIT_MAX_S, ge=0)
    api_flavor: ApiFlavor = "chat"
    reasoning_effort: ReasoningEffort = "medium"
    forward_chat_reasoning_effort: bool = False
    pricing: PricingCfg | None = None

    @model_validator(mode="after")
    def _validate_chatgpt_oauth(self) -> ProviderCfg:
        """The subscription flag is only valid in its supported shape.

        ``chatgpt_oauth`` means the provider authenticates with the stored
        ChatGPT subscription credential (``cli.chatgpt_login``), not a
        static key: it requires the Responses flavor (that is what the
        subscription backend speaks) and excludes ``api_key_env`` -- the
        two auth sources would race and one would silently win.

        The ``base_url`` is pinned to the subscription backend and TLS
        hostname verification is required: the credential is a live
        account bearer token, so a misconfigured route must never be able
        to attach it to an arbitrary destination.
        """
        if not self.chatgpt_oauth:
            return self
        if self.type != "openai-translate" or self.api_flavor != "responses":
            raise ValueError(
                "chatgpt_oauth is only valid on openai-translate with "
                "api_flavor='responses' (the ChatGPT backend speaks Responses)"
            )
        if self.api_key_env:
            raise ValueError("chatgpt_oauth excludes api_key_env (OAuth, not a static key)")
        if self.base_url != CHATGPT_SUBSCRIPTION_ENDPOINT:
            raise ValueError(
                "chatgpt_oauth requires base_url="
                f"'{CHATGPT_SUBSCRIPTION_ENDPOINT}' exactly (the subscription "
                "credential may only reach the ChatGPT Codex backend)"
            )
        if not self.tls_verify_hostname:
            raise ValueError("chatgpt_oauth requires TLS hostname verification")
        if self.responses_base_url is not None:
            raise ValueError("chatgpt_oauth does not support responses_base_url")
        return self

    @model_validator(mode="after")
    def _validate_responses_base_url(self) -> ProviderCfg:
        """Credential forwarding requires a separate explicit opt-in for native Responses."""
        if self.responses_forward_client_auth and (
            self.responses_base_url is None
            or self.type != "passthrough"
            or not self.forward_client_auth
        ):
            raise ValueError(
                "responses_forward_client_auth requires responses_base_url and "
                "passthrough with forward_client_auth=true"
            )
        if self.responses_base_url is not None:
            if not self.api_key_env and not self.responses_forward_client_auth:
                raise ValueError("responses_base_url requires api_key_env")
            if not self.responses_base_url.startswith(("https://", "http://")):
                raise ValueError("responses_base_url must be an HTTP(S) URL")
        if self.responses_omit_empty_text and (
            self.chatgpt_oauth
            or (self.responses_base_url is None and self.api_flavor != "responses")
        ):
            raise ValueError("responses_omit_empty_text requires a native Responses endpoint")
        return self

    @model_validator(mode="after")
    def _validate_drop_params(self) -> ProviderCfg:
        """Allow dropping only safe top-level parameters.

        Returns:
            The validated configuration.

        Raises:
            ValueError: when trying to drop a critical parameter (e.g. messages).
        """
        forbidden = [p for p in self.drop_params if p not in _DROPPABLE_PARAMS]
        if forbidden:
            allowed = sorted(_DROPPABLE_PARAMS)
            raise ValueError(
                f"drop_params contains forbidden entries {forbidden}; "
                f"allowed: {allowed}"
            )
        return self

    @model_validator(mode="after")
    def _validate_api_flavor(self) -> ProviderCfg:
        """Forbid ``api_flavor="responses"`` outside of openai-translate.

        Messages translation chooses an OpenAI endpoint with this field.
        Native Responses ingress is independent and uses responses_base_url.

        Returns:
            The validated configuration.

        Raises:
            ValueError: when ``api_flavor="responses"`` is set on a
                passthrough provider.
        """
        if self.api_flavor == "responses" and self.type != "openai-translate":
            raise ValueError(
                f"api_flavor='responses' requires type='openai-translate', "
                f"got type='{self.type}'"
            )
        return self

    @model_validator(mode="after")
    def _validate_max_tokens_limit(self) -> ProviderCfg:
        """Forbid a missing ``max_tokens_limit`` on openai-translate.

        The old 4096 default applied silently and only showed up as long
        responses getting cut off. This is especially dangerous for
        reasoning upstreams: reasoning tokens burn through the budget before
        any visible text starts. A required explicit value catches the
        mistake at startup. ``passthrough`` forwards the request
        byte-for-byte without conversion, so the limit doesn't apply there.

        Returns:
            The validated configuration.

        Raises:
            ValueError: if an openai-translate provider didn't set
                ``max_tokens_limit``.
        """
        if self.type == "openai-translate" and self.max_tokens_limit is None:
            raise ValueError(
                "provider type='openai-translate' requires 'max_tokens_limit' "
                "(omitted value silently caps responses; passthrough is exempt)"
            )
        return self

    @model_validator(mode="after")
    def _validate_context_window(self) -> ProviderCfg:
        """Reject ``context_window`` where it has no effect or cannot hold a prompt.

        Raises:
            ValueError: a non-null ``context_window`` on a
                non-openai-translate provider, or one below
                ``minimum_context_window``.
        """
        if self.context_window is None:
            return self
        if self.type != "openai-translate":
            raise ValueError(
                "context_window only applies to openai-translate providers; "
                f"remove it from type='{self.type}'"
            )
        if (
            self.max_tokens_limit is not None
            and self.context_window <= minimum_context_window(self.max_tokens_limit)
        ):
            raise ValueError(
                _window_too_small_message(self.context_window, self.max_tokens_limit)
            )
        return self

    @model_validator(mode="after")
    def _validate_passthrough_auth(self) -> ProviderCfg:
        """Enforce that ``forward_client_auth`` and ``api_key_env`` never disagree.

        ``forward_client_auth=false`` means the router injects its own key
        instead of the client's credentials -- without ``api_key_env`` this
        would either fail at request time (no key to inject) or, worse,
        silently keep forwarding the client's Claude Code OAuth token to a
        third-party upstream. ``forward_client_auth=true`` means the
        client's own credentials are forwarded unchanged; an ``api_key_env``
        set alongside it used to be silently ignored (``providers/factory.py``
        returned before key resolution) -- that trap is now a startup error
        instead.

        Only applies to ``passthrough``: ``openai-translate`` always
        requires its own ``api_key_env`` regardless of this field (checked
        separately in ``RoutingConfig._validate_references``), so an
        explicit ``forward_client_auth`` there is rejected too -- same
        "configured value that quietly does nothing" trap.

        Returns:
            The validated configuration.

        Raises:
            ValueError: ``forward_client_auth`` explicitly set on a
                non-passthrough provider; passthrough with
                ``forward_client_auth=false`` and no ``api_key_env``; or
                passthrough with ``forward_client_auth=true`` and an
                ``api_key_env`` set.
        """
        if self.type != "passthrough":
            if "forward_client_auth" in self.model_fields_set:
                raise ValueError(
                    "forward_client_auth only applies to passthrough "
                    f"providers; remove it (type='{self.type}' always uses "
                    "its own api_key_env, forward_client_auth has no effect)"
                )
            return self
        if not self.forward_client_auth and not self.api_key_env:
            raise ValueError(
                "passthrough with forward_client_auth=false requires "
                "'api_key_env' (the router injects this key in place of "
                "the client's own credentials); if you meant to forward "
                "the client's own credentials instead, set "
                "forward_client_auth=true (or remove the field -- it "
                "now defaults to true)"
            )
        if self.forward_client_auth and self.api_key_env:
            raise ValueError(
                "passthrough with forward_client_auth=true must not set "
                "'api_key_env' (the client's own credentials are "
                "forwarded; an own key here would be silently ignored); if "
                "you meant to configure an own-key third-party upstream "
                "instead, set forward_client_auth=false"
            )
        return self

    @model_validator(mode="after")
    def _validate_fold_tool_additions_usage(self) -> ProviderCfg:
        """Reject ``fold_tool_additions`` outside an own-key passthrough provider.

        The rewrite is a deliberate exception to byte-for-byte forwarding,
        so a native Anthropic passthrough (``forward_client_auth=true``)
        must never get it, and ``openai-translate`` converts the request
        anyway and always applies the visibility rule.

        Returns:
            The validated configuration.

        Raises:
            ValueError: ``fold_tool_additions`` is set on a non-passthrough
                provider, or on passthrough with ``forward_client_auth=true``.
        """
        if not self.fold_tool_additions:
            return self
        if self.type != "passthrough":
            raise ValueError(
                "fold_tool_additions only applies to passthrough providers; "
                f"remove it (type='{self.type}' already resolves deferred "
                "tools while translating)"
            )
        if self.forward_client_auth:
            raise ValueError(
                "fold_tool_additions is only valid on passthrough with "
                "forward_client_auth=false: a native Anthropic upstream is "
                "forwarded byte-for-byte and must never be rewritten"
            )
        return self

    @model_validator(mode="after")
    def _validate_forward_chat_reasoning_effort_usage(self) -> ProviderCfg:
        """Reject the Chat Completions effort opt-in on routes where it cannot apply."""
        if self.forward_chat_reasoning_effort and (
            self.type != "openai-translate" or self.api_flavor != "chat"
        ):
            raise ValueError(
                "forward_chat_reasoning_effort is only valid on "
                "openai-translate with api_flavor='chat'"
            )
        return self

    @model_validator(mode="after")
    def _validate_auth_header_usage(self) -> ProviderCfg:
        """Reject an explicitly set ``auth_header`` where it has no effect.

        ``auth_header`` only matters for passthrough with
        ``forward_client_auth=false`` -- it picks which header the injected
        own key goes into. Setting it anywhere else (passthrough with
        ``forward_client_auth=true``, or ``openai-translate``) is exactly
        the "configured value that quietly does nothing" trap
        ``_validate_passthrough_auth`` already eliminates for
        ``api_key_env``; ``model_fields_set`` distinguishes an explicit
        value from the ``bearer`` default, so only the former is rejected.

        The two disqualifying conditions (wrong provider type vs. wrong
        passthrough mode) get separate messages: a shared message built
        from ``self.type != "passthrough" or self.forward_client_auth``
        would tell an ``openai-translate`` user to "set
        forward_client_auth=false", which is impossible to act on -- that
        field is rejected outright on ``openai-translate``
        (``_validate_passthrough_auth``).

        Returns:
            The validated configuration.

        Raises:
            ValueError: ``auth_header`` is explicitly set on a
                non-passthrough provider, or on passthrough with
                ``forward_client_auth=true``.
        """
        if "auth_header" not in self.model_fields_set:
            return self
        if self.type != "passthrough":
            raise ValueError(
                "auth_header only applies to passthrough providers; remove "
                f"it (type='{self.type}' always uses its own api_key_env "
                "directly, with no header-style choice)"
            )
        if self.forward_client_auth:
            raise ValueError(
                "auth_header has no effect on passthrough with "
                "forward_client_auth=true (the client's own credentials "
                "are forwarded, not an injected key); remove it, or set "
                "forward_client_auth=false with 'api_key_env' if an "
                "own-key upstream was intended"
            )
        return self

    @model_validator(mode="after")
    def _validate_extra_headers_auth_collision(self) -> ProviderCfg:
        """Forbid ``extra_headers`` from naming the auth header, on EITHER provider type.

        ``passthrough`` merges ``extra_headers`` in AFTER its own auth
        handling (``providers/passthrough.py`` ``_build_headers``):
        forwarding the client's credentials, or injecting the provider's own
        key under an allowlist. If ``extra_headers`` also names
        ``authorization``/``x-api-key`` it would silently override that
        header -- the client's forwarded credential, or the provider's own
        injected key -- with no startup error and no runtime signal.

        ``openai-translate`` has the exact same trap, verified against the
        installed OpenAI SDK (``openai/_base_client.py``): ``extra_headers``
        is passed as ``default_headers`` to ``AsyncOpenAI``, and
        ``_build_headers`` there computes
        ``{**self._auth_headers(...), **self.default_headers}`` --
        ``default_headers`` (which folds in our ``extra_headers`` last) is
        spread AFTER ``_auth_headers`` (the ``api_key_env``-derived
        ``Authorization`` header), so an ``extra_headers["Authorization"]``
        silently wins over the configured key there too.

        Returns:
            The validated configuration.

        Raises:
            ValueError: ``extra_headers`` sets ``authorization`` or
                ``x-api-key`` (case-insensitively).
        """
        conflicting = {name.lower() for name in self.extra_headers} & {
            "authorization",
            "x-api-key",
        }
        if conflicting:
            raise ValueError(
                f"extra_headers must not set {sorted(conflicting)} (merged "
                "in after this provider's own auth handling on both "
                "passthrough and openai-translate, so it would silently "
                "override the auth header/key this provider forwards or "
                "injects); use a header name that doesn't collide"
            )
        return self


class DefaultRoute(BaseModel):
    """The default route for an unmatched model."""

    provider: str


class RoutingConfig(BaseModel):
    """The root model for ``routing.yaml``."""

    version: Literal[1]
    providers: dict[str, ProviderCfg]
    rules: list[RoutingRule]
    default: DefaultRoute
    responses_default: DefaultRoute | None = None
    codex_catalog_path: Path | None = None

    @model_validator(mode="after")
    def _validate_references(self) -> RoutingConfig:
        """Check referential integrity and safety invariants.

        Returns:
            The validated configuration.

        Raises:
            ValueError: on a broken provider reference, a missing key on an
                openai-translate provider, an invalid regex, an
                ``upstream_model`` on a rule pointing at a passthrough
                provider, or a default that isn't a passthrough provider
                forwarding the client's own credentials.
        """
        for name, cfg in self.providers.items():
            if cfg.type == "openai-translate" and not cfg.api_key_env and not cfg.chatgpt_oauth:
                raise ValueError(
                    f"provider '{name}': openai-translate requires 'api_key_env' "
                    "(or 'chatgpt_oauth: true' for the ChatGPT subscription)"
                )

        if self.codex_catalog_path is not None and self.responses_default is None:
            raise ValueError("codex_catalog_path requires responses_default")

        if self.responses_default is not None:
            name = self.responses_default.provider
            if name not in self.providers:
                raise ValueError(f"responses_default -> unknown provider '{name}'")
            cfg = self.providers[name]
            if cfg.chatgpt_oauth:
                # The native transport is deliberately skipped for OAuth
                # providers (per-request credential injection); accepting
                # one as the native fallback would silently route Codex
                # clients through the Messages bridge instead.
                raise ValueError(
                    "responses_default.provider must not be a chatgpt_oauth "
                    "provider (no native Responses transport for it)"
                )
            if cfg.responses_base_url is None and cfg.api_flavor != "responses":
                raise ValueError("responses_default.provider must support native Responses")

        for rule in self.rules:
            if rule.provider not in self.providers:
                raise ValueError(
                    f"rule -> unknown provider '{rule.provider}'"
                )
            if rule.match.type == "regex":
                try:
                    re.compile(rule.match.value)
                except re.error as exc:
                    raise ValueError(
                        f"invalid regex '{rule.match.value}': {exc}"
                    ) from exc
            rule_provider_type = self.providers[rule.provider].type
            if rule.upstream_model is not None and rule_provider_type == "passthrough":
                raise ValueError(
                    f"rule -> provider '{rule.provider}': upstream_model is not "
                    "supported on passthrough (byte-for-byte proxying forwards "
                    "the request body, including the model field, unchanged and "
                    "cannot rewrite it; drop upstream_model or route to an "
                    "openai-translate provider)"
                )

        if self.default.provider not in self.providers:
            raise ValueError(
                f"default -> unknown provider '{self.default.provider}'"
            )
        default_cfg = self.providers[self.default.provider]
        if default_cfg.type != "passthrough" or not default_cfg.forward_client_auth:
            raise ValueError(
                "default.provider must be passthrough with "
                "forward_client_auth=true (orchestrator must never fall "
                "back to a fleet model or a third-party vendor billed on "
                "its own key)"
            )
        return self

    @model_validator(mode="after")
    def _validate_rule_limits(self) -> RoutingConfig:
        """Check the per-rule limit overrides against their provider.

        Raises:
            ValueError: an override on a rule pointing at a passthrough
                provider, or an effective pair below
                ``minimum_context_window``.
        """
        for position, rule in enumerate(self.rules):
            provider = self.providers[rule.provider]
            overridden = [
                name
                for name in ("max_tokens_limit", "context_window")
                if getattr(rule, name) is not None
            ]
            if overridden and provider.type == "passthrough":
                raise ValueError(
                    f"rule #{position + 1} ('{rule.match.value}') -> provider "
                    f"'{rule.provider}': {overridden} not supported on "
                    "passthrough; drop the override or route to an "
                    "openai-translate provider"
                )
            limits = RouteLimits.resolve(provider, rule)
            if (
                limits.context_window is not None
                and limits.max_tokens_limit is not None
                and limits.context_window
                <= minimum_context_window(limits.max_tokens_limit)
            ):
                raise ValueError(
                    f"rule #{position + 1} ('{rule.match.value}') -> provider "
                    f"'{rule.provider}': effective "
                    + _window_too_small_message(
                        limits.context_window, limits.max_tokens_limit
                    )
                )
        return self

    @model_validator(mode="after")
    def _validate_client_models(self) -> RoutingConfig:
        """Check that every advertised model id really lands on its own rule.

        Lives on ``RoutingConfig`` rather than ``RoutingRule`` because the
        answer depends on rule ORDER: resolution is first-match-wins
        (``routing/registry.py``), so an id an earlier rule also matches
        never reaches the rule that advertises it. Both failure modes are
        silent at runtime -- the client picks the row and the request lands
        on another provider, or on the default route -- so they are startup
        errors instead.

        Returns:
            The validated configuration.

        Raises:
            ValueError: an id listed by more than one rule, an id its own
                rule's match does not accept, or an id captured by an
                earlier rule.
        """
        owner_of: dict[str, int] = {}
        for position, rule in enumerate(self.rules):
            for model in advertised_model_ids(rule):
                if model in owner_of:
                    raise ValueError(
                        f"model id '{model}' is listed by rule "
                        f"#{owner_of[model] + 1} and rule #{position + 1}; a "
                        "model id belongs to exactly one rule"
                    )
                owner_of[model] = position
                if not match_model(rule.match, model):
                    raise ValueError(
                        f"rule #{position + 1} ({rule.match.type} "
                        f"'{rule.match.value}') offers model id "
                        f"'{model}', which its own match does not accept; the "
                        "client would be offered a model this rule never "
                        "receives"
                    )
                shadow = next(
                    (
                        earlier
                        for earlier in range(position)
                        if match_model(self.rules[earlier].match, model)
                    ),
                    None,
                )
                if shadow is not None:
                    raise ValueError(
                        f"model id '{model}' of rule "
                        f"#{position + 1} is captured by the earlier rule "
                        f"#{shadow + 1} ({self.rules[shadow].match.type} "
                        f"'{self.rules[shadow].match.value}'); first match "
                        f"wins, so the request never reaches rule "
                        f"#{position + 1}"
                    )
        return self
