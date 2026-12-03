"""Dograh's agent model adapter; MPS owns inference and provider routing."""

import asyncio
import json

import httpx
from fastapi import HTTPException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, convert_to_openai_messages
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

from api.constants import DEPLOYMENT_MODE
from api.errors.failure import (
    ErrorSource,
    classify_exception,
    extract_http_status,
    log_failure,
)
from api.errors.mps import MPSUnavailableError
from api.services.mps_service_key_client import mps_service_key_client

from .errors import BuilderModelError
from .tracing import builder_trace_metadata

BUILDER_USAGE_CONTEXT = "workflow_builder"  # builder may use the org chat provider


def builder_requires_dograh_message() -> str:
    if DEPLOYMENT_MODE == "oss":
        return (
            "Agent builder runs on Dograh models. Connect your Dograh account "
            "on the Models page to use it."
        )
    return (
        "Agent builder runs on Dograh models. Add a Dograh connection on the "
        "Models page to use it."
    )


# Providers the builder can call with the OpenAI chat-completions shape.
# Google AI Studio exposes that shape; other providers already speak it.
_PROVIDER_CHAT_BASES = {
    "google": "https://generativelanguage.googleapis.com/v1beta/openai",
    "openai": "https://api.openai.com/v1",
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}


def _provider_api_key(llm) -> str | None:
    key = getattr(llm, "api_key", None)
    if isinstance(key, str) and key.strip():
        return key.strip()
    return None


def _provider_chat_base(llm) -> str | None:
    configured = getattr(llm, "base_url", None)
    if isinstance(configured, str) and configured.strip():
        return configured.rstrip("/")
    return _PROVIDER_CHAT_BASES.get(getattr(llm, "provider", None))


async def organization_provider_target(organization_id: int) -> dict | None:
    """The organization's own chat model, when it can run the builder."""
    from api.services.configuration.ai_model_configuration import (
        get_resolved_ai_model_configuration,
    )

    resolved = await get_resolved_ai_model_configuration(organization_id=organization_id)
    llm = resolved.effective.llm
    if llm is None or getattr(llm, "provider", None) == "dograh":
        return None
    api_key = _provider_api_key(llm)
    base_url = _provider_chat_base(llm)
    model = getattr(llm, "model", None)
    if not api_key or not base_url or not isinstance(model, str) or not model.strip():
        return None
    return {"api_key": api_key, "base_url": base_url, "model": model.strip()}


async def builder_service_key(organization_id: int) -> str:
    """The Dograh key the builder runs on, or a marker that the org provider will.

    A connected Dograh account still owns builder inference. Otherwise the
    organization's configured chat provider is used, so a self-hosted install
    can build agents without Dograh's hosted model service.
    """
    service_key = await mps_service_key_client.find_runtime_service_key(organization_id)
    if service_key and service_key.strip():
        return service_key.strip()
    target = await organization_provider_target(organization_id)
    if target:
        return ""
    raise HTTPException(
        400,
        "No organization chat provider is available for the agent builder. "
        + builder_requires_dograh_message(),
    )


async def _provider_completion(target: dict, **kwargs) -> dict:
    body = {
        "model": target["model"],
        "messages": kwargs["messages"],
        "max_tokens": kwargs["max_tokens"],
    }
    if kwargs.get("tools"):
        body["tools"] = kwargs["tools"]
    if kwargs.get("tool_choice"):
        body["tool_choice"] = kwargs["tool_choice"]
    async with httpx.AsyncClient(timeout=180) as client:
        response = await client.post(
            f"{target['base_url']}/chat/completions",
            json=body,
            headers={
                "Authorization": f"Bearer {target['api_key']}",
                "Content-Type": "application/json",
            },
        )
    if response.status_code >= 400:
        raise httpx.HTTPStatusError(
            f"Provider chat completion failed: {response.status_code}",
            request=response.request,
            response=response,
        )
    return response.json()


async def _completion_with_retry(**kwargs):
    # Only inference is retried here; tool mutations have separate durable receipts.
    for attempt in range(3):
        try:
            return await mps_service_key_client.create_agent_builder_completion(
                **kwargs
            )
        except (httpx.HTTPError, MPSUnavailableError) as exc:
            status = extract_http_status(exc)
            transient = isinstance(exc, httpx.TransportError) or status in {
                408,
                429,
                500,
                502,
                503,
                504,
            }
            if not transient or attempt == 2:
                raise
            await asyncio.sleep(0.5 * (2**attempt))


class BuilderChatModel(BaseChatModel):
    # A tracing label. MPS's Agent Builder endpoint owns model selection.
    model_name: str = BUILDER_USAGE_CONTEXT
    max_output_tokens: int = 32000
    organization_id: int
    user_id: str

    @property
    def _llm_type(self) -> str:
        return "dograh_builder"

    def _get_ls_params(self, **kwargs):
        return {**super()._get_ls_params(**kwargs), "ls_provider": "dograh_builder"}

    def bind_tools(self, tools, **kwargs):
        return self.bind(
            tools=[convert_to_openai_tool(tool) for tool in tools], **kwargs
        )

    def _generate(self, *args, **kwargs):
        raise NotImplementedError("The builder uses async model calls")

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        # Resolve on inference, so configuration changes apply to resumed sessions
        # and credentials never enter the model's serialized fields/checkpoints.
        service_key = await mps_service_key_client.find_runtime_service_key(
            self.organization_id
        )
        provider_target = None
        if not service_key or not service_key.strip():
            provider_target = await organization_provider_target(self.organization_id)
            if provider_target is None:
                raise HTTPException(400, builder_requires_dograh_message())
        wire = convert_to_openai_messages(messages)
        for original, converted in zip(messages, wire):
            if original.type == "ai":
                # Preserve provider reasoning/tool metadata across tool turns.
                converted.update(original.additional_kwargs.get("mps_message", {}))
        try:
            # Reasoning models count reasoning tokens against this budget, so a
            # small cap truncates tool-call JSON. Leave room for a full workflow.
            call = dict(
                messages=wire,
                max_tokens=self.max_output_tokens,
                tools=kwargs.get("tools"),
                tool_choice=kwargs.get("tool_choice"),
            )
            if provider_target is not None:
                response = await _provider_completion(provider_target, **call)
            else:
                response = await _completion_with_retry(
                    service_key=service_key.strip(),
                    metadata={
                        **builder_trace_metadata(),
                        "usage_context": BUILDER_USAGE_CONTEXT,
                        **(
                            {"builder_stage": kwargs["authoring_stage"]}
                            if kwargs.get("authoring_stage")
                            else {}
                        ),
                        # Identifiers for tracing only, never authorization.
                        "source": BUILDER_USAGE_CONTEXT,
                        "dograh_organization_id": str(self.organization_id),
                        "dograh_user_id": self.user_id,
                    },
                    **call,
                )
        except (httpx.HTTPError, MPSUnavailableError) as exc:
            failure = classify_exception(exc, source=ErrorSource.LLM, provider="dograh")
            log_failure(
                failure,
                organization_id=self.organization_id,
                operation="workflow_builder.create_agent_builder_completion",
                **builder_trace_metadata(),
            )
            # Keep the shared code/status, but never expose upstream response
            # bodies, which can contain prompts or provider credentials.
            public_message = None
            status = extract_http_status(exc)
            if provider_target is not None and status is not None:
                public_message = (
                    "Your model provider rejected the builder request "
                    f"(HTTP {status}). Check the provider key and model, then try again."
                )
            raise BuilderModelError(
                failure,
                upstream_status_code=status,
                public_message=public_message,
            ) from exc
        choice = response["choices"][0]
        raw = choice["message"]
        if choice.get("finish_reason") == "length":
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="",
                            additional_kwargs={
                                "builder_repair": "The response reached its output limit. No tools from that response executed. Use smaller exact edits instead of resending full source, and reissue complete tool arguments."
                            },
                        )
                    )
                ],
                llm_output={"usage": response.get("usage", {})},
            )
        calls = []
        for call in raw.get("tool_calls") or []:
            try:
                arguments = json.loads(call["function"]["arguments"])
                if not isinstance(arguments, dict):
                    raise TypeError("Tool arguments must be an object")
            except (ValueError, TypeError):
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                additional_kwargs={
                                    "builder_repair": "The previous tool arguments were not a valid JSON object. No tools from that response executed. Reissue the call with complete JSON arguments."
                                },
                            )
                        )
                    ],
                    llm_output={"usage": response.get("usage", {})},
                )
            calls.append(
                {
                    "id": call["id"],
                    "name": call["function"]["name"],
                    "args": arguments,
                    "type": "tool_call",
                }
            )
        extras = {
            k: v
            for k, v in raw.items()
            if k not in ("role", "content") and v is not None
        }
        message = AIMessage(
            content=raw.get("content") or "",
            tool_calls=calls,
            additional_kwargs={"mps_message": extras},
            response_metadata={"model_name": response.get("model", self.model_name)},
        )
        return ChatResult(
            generations=[ChatGeneration(message=message)],
            llm_output={"usage": response.get("usage", {})},
        )
