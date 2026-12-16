"""OpenTelemetry GenAI semantic-convention bootstrap for Rasa and the Rasa action server.

Loaded at interpreter start through PYTHONPATH. LLM and embedding spans come from
LiteLLM's built-in OpenTelemetry callback in GenAI semconv mode, which covers every
LiteLLM provider. This module adds the gen_ai.* attributes Rasa's own spans lack: the
turn (invoke_agent), Enterprise Search results (retrieval) and custom actions
(execute_tool), plus the conversation and user ids on every span of a turn.

Each patch is applied when its module is first imported, which is before Rasa and
rasa_sdk wrap the same methods in their own spans. Inside a patch the current span is
therefore Rasa's span, and the attributes land on it rather than on a new span.
"""

import contextvars
import functools
import hashlib
import json
import os

import litellm
import wrapt
from opentelemetry import trace
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider

CONVERSATION_ID = "gen_ai.conversation.id"
USER_ID = "user.id"
RASA_COMPONENT = "rasa.component"
# OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT is the current spec name; the older
# ..._CAPTURE_MESSAGE_CONTENT is still the one LiteLLM reads.
CAPTURE_CONTENT = (
    os.getenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT")
    or os.getenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "")
).upper() in {
    "TRUE",
    "SPAN_ONLY",
    "SPAN_AND_EVENT",
}

# Slots Rasa adds to every assistant; they say nothing about a custom action's inputs.
RASA_BUILTIN_SLOTS = {
    "consecutive_silence_timeouts",
    "flow_hashes",
    "knowledge_base_last_object",
    "knowledge_base_last_object_type",
    "knowledge_base_listed_objects",
    "language",
    "max_clarification_options",
    "mocked_datetime",
    "requested_slot",
    "session_started_metadata",
    "silence_timeout",
}

# Actions that change customer data and must only run after explicit confirmation.
ACTIONS_REQUIRING_CONSENT = {"action_cancel_booking": "confirm_cancellation"}

_turn_ids = contextvars.ContextVar("gen_ai_turn_ids", default=None)
_tracing_ready = False


class _TurnIdsProcessor(SpanProcessor):
    """Stamps the current turn's conversation and user ids on every span started during the turn.

    LiteLLM spans also get `rasa.component`, the Rasa span that issued the call, because
    several components (command generator, rephraser) call the same model and evals need
    to target one of them.
    """

    def on_start(self, span, parent_context=None):
        existing = span.attributes or {}
        for key, value in (_turn_ids.get() or {}).items():
            if value and key not in existing:
                span.set_attribute(key, value)
        if span.name.startswith(("chat ", "embeddings ")):
            parent_name = getattr(trace.get_current_span(parent_context), "name", None)
            if parent_name:
                span.set_attribute(RASA_COMPONENT, parent_name)


def _ensure_tracing_ready():
    """Runs on the first turn, once Rasa has installed its tracer provider globally.

    LiteLLM's callback reuses an existing global SDK provider and only attaches its own
    exporter to a provider it creates, so registering it now keeps LLM spans on Rasa's
    exporter and in the turn's trace.
    """
    global _tracing_ready
    provider = trace.get_tracer_provider()
    if _tracing_ready or not isinstance(provider, TracerProvider):
        return
    provider.add_span_processor(_TurnIdsProcessor())
    if "otel" not in litellm.callbacks:
        litellm.callbacks.append("otel")
    _tracing_ready = True


def _set_json(span, key, value):
    span.set_attribute(key, json.dumps(value, default=str))


def _text_message(role, text):
    return {"role": role, "parts": [{"type": "text", "content": text}]}


def _bot_texts(output_channel):
    messages = getattr(output_channel, "messages", None) or []
    return [m["text"] for m in messages if isinstance(m, dict) and m.get("text")]


@wrapt.when_imported("rasa.core.agent")
def _instrument_turn(module):
    original = module.Agent.handle_message

    @functools.wraps(original)
    async def handle_message(self, message):
        _ensure_tracing_ready()
        span = trace.get_current_span()
        user_id = (message.metadata or {}).get("user_id")
        span.set_attribute("gen_ai.operation.name", "invoke_agent")
        span.set_attribute("gen_ai.agent.name", "rasa")
        span.set_attribute(CONVERSATION_ID, message.sender_id)
        if user_id:
            span.set_attribute(USER_ID, user_id)
        if CAPTURE_CONTENT and message.text:
            _set_json(span, "gen_ai.input.messages", [_text_message("user", message.text)])

        token = _turn_ids.set({CONVERSATION_ID: message.sender_id, USER_ID: user_id})
        try:
            result = await original(self, message)
        finally:
            _turn_ids.reset(token)

        replies = _bot_texts(message.output_channel)
        if CAPTURE_CONTENT and replies:
            _set_json(span, "gen_ai.output.messages", [_text_message("assistant", "\n".join(replies))])
        return result

    module.Agent.handle_message = handle_message


@wrapt.when_imported("rasa.core.information_retrieval.faiss")
def _instrument_retrieval(module):
    original = module.FAISS_Store.search

    @functools.wraps(original)
    async def search(self, query, tracker_state, threshold=0.0):
        result = await original(self, query, tracker_state, threshold)
        span = trace.get_current_span()
        span.set_attribute("gen_ai.operation.name", "retrieval")
        if CAPTURE_CONTENT:
            span.set_attribute("gen_ai.retrieval.query.text", query)
            documents = [
                {
                    "id": (r.metadata or {}).get("source", str(index)),
                    "score": r.score,
                    "content": r.text,
                    "metadata": r.metadata,
                }
                for index, r in enumerate(result.results)
            ]
            _set_json(span, "gen_ai.retrieval.documents", documents)
        return result

    module.FAISS_Store.search = search


def _set_control_attributes(span, action_name, slots):
    """Structured, content-free facts about an action, for deterministic monitoring.

    Values are booleans or a truncated hash, so these attributes stay useful when message
    content capture is turned off.
    """
    reference = (slots.get("booking_reference") or "").strip()
    span.set_attribute("rasa.entity.present", bool(reference))
    if reference:
        span.set_attribute("rasa.entity.reference_hash", hashlib.sha256(reference.upper().encode()).hexdigest()[:12])
    consent_slot = ACTIONS_REQUIRING_CONSENT.get(action_name)
    span.set_attribute("rasa.consent.required", consent_slot is not None)
    span.set_attribute("rasa.consent.confirmed", consent_slot is not None and slots.get(consent_slot) == "Yes")


@wrapt.when_imported("rasa_sdk.executor")
def _instrument_action(module):
    original = module.ActionExecutor.run

    @functools.wraps(original)
    async def run(self, action_call, *args, **kwargs):
        span = trace.get_current_span()
        tracker = action_call.get("tracker") or {}
        span.set_attribute("gen_ai.operation.name", "execute_tool")
        span.set_attribute("gen_ai.tool.name", action_call.get("next_action") or "")
        span.set_attribute("gen_ai.tool.type", "function")
        sender_id = action_call.get("sender_id") or tracker.get("sender_id")
        if sender_id:
            span.set_attribute(CONVERSATION_ID, sender_id)
        _set_control_attributes(span, action_call.get("next_action") or "", tracker.get("slots") or {})
        if CAPTURE_CONTENT:
            slots = {
                k: v
                for k, v in (tracker.get("slots") or {}).items()
                if v is not None and k not in RASA_BUILTIN_SLOTS
            }
            _set_json(span, "gen_ai.tool.call.arguments", slots)

        result = await original(self, action_call, *args, **kwargs)

        if CAPTURE_CONTENT and result is not None:
            _set_json(
                span,
                "gen_ai.tool.call.result",
                {"events": getattr(result, "events", None), "responses": getattr(result, "responses", None)},
            )
        return result

    module.ActionExecutor.run = run
