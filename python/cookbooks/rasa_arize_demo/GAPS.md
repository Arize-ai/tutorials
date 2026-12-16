# GenAI tracing gaps: Rasa Pro → OTel GenAI conventions → Arize AX

Analysis from building this demo, as of 2026-10-30. Versions checked: Rasa Pro 3.21.2 (with rasa-sdk 3.21.2), LiteLLM 1.101.6, `opentelemetry-instrumentation-openai-v2` 2.4b0 and OTel Collector contrib 0.164.0.

Each item gives the evidence and, where one exists, the related public issue. Check the upstream trackers for the current status before relying on any item.

## Arize AX

Arize AX converts OTel GenAI attributes to its OpenInference span model on ingestion. Explicit OpenInference attributes on a span always take precedence. The official mapping, including what is not covered, is at https://arize.com/docs/ax/concepts/otel-openinference/span-kinds#genai-semantic-convention-mapping.

| # | Gap | Evidence |
|---|---|---|
| A1 | `invoke_agent` / `invoke_workflow` spans get no `input.value` / `output.value`. `gen_ai.input/output.messages` map only to `llm.input/output_messages`. | The docs list `input.value`/`output.value` for CHAIN, AGENT and EMBEDDING as not covered. Observed: 0/34 root turn spans had input/output, so the Sessions view showed empty turns. The demo works around it with the Collector `transform/arize_agent_io_bridge`. |
| A2 | On LLM spans, `output.value` holds the response metadata (`{"id","model"}`) and `input.value` is unset, so evals that use `{output}` see metadata instead of the reply text. | Documented behavior: see the "LLM Response" table in the docs. Observed on 47/47 chat spans. |
| A3 | Retrieval document `content` / `metadata` are Arize extensions. The spec schema defines only `id` / `score`, both optional. A spec-only emitter sends no document text, so RAG evals have nothing to judge. | Described in the docs. Spec: `semantic-conventions-genai/model/gen-ai/gen-ai-retrieval-documents.json`. |
| A4 | `gen_ai.agent.name` is not mapped to `agent.name`. | Docs: `agent.name` is listed as "not produced". |
| A5 | `user.id` is not mapped. There is no `gen_ai.user.id` in the spec; adding it is tracked in semantic-conventions-genai #552. | Docs: `user.id` is listed as "not produced". |
| A6 | `llm.prompt_template.*` is not produced, so Prompt Playground can't replay templated prompts from GenAI-only emitters. | Docs: listed as "not produced". Depends on the spec gaining a template attribute. |

Not a gap: cost. `llm.cost.*` is computed from tokens and provider (observed on 47/47 LLM spans). It only works if `gen_ai.provider.name` matches the provider table in the docs.

**Phoenix** (open source, `Arize-ai/phoenix`, `src/phoenix/trace/gen_ai/conversion.py`): Phoenix shares A1, A2 and A4. It also doesn't yet map tool arguments to `input.value` or `invoke_workflow` to CHAIN, both of which Arize AX does. General GenAI support is tracked in Arize-ai/phoenix#10622.

## Rasa Pro

Observed in Rasa Pro 3.21.2.

| # | Gap | Where |
|---|---|---|
| R1 | No native GenAI conventions in the runtime: `gen_ai.*` appears only under `rasa/builder/`. | `rasa/tracing/` |
| R2 | The OTLP exporter is gRPC only and has no `headers` setting, so it can't authenticate to a hosted backend directly. | `rasa/tracing/backend_tracing_config.py` |
| R3 | FAISS search doesn't return the similarity scores it computes, so retrieval scores are null. | `rasa/core/information_retrieval/faiss.py` |
| R4 | The turn span has no user text or bot reply. | `rasa/tracing/instrumentation/attribute_extractors.py` |
| R5 | The retrieval span has only `query` and `document_metadata`, no content. | `rasa/tracing/instrumentation/instrumentation.py` |
| R6 | The Langfuse integration overwrites `litellm.success_callback`, which blocks other LiteLLM callbacks. | `rasa/tracing/langfuse_config.py` |
| R7 | No standard content-capture switch (only `RASA_VOICE_CAPTURE_CONTENT`). | — |
| R8 | No tracing verbosity setting: about 87 spans per turn, roughly 24% of them empty engine leaf spans. | `rasa/tracing/constants.py` |
| R9 | `rasa run actions` requires a license; `python -m rasa_sdk` does not. | Observed |

## LiteLLM (`BerriAI/litellm`)

| # | Gap | Evidence |
|---|---|---|
| L1 | OpenAI embeddings call `client.post("/embeddings")` and bypass `embeddings.create`, so SDK-level GenAI instrumentation misses them. | `llms/openai/openai.py` (1.101.6); still present in 1.106.6. |
| L2 | GenAI conventions are opt-in (`OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental`). Setting the capture value to `true` maps to EVENT_ONLY, which drops content from spans. LiteLLM reads only the pre-rename env name `…_CAPTURE_MESSAGE_CONTENT`. | `integrations/opentelemetry.py`. Related: #37906, #45796, #41422 (merged: #27418). |
| L3 | In SDK mode with an active app span, the `otel` callback emits no chat/embeddings span of its own. It writes its attributes onto the app's parent span after that span has ended (the SDK warns "Setting attribute on ended span"), unless `USE_OTEL_LITELLM_REQUEST_SPAN=true` is set. | `_handle_success()` in `integrations/opentelemetry.py` (1.101.6). Reproduced with a Rasa-style parent span. |
| L4 | `embeddings` spans carry an empty `gen_ai.provider.name`, so no provider or cost can be derived (observed 0/7 with cost; chat spans had 47/47). | Observed in the Collector debug exporter and in Arize AX. |

## OTel Python (`opentelemetry-python-genai` / `-contrib`)

| # | Gap | Status |
|---|---|---|
| O1 | (The demo no longer uses this package; LLM spans now come from LiteLLM.) `openai-v2` 2.4b0 fails to import with `util-genai` ≥ 1.2b0 (`util.genai.instruments` was removed). `openai-v2` is in security-only maintenance; the replacement is `opentelemetry-instrumentation-genai-openai`. | Reported: opentelemetry-python-genai#997; contrib PRs #5260, #5261, #5262. |

## OTel GenAI spec (`open-telemetry/semantic-conventions-genai`; everything is Development status)

| # | Gap | Status |
|---|---|---|
| S1 | No conventions for dialogue concepts (flows, slots, commands). | Nothing proposed yet. Nearest: #302, #356, #35, #188 (step convention). A natural fit would build on `invoke_workflow` and `gen_ai.workflow.name`. |
| S2 | `user.id` / `session.id` on GenAI spans | #552, #51 open |
| S3 | The content-capture env var was renamed to `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT`. The old `…_CAPTURE_MESSAGE_CONTENT` is still read by some packages. | Spec `docs/gen-ai/gen-ai-spans.md` |
