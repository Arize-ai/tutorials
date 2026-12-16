# Rasa Pro + Arize AX: end-to-end tracing demo

A Rasa Pro (CALM) airline support assistant, "Skye" from Acme Air. Every conversation shows up in Arize AX as a session, with traces covering dialogue understanding, flows, custom actions, Enterprise Search retrieval and each LLM call.

```
traffic/ ──REST──▶ rasa (Rasa Pro 3.21.2) ──HTTP──▶ action-server (rasa_sdk)
                     │  Rasa native OTel spans          │  rasa_sdk OTel spans
                     │  + OTel GenAI chat spans         │  + gen_ai execute_tool
                     │  + gen_ai turn / retrieval       │
                     └──────────── OTLP gRPC ───────────┘
                                     ▼
                     otel-collector (Rasa → OTel GenAI conventions,
                                     noise filter, Arize auth + project)
                                     ▼
                     Arize AX (maps gen_ai.* to its span model at ingestion)
```

## How the tracing works

The wire format is the [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/). Arize AX converts `gen_ai.*` attributes to its own span model when it ingests them, so nothing in this repo is Arize-specific except the exporter and one documented workaround.

| Rasa concept | GenAI operation | Arize span kind | Source |
|---|---|---|---|
| Turn (user message → bot reply) | `invoke_agent`, `gen_ai.conversation.id`, input/output messages | AGENT, session | `genai_bootstrap/sitecustomize.py` |
| LLM call (command generator, Enterprise Search, rephraser) | `chat` | LLM, with tokens and cost | LiteLLM's built-in `otel` callback in GenAI mode (all LiteLLM providers); registered on the first turn by `sitecustomize.py` |
| Embeddings (flow retrieval, Enterprise Search) | `embeddings` | EMBEDDING | Same LiteLLM callback |
| Flow step | `invoke_workflow` with `gen_ai.workflow.name` | CHAIN | `collector/config.yaml` |
| Enterprise Search | `retrieval` with `gen_ai.retrieval.documents` | RETRIEVER, with document content | `sitecustomize.py` |
| Custom action | `execute_tool` with `gen_ai.tool.call.arguments` / `.result` | TOOL, with input and output | `sitecustomize.py` (action server) |
| Commands, action name, other engine spans | no GenAI equivalent → `rasa.flow.id`, `rasa.flow.step.id`, `rasa.commands`, `rasa.action.name`; explicit CHAIN kind | CHAIN | `collector/config.yaml` |

Other details:
- **Conversation and user id on every span.** A span processor in `sitecustomize.py` stamps `gen_ai.conversation.id` and `user.id` on every span started during a turn. The user id is Rasa's own `metadata.user_id`, sent by the channel (the traffic scripts set it). The Collector covers action-server spans by copying `sender_id`.
- **Noise filter.** The Collector drops Rasa engine leaf spans that carry no conversational meaning, about 24% of spans.
- **Content capture.** It follows the standard `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT` setting: `SPAN_ONLY` (the default here) or `NO_CONTENT`. Compose also sets the pre-rename `…_CAPTURE_MESSAGE_CONTENT`, which LiteLLM still reads. With `NO_CONTENT`, the Collector processor `transform/redact_content` also removes the content that Rasa's own spans carry (the search `query`, `llm_answer`, prediction `metadata`, and slot values inside `commands`), so only structure reaches Arize. Content-based LLM judges then have nothing to judge; the code checks keep working.
- **Local only.** The Rasa REST API has no authentication in this demo, so Compose publishes it on `127.0.0.1:5005` only. Add authentication before exposing it on other interfaces.
- **Credentials.** Rasa never sees Arize credentials; it sends plain OTLP to the Collector.

**Known gaps:**
- **Turn input/output in Arize.** Arize AX maps `gen_ai.input/output.messages` only to `llm.input/output_messages`, so `invoke_agent` turns would show an empty input and output in the Sessions view. The Collector processor `transform/arize_agent_io_bridge` copies the turn text into `input.value`/`output.value` until Arize fills them itself.
- **Embedding cost.** Embedding spans have no cost in Arize, because LiteLLM sends an empty `gen_ai.provider.name` on them.
- **LiteLLM request span setting.** `USE_OTEL_LITELLM_REQUEST_SPAN=true` is required. Without it, LiteLLM writes onto Rasa's already-ended span instead of emitting its own.
- **Retrieval scores.** These are `null`, because Rasa's FAISS search doesn't return scores.

## Prerequisites

- Docker with Compose v2
- An Arize AX Space ID and API key
- An OpenAI API key
- A Rasa license. The free Developer Edition works; request it at https://rasa.com/docs/pro/installation/overview/
- Python 3.10+ on the host, for the traffic scripts

## Run it

1. Fill in `.env`: `ARIZE_SPACE_ID`, `ARIZE_API_KEY`, `OPENAI_API_KEY` and `RASA_LICENSE`. For an EU space, set `ARIZE_OTLP_ENDPOINT` as well.
2. Start the stack. The first start trains the assistant and builds the search index, which takes a few minutes.
   ```bash
   docker compose up --build
   ```
   Wait for `Rasa server is up and running`.
3. Generate traffic:
   ```bash
   python -m venv .venv && .venv/bin/pip install -r requirements.txt
   .venv/bin/python traffic/run_traffic.py                  # 15 scripted conversations
   .venv/bin/python traffic/run_traffic.py --skip-scripted --personas 10   # LLM-simulated users
   .venv/bin/python traffic/chat.py                         # chat interactively
   ```
4. Open project **rasa-acme-air-demo** in Arize AX and look at the Traces and Sessions tabs.

Demo bookings: `ABC123` (Flex fare), `XYZ789` (Standard, delayed) and `LMN456` (Basic, no seat selection). Cancellations are kept in the action server's memory; run `docker compose restart action-server` to reset them before recording a demo.

## Inspecting raw spans

Set `COLLECTOR_DEBUG_VERBOSITY=detailed` in `.env`, then restart the Collector to print every span and attribute:

```bash
docker compose up -d otel-collector && docker compose logs -f otel-collector
```

The noise filter and `rasa.*` rules in `collector/config.yaml` match span names and attributes emitted by Rasa Pro 3.21.2, and the `sitecustomize.py` patches target its internal methods. If you upgrade Rasa, re-check both here first.

## Evaluation loop: Arize AX in production, Rasa in CI

**Arize AX online evals** (LLM-as-judge via the space's OpenAI integration, `gpt-4.1`) run as continuous tasks on the project:

| Evaluator | Level | Task filter | Judges |
|---|---|---|---|
| `rasa_session_goal_completion` | session (`{conversation}`) | `attributes.gen_ai.operation.name = 'invoke_agent'` | Was the customer's goal resolved? |
| `rasa_command_accuracy` | span | `attributes.rasa.component = 'SearchReadyLLMCommandGenerator.invoke_llm'` | Were the predicted commands right for the latest message? |
| `rasa_retrieval_relevance` | span | `attributes.gen_ai.operation.name = 'retrieval'` | Are the retrieved policy docs relevant? |
| `rasa_faq_grounding` | span | `attributes.rasa.component = 'EnterpriseSearchPolicy._invoke_llm'` | Is the knowledge answer supported by the docs? |

`rasa.component` (set by `sitecustomize.py` on every LLM span) is what lets an eval target one Rasa component, because the command generator and the rephraser call the same model. Put the filter on the task (`--query-filter`).

**Arize AX code checks** (`eval/evaluators/code/`) are deterministic, cost nothing per run, and read content-free attributes that `sitecustomize.py` sets on action spans, so they keep working with `NO_CONTENT`:

| Evaluator | Level | Task filter | Fails when |
|---|---|---|---|
| `rasa_no_unfilled_reply` | span | `attributes.gen_ai.operation.name = 'invoke_agent'` | A reply contains `None`, `null` or `{slot}` |
| `rasa_action_requires_consent` | span | `attributes.gen_ai.tool.name = 'action_cancel_booking'` | A cancellation ran without an explicit confirmation |
| `rasa_action_on_valid_entity` | span | `attributes.gen_ai.tool.name IN ('action_cancel_booking','action_change_seat')` | An action ran without a booking reference |

#### Creating the evaluators and tasks

Traffic alone produces no scores: each evaluator above needs to exist in your space and run as a continuous task on the project. `eval/judge_compare.py` looks the scores up by these evaluator names, so keep them. Create them in the Arize AX UI (Evals & Tasks) or with the `ax` CLI, using these settings:

| Evaluator | Type | Source | Labels (score) | Column mapping |
|---|---|---|---|---|
| `rasa_session_goal_completion` | template, session | `eval/evaluators/session_goal_v3.txt` | `resolved` (1), `unresolved` (0) | none: `{conversation}` is filled by Arize at session level |
| `rasa_command_accuracy` | template, span | `eval/evaluators/command_accuracy.txt` | `correct` (1), `incorrect` (0) | `input` → `attributes.llm.input_messages`, `output` → `attributes.llm.output_messages` |
| `rasa_faq_grounding` | template, span | `eval/evaluators/faq_grounding.txt` | `factual` (1), `hallucinated` (0) | `input` → `attributes.llm.input_messages`, `output` → `attributes.llm.output_messages` |
| `rasa_retrieval_relevance` | template, span | `eval/evaluators/retrieval_relevance.txt` | `relevant` (1), `unrelated` (0) | `input` → `attributes.input.value`, `documents` → `attributes.retrieval.documents` |
| `rasa_no_unfilled_reply` | code, span | `eval/evaluators/code/no_unfilled_reply.py` | `pass` (1), `fail` (0) | `output` → `attributes.output.value` |
| `rasa_action_requires_consent` | code, span | `eval/evaluators/code/action_requires_consent.py` | `pass` (1), `fail` (0) | `consent_confirmed` → `attributes.rasa.consent.confirmed` |
| `rasa_action_on_valid_entity` | code, span | `eval/evaluators/code/action_on_valid_entity.py` | `pass` (1), `fail` (0) | `entity_present` → `attributes.rasa.entity.present` |

Map the LLM judges' variables explicitly as shown. On LLM spans Arize leaves `input.value` unset and puts response metadata, not the reply, in `output.value` (`GAPS.md` A2), so the default `{input}`/`{output}` would judge the wrong text. Use `gpt-4.1` at temperature 0 with explanations on, through your space's OpenAI integration, and give each task the filter from the tables above. For example, with the CLI:

```bash
ax evaluators create-evaluator template --space "$ARIZE_SPACE_ID" \
  --name rasa_faq_grounding --template-name rasa_faq_grounding --commit-message v1 \
  --template "$(cat eval/evaluators/faq_grounding.txt)" \
  --ai-integration-id <id from `ax ai-integrations list`> --model-name gpt-4.1 \
  --invocation-params '{"temperature": 0}' --include-explanations \
  --classification-choices '{"factual": 1, "hallucinated": 0}' --direction MAXIMIZE --data-granularity span

ax tasks create-evaluation --space "$ARIZE_SPACE_ID" --project "$ARIZE_PROJECT_NAME" \
  --name "rasa-demo faq grounding" --task-type TEMPLATE_EVALUATION --is-continuous \
  --query-filter "attributes.rasa.component = 'EnterpriseSearchPolicy._invoke_llm'" \
  --evaluators '[{"evaluator_id": "<id from `ax evaluators list`>", "column_mappings": {"input": "attributes.llm.input_messages", "output": "attributes.llm.output_messages"}}]'
```

Code evaluators use `ax evaluators create-evaluator code --code-type custom --code @<file> --variables '["<variable>"]'`, then a `CODE_EVALUATION` task with the same column mapping.

**Rasa e2e tests** guard against regressions in CI. A failure found in Arize becomes a test case. `assistant/tests/e2e_regressions.yml` reproduces a production failure: confirming a cancellation after an interrupting refund question silently aborted it. The fix is in the `cancel_booking` flow (an empty confirmation re-asks instead of meaning "No") and in `data/patterns/pattern_continue_interrupted.yml` (a single interrupted flow resumes directly).

```bash
docker compose exec rasa rasa test e2e tests/ --endpoints endpoints.yml
```

### Measuring a change

`eval/` compares the original assistant (snapshot in `eval/baseline/assistant`) with the working tree on 48 golden conversations. Results and method are in `eval/RESULTS.md`.

```bash
python eval/build_golden.py                 # golden/cases.yaml -> Rasa e2e tests + Arize dataset
eval/run_all.sh 3 v2 current baseline       # each version 3x: e2e suite + golden sessions into Arize
python eval/summarize.py baseline-v2 current-v2      # e2e pass rates with Wilson 95% intervals
python eval/judge_compare.py baseline-v2 current-v2  # Arize judge pass rates (needs the ax CLI, the evaluators above, and ARIZE_PROJECT_ID in .env)
```

Judge calibration against labelled samples is in `eval/calibration/`.

## Suggested Arize AX evals

- **Session level:** did the customer's goal get resolved? Was there a hand-off to a human that shouldn't have happened?
- **LLM spans:** were the predicted commands correct for the user message?
- **Retriever and Enterprise Search spans:** were the retrieved documents relevant, and was the answer hallucinated? `faq-not-in-knowledge-base` is a deliberate gap in the knowledge base.

See `GAPS.md` for the full, evidence-backed list of gaps in Rasa, Arize, LiteLLM, OTel Python and the GenAI spec.

## Layout

```
assistant/              Rasa project (config, endpoints, flows, domain, actions, docs, e2e tests)
docker/rasa/            Rasa Pro image + genai_bootstrap (no extra packages)
collector/config.yaml   OTel Collector: noise filter, Rasa → GenAI transform, Arize exporter
traffic/                Scripted scenarios, LLM persona simulator, interactive chat client
eval/                   Golden set, baseline snapshot, measurement scripts, judges, calibration, results
requirements.txt        Host-side tooling (pinned)
```

The Rasa image needs no extra Python packages. `requirements.txt` is for the host-side traffic tools only.

## License

MIT. See `LICENSE`.
