# Next-generation narrative inference benchmark

## Project tasks

- [x] Freeze a shared inference design on the 19 November cohort and verify the OpenAI wire formats and prices against official docs.
- [x] Build the OpenAI smoke runner, strict label parser, UTC spend ledger, and offline paired report.
- [ ] Verify the dedicated Narrative Learning OpenAI project's key scope, allowed endpoints and models, billing geography and tier, actual limits, and reconciled spend. Approve the exact smoke manifest and all-in cap.
- [ ] Run the 24-call synthetic OpenAI smoke. Check endpoint compatibility, observed model, response shape, usage, invoice attribution and reason for any abort before expanding.
- [ ] Approve and run the matched 96-call cold stage across all six datasets. Design and separately approve a matched warm stage and its cache accounting.
- [ ] Confirm provider accounts, endpoints, deposits or commitments, models, regions, terms and actual limits. Build mock-tested adapters and run separately approved synthetic smokes.
- [ ] Approve the full 290-row-per-arm evaluation in budgeted blocks. Publish reviewed aggregate comparisons and preserve the reproducibility manifest locally.
- [ ] Add deterministic rule traversal as a fidelity reference. Evaluate any earlier prototype only if its source and exact rule semantics can be recovered, or implement the small frozen rule schema directly.

## What is matched

Use the immutable 19 November cohort, SHA-256
`395538405a26aa036d7e31056680187f739bf7d485910bd2a0bdc09690e0a31f`.
Its 290 held-out rows come from these historical splits.

| Dataset | Split | Held-out rows |
| --- | ---: | ---: |
| Espionage | 0 | 20 |
| Potions | 0 | 20 |
| Time-travel insurance | 0 | 20 |
| Titanic | 1 | 51 |
| Wisconsin | 1 | 66 |
| South German Credit | 1 | 113 |

The benchmark freezes the historical cohort and uses its exact obfuscated
fields. Its rules are newly fitted offline from the training
partition, with one binary rule per dataset. Select the numeric threshold
or categorical equality test maximizing training balanced accuracy. Ties
use sorted field/value order and then the frozen label order. A null follows
the default branch. Freeze one prose rendering and four labelled examples
(two per class, hash-ranked in training). The same compact JSON strings carry
the rules, examples, label order and query fields to every arm. The query
contains the complete original feature map. Row IDs, held-out labels, source
dataset names, historical predictions, and train/validation/test indicators
stay local. Stratified stage membership is selected by hash within gold class
and reuses the same rows across arms. The full evaluation uses the historical
test set as-is. Keep these experiments retrospective and limited to the
identified public benchmarks and synthetic data.

| Arm | Model | Request and output |
| --- | --- | --- |
| Luna Decisions | `gpt-6-luna` | `POST /v1/decisions`, one typed `choice` with named options and per-option probabilities |
| Luna Responses | `gpt-6-luna` | `POST /v1/responses`, reasoning effort `none`, strict JSON label enum |
| Tiny label | `gpt-4o-mini-2024-07-18` | Responses, strict JSON label enum, temperature 0 |
| Tiny rationale | `gpt-4o-mini-2024-07-18` | Same model, settings and output cap, with a one-sentence explanation field |

Luna's paired contrast measures the endpoint package, including the required
decision primitive versus the generative JSON schema and the provider's
endpoint internals. Tiny rationale versus tiny label measures the combined
effect of the rationale instruction, schema field and generated text on cost,
latency and accuracy. GPT-4o mini is a continuity control from the pilot. The
snapshot is scheduled to shut down on 14 January 2027. Select a new tiny model
explicitly and freeze both tiny arms together if it is unavailable.
[Decisions guide](https://developers.openai.com/api/docs/guides/decisions) ·
[Decisions reference](https://developers.openai.com/api/reference/resources/decisions/methods/create) ·
[Responses reference](https://developers.openai.com/api/reference/resources/responses/methods/create) ·
[GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna) ·
[GPT-4o mini](https://developers.openai.com/api/docs/models/gpt-4o-mini) ·
[Deprecations](https://developers.openai.com/api/docs/deprecations)

OpenAI's current Decisions choice response exposes a typed choice, a separate
confidence and a labelled probability distribution. The benchmark uses the
choice and the complete, validated distribution. The reference does not
document logits for this endpoint. No token log probabilities, model-written
confidence, or point masses inferred from generative labels enter the
calibration analysis.

## Stages and metrics

The cohort reader checks each dataset's selected split and rejects reused
row IDs within or across partitions and datasets. Evaluation joins attempts
by dataset, row ID and arm.

1. **Offline.** Verify the cohort hash, effective request hashes and cap.
   Exercise the same parsers, accounting and report on synthetic provider
   replies. `plan` and `mock` support `smoke`, `matched` and `full` stages.
2. **Synthetic smoke.** One row per class on each of the three synthetic
   datasets. Six rows per arm, 24 requests, one worker and at most 60 starts
   per minute. Rotate arm order by row. One fresh HTTPS connection per call.
   Luna uses explicit cache mode with no breakpoints. Record actual token
   counters independently for each arm, including GPT-4o mini's automatic
   caching. Smoke p95, accuracy and calibration are descriptive only.
3. **Matched cold and warm.** Two rows per class on each of six datasets.
   Twenty-four rows per arm, 96 cold attempts and a maximum of 96 separately
   authorized warm attempts before adding any provider-specific priming.
   Cold uses explicit no-cache where supported and records observed cache
   counters. Warm uses identical semantic inputs and repeats a marked shared
   prefix using a fixed namespace per arm and dataset. Count priming writes
   and all attempts against the warm cap. Record hits and misses separately.
   Establish prefix eligibility first, including Decisions' 1,024-token
   minimum on its reusable input. If a frozen prefix cannot qualify, report
   warm as unavailable. A longer, genuinely shared narrative/examples
   fixture would be a distinct cache experiment. Keep client connection
   policy and concurrency matched.
4. **Full.** 290 rows per arm, 1,160 requests for the four OpenAI arms per
   enabled cache stratum. Keep per-dataset class counts and report paired
   contrasts. Introduce providers on the same pre-registered matched stage
   before adding them to the full evaluation. An OpenAI matched cold stage
   has US$11.990112 of worst-case reservations at the current rates. The full
   cold plan sums to US$144.880520 of reservations before settlement.
   Use separately approved bounded blocks, reconciling actual spend before
   each block. Plan the next UTC month when the remaining cap cannot fund a
   full matched block. Retain partial outcomes and explicit denominators.

Per dataset and arm report balanced accuracy, macro F1, coverage, refusal
or abstention and failures, with planned, attempted and settled counts.
On complete attempts, missing predictions from a known failure or abstention
count as incorrect for each gold class. Incomplete or unresolved arms show
coverage and billing status without a primary result. Compute paired metric
differences and discordant correct counts on the same held-out rows. For
datasets with at least five rows of each class, use 2,000 stratified paired
bootstrap draws for exploratory 95% intervals. Report nearest-rank p50/p95 of
client elapsed time through parsing, excluding client pacing and including
transport failures where observed. Report paired cost, billed-token and
latency differences on complete arms. Report provider input, cache-read, cache-write and generated tokens,
billed tokens/request, cost/request and total. Separate observed cold, warm
and unknown cache states. Report Brier score and log loss only on rows with
genuine complete class probabilities, with scored coverage. Smoke results
have two rows per dataset and cannot establish comparative performance.

## OpenAI smoke request and accounting bounds

The runner reserves **US$2.997528** across 24 planned requests within a
US$3.00 pretax software limit. Before any live run, verify pricing,
applicable fees and taxes, project scope, and reconciled month-to-date spend.

| Arm | Calls | Maximum USD per attempt | Maximum USD for arm |
| --- | ---: | ---: | ---: |
| Luna Decisions | 6 | 0.230500 | 1.383000 |
| Luna Responses | 6 | 0.230572 | 1.383432 |
| Tiny label | 6 | 0.019258 | 0.115548 |
| Tiny rationale | 6 | 0.019258 | 0.115548 |

The runner rejects request bodies above 24,576 UTF-8 bytes. The actual smoke
maximum is 1,357 bytes. For financial reservations, use the full published
model input bounds, including any native framing, plus the 96-token output
limit for Responses. Decisions is one bounded-choice question with no
generative output requested. Its schema has no output-cap parameter and
OpenAI bills only input. Luna Standard rates per million are US$0.10 uncached,
US$0.01 cache read, US$0.125 cache write and US$0.50 Responses output. Above
272,000 input tokens the entire request uses 2× input/cache and 1.5× output
rates. The worst-case input reservation uses 922,000 × US$0.25 / 1M for each
Luna request. GPT-4o mini uses the full 128,000 context as an upper bound
at US$0.15 input and US$0.60 output per million, rounded up to the next
microusd. Settle with observed matching usage and include even billed
refusals, incomplete generations and invalid outputs.

The public Luna model limits list Build, Launch, and Grow at 5,000, 10,000
and 30,000 RPM and 2M, 10M and 180M TPM. The Decisions guide does not
publish a separate account quota. Confirm the real project limits for both
routes and record any returned rate headers. An HTTP error without
trustworthy usage, a timeout, unexpected model/tier, or other unaccounted
attempt halts, retains its full reserve, and stays visible to the report.
A live launch writes a durable reservation before each POST and never
automatically retries, resumes, or makes a second launch. A later approved
retry must get its own reservation and retain the original cost or pending
reservation until reconciled. A provider invoice or usage export is the
reconciliation authority. The application enforces a US$45 net UTC-month
guard including declared outside spend. Provider budget alerts are separate
from this application guard.
[OpenAI rate limits](https://developers.openai.com/api/docs/guides/rate-limits) ·
[OpenAI project spend controls](https://help.openai.com/en/articles/9186755-managing-projects-in-the-api-platform)

Run the offline plan and mock with an approved local cohort file:

```bash
python3 nextgen_inference_benchmark.py plan --cohort "$COHORT_FILE"
python3 nextgen_inference_benchmark.py mock --cohort "$COHORT_FILE"
```

The `plan` output includes the digest of the exact request manifest. Review
that digest before running any live requests. The CLI's `--help` lists the
required live-run inputs. Use `report` with the same cohort to inspect
settled and unresolved requests after a launch. Keep the ledger and any
billing reconciliation records private.

## Provider setup and adapter tasks

Implement each adapter over the shared evidence strings and exact allowed
labels. Prefer native enum schemas, then structured JSON mode, then an
explicit instruction to return the same JSON object as plain text. In all
cases validate the exact JSON keys and label membership locally and count
extra text, malformed responses, output limits and safety refusal separately.
Never coerce case, strip wrappers, substitute labels or treat generative
token log probabilities as normalized class probabilities. Hold routing,
tool use, transport, concurrency and output caps comparable where possible.
Record provider-specific controls that prevent a strictly matched runtime
contrast. These are documented service offerings. Account and region access,
commercial terms and invoice behavior still require verification.

| Provider | Candidate and next setup check |
| --- | --- |
| Anthropic direct | `claude-haiku-5-5` via Messages, using structured output and an enum. Confirm available thinking controls, cache and token accounting. Published standard short-prompt input/output is US$0.10/US$0.50 per million with a higher tier above 100K. [Model](https://platform.claude.com/docs/en/models/haiku-5-5/overview) · [Structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) · [Pricing](https://claude.com/pricing) |
| Google direct | `gemini-3.5-flash-lite` via Gemini Developer API, structured JSON with an enum and minimal thinking. Record any billed thought tokens. Published base input/output is US$0.30/US$2.50 per million. Confirm paid-tier and data terms. A Vertex/Agent Platform deployment is a separate host configuration. [Model](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite) · [Structured output](https://ai.google.dev/gemini-api/docs/structured-output) · [Pricing](https://ai.google.dev/gemini-api/docs/pricing) |
| Microsoft-native decision model hosted in Foundry | `Microsoft-Decision-1.1`, model version 1, Global Standard or supported Data Zone Standard. Use `/providers/microsoft/v1/systemone` on the Foundry resource, mapping shared evidence into `state` and label choices into `criteria`. Validate decision probabilities and confirm per-request usage and billing before any paid test. [Deployment and API](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision) |
| Microsoft-native generative models hosted in Foundry | `Phi-4-mini-instruct` is listed for Standard deployments and documents text output. Send the JSON-format instruction and validate locally. `MAI-DS-R1` is listed in the featured catalog as a reasoning model, and `MAI-Thinking-1` has a documented Global Standard preview deployment. Verify deployability, entitlement, exact revision and current price for the target region before choosing an MAI arm. No separate direct MAI text API availability was confirmed. Label Azure OpenAI and other third-party Foundry offerings by the underlying model owner and Foundry host. [Featured catalog](https://learn.microsoft.com/en-us/azure/machine-learning/concept-models-featured?view=azureml-api-2) · [Region availability](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/models-sold-directly-by-azure-region-availability) · [MAI-Thinking-1 deployment](https://learn.microsoft.com/azure/foundry/foundry-models/how-to/use-foundry-models-mai-thinking) |
| DeepSeek direct | `deepseek-flash` currently serves V4.1-Flash-1017. Use Chat Completions with thinking off and JSON mode. Verify model resolution and cache split. The published peak cache-read/input/output rates are US$0.006/US$0.30/US$1.20 per million. Reserve at peak rates even if the run occurs off peak. Handle blank JSON-mode output as an explicit failure. [Models and pricing](https://api-docs.deepseek.com/quick_start/pricing/) · [Chat API](https://api-docs.deepseek.com/api/create-chat-completion/) · [JSON mode](https://api-docs.deepseek.com/guides/json_mode/) |
| Kimi direct | `kimi-k3.1-pro` is a flagship. Use Chat Completions with strict JSON Schema. Thinking is always enabled. Try the documented low effort and confirm that the cap includes billed reasoning. The provider documents a minimum US$1 top-up to unlock the model. Confirm existing entitlement and current rates before authorizing any spend. [Model and schema](https://platform.kimi.ai/docs/guide/kimi-k3-1-pro-quickstart) · [Pricing](https://platform.kimi.ai/docs/pricing/chat) |
| Z.ai direct | `glm-5.3-flash` via the metered Chat Completions API, separate from the coding subscription. The model guide specifies thinking enabled. Smoke JSON output support for this model and validate locally. Verify cache accounting, thinking token billing and output cap. Listed input/output is US$0.15/US$0.50 per million. [Model](https://docs.z.ai/guides/vlm/glm-5.3-flash) · [Chat API](https://docs.z.ai/api-reference/llm/chat-completion) · [Pricing](https://docs.z.ai/guides/overview/pricing) |
