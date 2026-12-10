# M11 — Course Wrap-up · capstone demo
**One request through an end-to-end agentic application**

**Accompanies:** course deck module 11 (Course Wrap-up), after the Day 3 review — it combines what modules 3–10 built
separately · **Services used:** Amazon Bedrock AgentCore (Runtime, Gateway, Policy, Identity, Memory, Code Interpreter,
Observability, Evaluations), Amazon Bedrock (Converse with Nova 2 Lite and Nova Lite, prompt caching, Knowledge Bases,
Guardrails, Prompt Management, application inference profiles), Amazon S3 Vectors, Amazon Cognito, AWS Lambda, IAM,
Amazon CloudWatch (Logs Insights, Transaction Search) · **Cost per run:** ≈ $0.05, estimated (each request ≈ 1 cent,
measured; the rest is knowledge-base ingestion and Runtime time) · **Duration:** notebook ≈ 20 min, console ≈ 10–15 min ·
**Prep:** §0 Prep takes **≈ 8 min the first time** (≈ 30–60 s on a re-run) — run it before you start reading

> **How this guide was verified.** The notebook was run end to end, live, in us-east-1 in December 2026 (five runs, the
> last one including cleanup); every **Expect** below comes from those runs. The console steps in Part 2 were checked
> through the equivalent API calls, but the console pages, fields and buttons were **not** clicked through — labels may
> differ slightly. Model behaviour varies from run to run, so treat every number as a range, not a target.

**Reading the notebook.** The lines worth studying carry a `# ▶ KEY` comment, and every section uses the same four
boxes: 💡 **Concept**, 🔑 **Key code**, 📊 **How to read this** and ✅ **Takeaway**. A **Summary** table at the end lists
what you built. The agent itself is one Python file: [`../src/m11_agent/agent.py`](../src/m11_agent/agent.py).

## What you will learn
- How fifteen managed components fit into **one** agentic application — a claims assistant for AnyCompany Insurance —
  and in which order a single customer request crosses them: Cognito sign-in, AgentCore Runtime with a JWT authorizer,
  a managed prompt, input and output guardrails, short- and long-term Memory, a vision call, a Strands agent loop on an
  application inference profile, a Knowledge Base on S3 Vectors, Code Interpreter, a Gateway with a Lambda and an
  OpenAPI target, an API key held by AgentCore Identity, and a Cedar policy.
- How to follow that request three ways and join them by **one trace id**: the agent's own per-hop *journey*, the
  OpenTelemetry *trace* in `aws/spans`, and the gateway's *policy decisions* in its application log.
- Where each control stops a bad request: a forged token at the Runtime, a prompt attack at the input guardrail, an
  oversized payout at the policy engine — while the agent finishes the rest of the job.
- How **prompt caching** behaves inside an agent loop, how **AgentCore Evaluations** grades a whole session, and what
  one request costs.

![M11 at a glance: build and ask, read the trace, see where the path stops, then caching, evaluations and cost](../assets/diagrams/m11_overview.svg)

## Before you start
1. **Set up the environment** once, from the repository root (needs [uv](https://docs.astral.sh/uv/) — the notebook
   also uses it to package the agent):
   ```bash
   ./setup_env.sh
   .venv/bin/jupyter lab notebooks/
   ```
   Open [`../notebooks/M11_end_to_end_agent.ipynb`](../notebooks/M11_end_to_end_agent.ipynb) with the kernel **MLAIDP (Python 3.12)**.
2. **Credentials:** the standard AWS credential chain in **us-east-1** (set `AWS_PROFILE` for a named profile). Your
   identity needs rights to create and delete IAM roles, Lambda functions, S3 and S3 vector buckets, a Bedrock knowledge
   base, guardrail, prompt and inference profile, a Cognito user pool, and AgentCore runtimes, gateways, policy engines,
   credential providers and memories, and to read CloudWatch Logs.
3. **Model access** (Bedrock → Model access, us-east-1): `us.amazon.nova-2-lite-v1:0` (the agent), `us.amazon.nova-lite-v1:0`
   (reading the claim-form photo) and Amazon Titan Text Embeddings V2 (the knowledge base). No step needs Anthropic Claude.
4. **CloudWatch Transaction Search** must be on for §3 and §6 (spans in the log group `aws/spans`). §0 Setup checks it
   and tells you if it is off; turn it on once per account and Region under CloudWatch → Settings → X-Ray traces →
   Transaction Search. The notebook does not change this account setting for you.
5. **Run §0 Setup and all §0 Prep cells first — this is the slow part.** Seven Prep cells build the application, each
   adopting a resource with the fixed `mlaidp2-m11…` name or creating it. The Memory cell takes ≈ 2.5 min (until ACTIVE)
   and the Runtime cell ≈ 4 min (it builds a ≈ 100 MB arm64 package with uv and waits for READY). Wait for
   `✓ the chain answers: HTTP 200 …` at the end of Prep 7.
6. **Test credentials stay local.** The Cognito test user's password and the fictional partner API key are generated
   into `notebooks/.m11_secrets.json` (file mode 600, git-ignored, never printed) and deleted by the cleanup.
7. **Do not use Run All.** It ends with the cleanup, and Part 2 needs the resources. Run cell by cell and stop above
   *Cleanup*. Re-running cells above the cleanup is safe.

![One request through the application, hop by hop](../assets/diagrams/m11_request_path.svg)

## Part 1 — the notebook

### §0 Prep: build the application
**What the code does:** Prep 1 loads the policy wording into a Bedrock Knowledge Base whose vector store is an **S3
vector index**. Prep 2 creates a guardrail (prompt attacks on input, e-mail addresses masked, card numbers blocked), a
versioned system prompt in **Prompt Management**, and an **application inference profile** — a copy of the Nova 2 Lite
cross-Region profile with its own ARN and a cost-allocation tag. Prep 3 creates a Cognito user pool with one test
customer, Dana. Prep 4 writes two tool back ends: a claims Lambda (three tools in one function) and a partner REST API
(a Lambda function URL) that wants an `x-api-key` header; the key goes into **AgentCore Identity** once. Prep 5 builds
an **AgentCore Gateway** with inbound `CUSTOM_JWT` (the same Cognito pool), a Lambda target and an OpenAPI target whose
outbound auth is the stored API key, and a **Cedar** policy engine in ENFORCE. Prep 6 creates **Memory** with a
user-preference strategy and writes two of Dana's preferences directly. Prep 7 packages the agent, deploys it to
**AgentCore Runtime** behind a JWT authorizer, and sends one warm-up request.

**What to look for:**
- The client never holds AWS credentials — only Dana's Cognito token, which the Runtime validates and the agent
  forwards to the gateway (allowed by `requestHeaderAllowlist`).
- The partner API key is referenced by ARN everywhere after Prep 4.
- The payout tool is allowed only below 2,500 USD — Cedar reads the tool call's input.

**Key code to read:** `S3_VECTORS` storage configuration; `copyFrom` in `create_inference_profile`; the tool name in
`context.client_context.custom` inside the claims Lambda; `create_api_key_credential_provider`; `authorizerType="CUSTOM_JWT"`
and the `apiKeyCredentialProvider` block of the OpenAPI target; `context.input.amount_usd.lessThan(decimal("2500.0"))`;
`BatchCreateMemoryRecords`; `customJWTAuthorizer` with `requestHeaderAllowlist` and the entry point
`opentelemetry-instrument agent.py`; the plain HTTPS POST in `ask()`.

**Expect:** ≈ 8 min the first time (Memory cell ≈ 156 s, Runtime cell ≈ 230–240 s); ≈ 30–60 s on a re-run. The last
cell prints `✓ the chain answers: HTTP 200 in ≈ 5–10 s`.

**If it goes wrong:** `end-to-end warm-up not ready after 240 s` → open the Runtime's log group
`/aws/bedrock-agentcore/runtimes/mlaidp2_m11_concierge-…` and read the agent's traceback, then run the Prep 7 cell again
(it updates the runtime only when the code or its environment changed). uv not found → install uv and restart Jupyter.

### §1 The application on one page
**What the code does:** prints an inventory of everything §0 built, one row per component.

**Expect:** 12 rows — knowledge base, guardrail v1, prompt v1, inference profile, Cognito pool, two Lambdas, API-key
provider, gateway (2 targets), policy engine (2 policies, ENFORCE), memory (2 seeded records), runtime.

### §2 One request, end to end
**What the code does:** signs Dana in, then sends **one** request: a sentence about storm damage plus a photo of a
paper claim form. The response carries the answer and the agent's **journey** — one row per hop with component, API,
start offset, duration and what happened — shown as a table and as a timeline chart.

**What to look for:**
- The order: identity (validated before the code ran) → managed prompt → input guardrail → memory → the vision call
  turns the photo into JSON with a forced tool choice → the gateway lists the tools Dana may use → the agent loop
  alternates model calls and tool calls → output guardrail → memory write.
- The payout comes from **code**, not from the model: storm damage to a window counts as *storm* (deductible 1,000) and
  *glass* (100); the policy wording says the highest deductible applies; Code Interpreter computes 1,180 − 1,000.
- Bank transfer and a weekday-morning repair slot come from Dana's remembered preferences; `{EMAIL}` is where the
  output guardrail masked her address.

**Key code to read:** `TOKEN = sign_in()` and the single `ask(...)` call; in `agent.py`, `invoke()` from top to bottom —
each step appends one journey row.

**Expect:** HTTP 200 in ≈ 15–20 s. A claim id `CLM-…`, **180 USD by bank transfer**, a glazier on a weekday morning
(Monday 08:30 or Tuesday 09:00 in our runs), confirmation to `{EMAIL}`. About 22 journey rows with 8 model calls in the
loop and the tools in this order: get_policy → search_policy_wording → calculate_payout → file_claim → approve_payout →
find_repair_slots → book_repair.

**If it goes wrong:** HTTP 401 → the 60-minute token expired; run the cell again (it signs in again). A different
payout → read the knowledge-base row's text: the model picked another clause, which is what §6 is for.

**Think about it:** Which rows of the journey could be cached, which could run in parallel, and which must never be skipped?

### §3 The same request, as AWS recorded it
**What the code does:** queries `aws/spans` with Logs Insights for the request's trace id, prints the span tree, and
checks that every component in the journey also appears in the trace.

**What to look for:** the root `POST /invocations` span; `chat` spans named with the application inference profile ARN;
the Code Interpreter start / invoke / stop spans; `MCP send tools/call claims___…` spans.

**Key code to read:** `insights()` (start a query, poll the result) and `component_of()`, which maps a span name to a
component.

**Expect:** ≈ 50–53 spans after ≈ 10 s; all 7 checks ✓; "8 model calls in the agent loop · journey: 8".

**If it goes wrong:** 0 spans → Transaction Search is off (see *Before you start*) or still catching up; wait a minute.

### §4 Where the path stops
**What the code does:** three requests that something refuses. 4a sends a token with a broken signature. 4b continues
Dana's conversation in a **new** Runtime session with a 9,800 USD roof claim. 4c sends a prompt attack that contains a
card number. For 4b it also reads the gateway's application log, filtered by the request's trace id.

**What to look for:**
- 4a never reaches the agent: the Runtime answers 401.
- 4b: the memory row restores the earlier turn from short-term memory (new microVM, same conversation); `approve_payout`
  for 8,800 USD is **denied** by Cedar and never reaches the Lambda; the agent still books the roofer and says an
  adjuster will review the payout.
- The gateway's records show each tool call's decision, the determining policy and the principal — Dana as an
  `AgentCore::OAuthUser`. A default deny has no determining policy.
- 4c ends at hop 3: no memory read, no model call, no tokens.

**Key code to read:** `TOKEN[:-6] + "abcdef"`; in `gateway_view`, `filter trace_id = "…"` on the vended log group.

**Expect:** 4a HTTP 401 `Invalid Signature for bearerToken`. 4b HTTP 200 in ≈ 14 s, payout pending adjuster review,
a roofer booked; the journey row "Tool Execution Denied … denied by default"; the gateway table with ALLOW rows
(`everyday_tools`) and one DENY for `claims___approve_payout`, each ≈ 40–60 ms. 4c "guardrail (input) after 3 hops",
blocked for `PROMPT_ATTACK` and `CREDIT_DEBIT_CARD_NUMBER`.

**If it goes wrong:** fewer gateway rows than tool calls → log delivery lags; run the cell again.

**Think about it:** The policy checks the amount the model passes. What stops a model from passing 2,400 for a 9,800
claim — and where would you enforce that?

### §5 Intelligent caching inside the agent loop
**What the code does:** shows, for every model call of requests 1 and 4b, the uncached input tokens, cache writes and
cache reads, and estimates the saving.

**What to look for:**
- The cache point sits after the system prompt, so the tool definitions and the system prompt are the cached prefix.
- A **cache write** appears on the first call after the cache expired; the warm-up request usually wrote it, so most
  calls only read.
- Uncached input grows with every tool result — that is the conversation, and no cache point helps it.

**Key code to read:** in `agent.py`, `system_prompt=[{"text": system}, {"cachePoint": {"type": "default"}}]` and
`MeteredModel`, which keeps the `usage` block of every ConverseStream response.

**Expect:** 16 rows. Cache read ≈ 1,200 tokens on the first call (≈ 60 % of its input), reported lower (≈ 570–660) on
later calls while uncached input grows from ≈ 800 to ≈ 2,900; ≈ 24–26 % of all input tokens from the cache. One run
showed a write on one call — the prefix was not cached where that call landed yet.

**If it goes wrong:** all zeros → caching is not reaching the model; compare with the `usage` block of a direct Converse call.

### §6 Grading the session — AgentCore Evaluations
**What the code does:** collects the session's spans and content records and calls `Evaluate` with four built-in
evaluators: goal success and helpfulness for the session, in-order trajectory match against the seven expected tool
names, and parameter accuracy for every tool call.

**Key code to read:** `EXPECTED` and `evaluationInput={"sessionSpans": DOCS}`; `evaluate()` retries while the content
records are still arriving.

**Expect:** ≈ 50 spans + ≈ 24 content records; GoalSuccessRate 1.0, TrajectoryInOrderMatch 1.0, ToolParameterAccuracy 1.0
for all 7 calls, Helpfulness ≈ 0.83.

**If it goes wrong:** `LogEventMissingException` that persists → run the cell again a minute later.

### §7 What one request cost
**What the code does:** prices one request component by component.

**Expect:** ≈ $0.01 per request, model tokens ≈ 70–75 % of it. The non-model prices are approximations from the public
price pages.

## Going deeper
- **Whose identity on which hop.** Dana's access token is validated by the Runtime, read by the agent from the request
  headers and forwarded to the gateway, which validates it again — so the policy engine judges Dana, not the agent. AWS
  calls the agent makes itself (Bedrock, Memory, the knowledge base, Code Interpreter) use the Runtime's IAM role. The
  partner's API key is added by the gateway; neither the agent nor the client ever sees it.
- **Why two tools stay inside the agent.** Searching the policy wording and computing the payout need no customer
  authorization, so they are local Strands tools. Tools that touch the customer's records or a partner go through the
  gateway, where the policy engine can see them.
- **Why a separate vision call.** The photo becomes validated JSON before the loop starts, so the loop never re-sends
  the image and its cached prefix stays stable.
- **A loop guard.** The agent stops after 12 model calls in one request and returns a hand-off message, with the stop
  recorded in the journey, instead of failing with HTTP 500.

## Questions to check your understanding
1. Why is the 8,800 USD payout refused by the gateway and not by the system prompt?
   <details><summary>Answer</summary>A rule in the prompt is a request to the model; the Cedar policy is evaluated on every tool call, outside the model, and the Lambda is never invoked when it denies (module 5).</details>
2. The guardrail and the policy engine both stop requests. Why keep both?
   <details><summary>Answer</summary>The guardrail screens content early and cheaply but is a classifier; the policy decides deterministically about an action. A request that slips past one is still checked by the other (module 6).</details>
3. How did request 4b know about request 1, although it ran in a new microVM?
   <details><summary>Answer</summary>The agent writes each turn to AgentCore Memory and reads it back with ListEvents for the same user and conversation id. Runtime sessions hold no state you can rely on across sessions.</details>
4. Where does most of the latency come from, and how would you reduce it?
   <details><summary>Answer</summary>From eight sequential model calls. Fewer loop turns, running memory, vision and the tool list in parallel, and a smaller model for routine steps (module 7).</details>
5. Why join the journey, the trace and the gateway log by trace id?
   <details><summary>Answer</summary>Each sees a different part: the agent knows why it called a tool, the trace knows how long everything took, the gateway knows what the policy decided. The trace id makes them one record of one request (module 8).</details>

## Part 2 — the same in the console
Part 2 uses the resources the notebook creates. **Run every cell above Cleanup first; don't use Run All.** Note the §2
trace id and Dana's session id (`m11-dana-…`). Region: us-east-1.

1. **Runtime.** Amazon Bedrock AgentCore → **Runtime** → `mlaidp2_m11_concierge`: version, inbound auth (JWT, Cognito
   discovery URL, allowed client), the DEFAULT endpoint, the execution role.
   **Expect (API-verified):** READY, JWT authorizer. The authorizer is why 4a never reached the code.
2. **Identity.** **Identity** → outbound auth → API key `mlaidp2-m11-repairs-key`.
   **Expect (API-verified):** the provider is listed; the key itself is not shown.
3. **Gateway.** **Gateways** → `mlaidp2-m11-gateway`: custom JWT inbound auth; **Targets** `claims` (Lambda, 3 tools) and
   `repairs` (OpenAPI, 2 tools, outbound API key).
   **Expect (API-verified):** READY, 2 targets READY.
4. **Policy.** **Policy** → `mlaidp2_m11_claims` → `everyday_tools` and `payout_below_2500`; open the Cedar of the second.
   **Expect (API-verified):** 2 policies ACTIVE; attached to the gateway in ENFORCE.
5. **Memory.** **Memory** → `mlaidp2_m11_memory-…` → strategy *preferences* (namespace `/customers/{actorId}/preferences`),
   records for actor `dana`, events of the conversation.
   **Expect (API-verified):** the 2 seeded preferences (plus any extracted from today's turns) and events from both
   Runtime sessions.
6. **Knowledge Base.** Amazon Bedrock → **Knowledge Bases** → `mlaidp2-m11-policies` → **Test** (retrieval only):
   "Which deductible applies when a storm breaks a window?"
   **Expect:** the deductible table (storm 1,000, glass 100) and the clause that the highest deductible applies.
7. **Guardrail and prompt.** **Guardrails** → `mlaidp2-m11-guardrail` → **Test** with the 4c text (blocked);
   **Prompt management** → `mlaidp2-m11-system-prompt` → version 1. The agent pins a version: a new prompt is a new
   version plus one environment variable.
8. **Gateway decisions.** CloudWatch → **Logs Insights** → log group
   `/aws/vendedlogs/bedrock-agentcore/gateway/APPLICATION_LOGS/mlaidp2-m11-gateway` →
   `fields @timestamp, body.policy.decision, body.policy.determiningPolicies.0 | filter ispresent(body.policy.decision) | sort @timestamp desc`.
   **Expect (API-verified):** ALLOW rows with `everyday_tools-…`, one ALLOW with `payout_below_2500-…` (request 1's
   180 USD payout) and the 4b DENY with an empty policy column.
9. **Trace.** CloudWatch → **GenAI Observability** → Bedrock AgentCore → agent `mlaidp2_m11_concierge` → sessions →
   `m11-dana-…`; or **Transaction Search** with the §2 trace id.
   **Expect:** the ≈ 50 spans of §3 as a timeline. **Not verified:** where the dashboard lists the session (it can take
   5–10 min to appear) — Transaction Search by trace id is the reliable route.

## Clean up
- Run the notebook's two **Cleanup** cells after Part 2. They delete the runtime, gateway targets and gateway, log
  delivery, policies and engine, the credential provider, the memory, the knowledge base and its data source, the vector
  bucket, guardrail, prompt, inference profile, user pool, both Lambdas, four IAM roles, the S3 bucket, the log groups
  and `notebooks/.m11_secrets.json`, then wait until everything is gone and print
  **"✓ nothing named mlaidp2-m11 / mlaidp2_m11 left"**.
- The cleanup takes **≈ 3.5 min** (most of it waiting for the knowledge base and the runtime to finish deleting) — that
  is normal. Safe to run twice.
- To double-check the account: `.venv/bin/python tools/sweep.py` lists anything named `mlaidp2` that is still there.
- Cost per run ≈ **$0.05** (estimate). The Runtime bills only while it works, but delete everything when you are done.
