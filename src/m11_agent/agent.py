"""AnyCompany Insurance claims concierge - the M11 end-to-end agent on Amazon Bedrock AgentCore Runtime.

One request walks through every component, and the agent records each hop in a JOURNEY that it returns with the
answer (the notebook draws it, then checks it against the real trace in aws/spans):

  1  AgentCore Identity (inbound)  the Runtime validated the caller's Cognito JWT before this code runs; we read its claims
  2  Bedrock Prompt Management     the system prompt, a governed and versioned prompt (GetPrompt, cached per microVM)
  3  Bedrock Guardrails (input)    ApplyGuardrail on the customer's text - a block ends the journey here
  4  AgentCore Memory              short-term events of this conversation (ListEvents) + long-term records (RetrieveMemoryRecords)
  5  Bedrock Converse (vision)     Nova Lite reads the claim-form image, forced tool use -> JSON fields
  6  Strands agent loop            Nova 2 Lite through an APPLICATION INFERENCE PROFILE (cost attribution). PROMPT
                                   CACHING: a cachePoint after the system prompt caches tools + system; every loop
                                   iteration after the first reads that prefix from the cache. Tools:
       search_policy_wording   -> Bedrock Knowledge Bases Retrieve (S3 Vectors, Titan embeddings)
       calculate_payout        -> AgentCore Code Interpreter (the arithmetic runs in a sandbox, not in the model)
       claims___* / repairs___* -> AgentCore Gateway (MCP) with the CALLER'S token; Policy in AgentCore (Cedar) decides
                                   every tool call; the repairs target gets its API key from AgentCore Identity (outbound)
  7  Bedrock Guardrails (output)   ApplyGuardrail on the answer (PII masking)
  8  AgentCore Memory              CreateEvent (the turn) -> the long-term strategy extracts new records asynchronously
  9  AgentCore Observability       started as ["opentelemetry-instrument", "agent.py"]: every hop above is also a span

Environment: MODEL_ARN, VISION_MODEL, PROMPT_ID, PROMPT_VERSION, GUARDRAIL_ID, GUARDRAIL_VERSION, MEMORY_ID,
KB_ID, GATEWAY_URL. Payload: prompt, claim_form_png_b64 (optional), conversation_id (optional).
Nothing network- or credential-related happens at import.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import time
from datetime import datetime, timezone

import boto3
from bedrock_agentcore.runtime import BedrockAgentCoreApp
from strands import Agent, tool
from strands.hooks import (AfterModelCallEvent, AfterToolCallEvent, BeforeModelCallEvent, BeforeToolCallEvent,
                           HookProvider, HookRegistry)
from strands.models import BedrockModel
from strands.tools.mcp import MCPClient

REGION = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "us-east-1"
ENV = {k: os.getenv(k, "") for k in ("MODEL_ARN", "VISION_MODEL", "PROMPT_ID", "PROMPT_VERSION", "GUARDRAIL_ID",
                                     "GUARDRAIL_VERSION", "MEMORY_ID", "KB_ID", "GATEWAY_URL")}
app = BedrockAgentCoreApp()
log = logging.getLogger("claims_concierge")
log.setLevel(logging.INFO)
_CLIENTS: dict = {}
_PROMPT: dict = {}


def aws(name: str):
    if name not in _CLIENTS:
        _CLIENTS[name] = boto3.client(name, region_name=REGION)
    return _CLIENTS[name]


# ------------------------------------------------------------------ the journey: one row per hop
class Journey:
    def __init__(self):
        self.t0, self.rows = time.time(), []

    def add(self, component: str, api: str, started: float, detail: str = "", status: str = "ok", **extra):
        self.rows.append({"step": len(self.rows) + 1, "component": component, "api": api,
                          "start_ms": round((started - self.t0) * 1000), "ms": round((time.time() - started) * 1000),
                          "status": status, "detail": detail[:300], **extra})


J: dict[str, Journey] = {}                     # the journey of the request being served (one request at a time per microVM)


def journey() -> Journey:
    return J["now"]


# ------------------------------------------------------------------ 1 identity: claims of the token the Runtime validated
def caller(context) -> dict:
    headers = {k.lower(): v for k, v in (getattr(context, "request_headers", None) or {}).items()}
    token = headers.get("authorization", "").removeprefix("Bearer ").strip()
    claims = {}
    if token.count(".") == 2:
        body = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    return {"token": token, "username": claims.get("username") or claims.get("cognito:username") or "anonymous",
            "sub": claims.get("sub", ""), "client_id": claims.get("client_id", ""),
            "groups": claims.get("cognito:groups", []), "expires": claims.get("exp")}


# ------------------------------------------------------------------ 2 prompt management
def system_prompt() -> tuple[str, bool]:
    key = (ENV["PROMPT_ID"], ENV["PROMPT_VERSION"])
    cached = key in _PROMPT
    if not cached:
        p = aws("bedrock-agent").get_prompt(promptIdentifier=ENV["PROMPT_ID"], promptVersion=ENV["PROMPT_VERSION"])
        _PROMPT[key] = p["variants"][0]["templateConfiguration"]["text"]["text"]
    return _PROMPT[key], cached


# ------------------------------------------------------------------ 3 / 7 guardrails
def guardrail(text: str, source: str) -> dict:
    r = aws("bedrock-runtime").apply_guardrail(guardrailIdentifier=ENV["GUARDRAIL_ID"],
                                               guardrailVersion=ENV["GUARDRAIL_VERSION"], source=source,
                                               content=[{"text": {"text": text}}])
    found = []
    for a in r.get("assessments", []):
        found += [f"{f['type']}:{f['action']}" for f in a.get("contentPolicy", {}).get("filters", []) if f.get("detected", True)]
        found += [f"topic {t['name']}:{t['action']}" for t in a.get("topicPolicy", {}).get("topics", [])]
        found += [f"{e['type']}:{e['action']}" for e in a.get("sensitiveInformationPolicy", {}).get("piiEntities", [])]
    out = r["outputs"][0]["text"] if r.get("outputs") else text
    return {"intervened": r["action"] == "GUARDRAIL_INTERVENED", "text": out, "findings": found}


# ------------------------------------------------------------------ 4 / 8 memory
def recall(actor: str, conversation: str, query: str) -> tuple[list, list]:
    mem = aws("bedrock-agentcore")
    events = mem.list_events(memoryId=ENV["MEMORY_ID"], actorId=actor, sessionId=conversation, includePayloads=True,
                             maxResults=20).get("events", [])
    history = []
    for ev in sorted(events, key=lambda e: e["eventTimestamp"]):
        for p in ev.get("payload", []):
            c = p.get("conversational")
            if c and c["role"] in ("USER", "ASSISTANT"):
                history.append({"role": c["role"].lower(), "content": [{"text": c["content"]["text"]}]})
    hits = mem.retrieve_memory_records(memoryId=ENV["MEMORY_ID"], namespace=f"/customers/{actor}/preferences",
                                       searchCriteria={"searchQuery": query, "topK": 3}).get("memoryRecordSummaries", [])
    return history, [{"text": h["content"]["text"], "score": round(h.get("score", 0), 2)} for h in hits]


def remember(actor: str, conversation: str, user_text: str, answer: str):
    aws("bedrock-agentcore").create_event(
        memoryId=ENV["MEMORY_ID"], actorId=actor, sessionId=conversation, eventTimestamp=datetime.now(timezone.utc),
        payload=[{"conversational": {"role": "USER", "content": {"text": user_text}}},
                 {"conversational": {"role": "ASSISTANT", "content": {"text": answer or "(no text)"}}}])


# ------------------------------------------------------------------ 5 vision: read the claim form with forced tool use
FORM_TOOL = {"toolSpec": {"name": "record_claim_form", "description": "Record the fields of a home-insurance claim form.",
                          "inputSchema": {"json": {"type": "object", "properties": {
                              "policy_number": {"type": "string"}, "incident_date": {"type": "string"},
                              "cause": {"type": "string"}, "description": {"type": "string"},
                              "items": {"type": "array", "items": {"type": "object", "properties": {
                                  "item": {"type": "string"}, "cost_usd": {"type": "number"},
                                  "age_years": {"type": "number"}}}}},
                              "required": ["policy_number", "cause", "items"]}}}}


def read_claim_form(png: bytes) -> dict:
    r = aws("bedrock-runtime").converse(
        modelId=ENV["VISION_MODEL"],
        messages=[{"role": "user", "content": [{"image": {"format": "png", "source": {"bytes": png}}},
                                               {"text": "Record every field of this claim form. Item ages in years."}]}],
        toolConfig={"tools": [FORM_TOOL], "toolChoice": {"tool": {"name": "record_claim_form"}}},
        inferenceConfig={"maxTokens": 800, "temperature": 0})
    block = next(b for b in r["output"]["message"]["content"] if "toolUse" in b)
    return {"fields": block["toolUse"]["input"], "usage": r["usage"]}


# ------------------------------------------------------------------ 6 tools that live in the microVM
@tool
def search_policy_wording(question: str) -> list:
    """Search the home-insurance policy wording and the claims manual. Use it before you say what is covered.

    Args:
        question: What to look up, e.g. "escape of water deductible".
    """
    r = aws("bedrock-agent-runtime").retrieve(
        knowledgeBaseId=ENV["KB_ID"], retrievalQuery={"text": question},
        retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": 3}})
    return [{"text": x["content"]["text"][:700], "score": round(x.get("score", 0), 3),
             "source": x["location"].get("s3Location", {}).get("uri", "").rsplit("/", 1)[-1]}
            for x in r["retrievalResults"]]


PAYOUT_CODE = """
items = {items!r}
deductible, limit, proof = {deductible}, {limit}, {proof}
covered = sum(float(it["cost_usd"]) for it in items)
for it in items: print(f"{{it['item']:<34}} {{float(it['cost_usd']):>10.2f}}")
share = 1.0 if proof else 0.8                       # policy 7.3: 80 % without proof of ownership
capped = min(covered, limit) if limit else covered
payout = round(max(0.0, capped - deductible) * share, 2)
print(f"covered {{covered:.2f}} | limit {{limit or 'none'}} | deductible {{deductible:.2f}} | share {{share:.0%}} | PAYOUT {{payout:.2f}}")
"""


@tool
def calculate_payout(items: list, deductible_usd: float, limit_usd: float = 0, proof_of_ownership: bool = True) -> str:
    """Calculate the claim payout in a secure Python sandbox (AgentCore Code Interpreter). Always use it for money.

    Args:
        items: Damaged items, each {"item": str, "cost_usd": number}.
        deductible_usd: The deductible from the policy wording for this cause of damage.
        limit_usd: A per-claim limit from the policy wording, 0 if none applies.
        proof_of_ownership: False if the customer has no receipt, photo or bank statement for the items.
    """
    code = PAYOUT_CODE.format(items=items, deductible=deductible_usd, limit=limit_usd, proof=proof_of_ownership)
    ci = aws("bedrock-agentcore")
    sid = ci.start_code_interpreter_session(codeInterpreterIdentifier="aws.codeinterpreter.v1",
                                            name="m11-payout", sessionTimeoutSeconds=300)["sessionId"]
    try:
        out = []
        resp = ci.invoke_code_interpreter(codeInterpreterIdentifier="aws.codeinterpreter.v1", sessionId=sid,
                                          name="executeCode", arguments={"language": "python", "code": code})
        for ev in resp["stream"]:
            res = ev.get("result") or {}
            sc = res.get("structuredContent") or {}
            if sc.get("stdout") or sc.get("stderr"):
                out.append((sc.get("stdout") or "") + (sc.get("stderr") or ""))
            elif res.get("content"):
                out += [c.get("text", "") for c in res["content"]]
        return "\n".join(out).strip()
    finally:
        ci.stop_code_interpreter_session(codeInterpreterIdentifier="aws.codeinterpreter.v1", sessionId=sid)


LOCAL_TOOLS = {"search_policy_wording": ("Bedrock Knowledge Bases", "bedrock-agent-runtime:Retrieve"),
               "calculate_payout": ("AgentCore Code Interpreter", "InvokeCodeInterpreter executeCode")}


MAX_MODEL_CALLS = 12          # a loop guard: a model that keeps calling tools is stopped, not billed forever
LAST_USAGE: dict = {}


class MeteredModel(BedrockModel):
    """BedrockModel that keeps the usage block of the last ConverseStream call (incl. prompt-cache tokens)."""

    async def stream(self, *args, **kwargs):
        async for event in super().stream(*args, **kwargs):
            if "metadata" in event:
                LAST_USAGE.clear()
                LAST_USAGE.update(event["metadata"].get("usage", {}))
            yield event



class JourneyHooks(HookProvider):
    """Records every model call (with its prompt-cache tokens) and every tool call of the agent loop."""

    def __init__(self, model_label: str):
        self.model_label, self.open, self.calls, self.before = model_label, {}, 0, {}

    def register_hooks(self, registry: HookRegistry) -> None:
        registry.add_callback(BeforeModelCallEvent, self.before_model)
        registry.add_callback(AfterModelCallEvent, self.after_model)
        registry.add_callback(BeforeToolCallEvent, lambda e: self.open.__setitem__(e.tool_use["toolUseId"], time.time()))
        registry.add_callback(AfterToolCallEvent, self.after_tool)

    def before_model(self, e: BeforeModelCallEvent):
        self.calls += 1
        if self.calls > MAX_MODEL_CALLS:
            raise RuntimeError(f"loop guard: more than {MAX_MODEL_CALLS} model calls in one request")
        LAST_USAGE.clear()
        self.open["model"] = time.time()

    def after_model(self, e: AfterModelCallEvent):
        stop = getattr(getattr(e, "stop_response", None), "stop_reason", "") or ("error" if e.exception else "")
        d = {k: int(LAST_USAGE.get(k, 0) or 0)
             for k in ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheWriteInputTokens")}
        journey().add("Bedrock Converse (agent loop)", "ConverseStream", self.open.pop("model", time.time()),
                      f"{self.model_label} · stop: {stop} · in {d['inputTokens']} / out {d['outputTokens']} · "
                      f"cache read {d['cacheReadInputTokens']} / write {d['cacheWriteInputTokens']}",
                      "error" if e.exception else "ok", tokens=d)

    def after_tool(self, e: AfterToolCallEvent):
        name, args = e.tool_use["name"], e.tool_use.get("input", {})
        component, api = LOCAL_TOOLS.get(name, ("AgentCore Gateway (MCP)", f"tools/call {name}"))
        text = " ".join(c.get("text", "") for c in (e.result or {}).get("content", []) if isinstance(c, dict))
        failed = (e.result or {}).get("status") == "error" or bool(e.exception)
        if name.startswith("claims___") or name.startswith("repairs___"):
            component += " → Policy (Cedar)" + (" → Identity (API key)" if name.startswith("repairs___") else "") + \
                         (" → Lambda" if name.startswith("claims___") else " → partner API")
        journey().add(component, api, self.open.pop(e.tool_use["toolUseId"], time.time()),
                      f"args {json.dumps(args)[:140]} → {text[:150]}", "error" if failed else "ok", tool=name)


def _trace_id():
    try:
        from opentelemetry import trace
        ctx = trace.get_current_span().get_span_context()
        return f"{ctx.trace_id:032x}" if ctx.is_valid else None
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------ the request
@app.entrypoint
def invoke(payload, context):
    J["now"] = jr = Journey()
    session_id = getattr(context, "session_id", None) or "local"
    who = caller(context)
    actor = re.sub(r"[^A-Za-z0-9_-]", "_", who["username"])
    conversation = payload.get("conversation_id") or session_id
    prompt = payload.get("prompt", "Hello")
    jr.add("AgentCore Identity (inbound JWT)", "validated by the Runtime before this code ran", jr.t0,
           f"user {who['username']} · client {who['client_id'][:8]}… · groups {who['groups']}")
    usage = {"inputTokens": 0, "outputTokens": 0, "cacheReadInputTokens": 0, "cacheWriteInputTokens": 0}

    t = time.time()
    system, cached = system_prompt()
    jr.add("Bedrock Prompt Management", "bedrock-agent:GetPrompt" + (" (cached in this microVM)" if cached else ""), t,
           f"prompt {ENV['PROMPT_ID']} version {ENV['PROMPT_VERSION']} · {len(system)} chars")

    t = time.time()
    gin = guardrail(prompt, "INPUT")
    jr.add("Bedrock Guardrails (input)", "bedrock-runtime:ApplyGuardrail source=INPUT", t,
           ", ".join(gin["findings"]) or "nothing detected", "blocked" if gin["intervened"] else "ok")
    if gin["intervened"]:
        return {"answer": gin["text"], "blocked_by": "guardrail (input)", "journey": jr.rows, "trace_id": _trace_id(),
                "session_id": session_id, "conversation_id": conversation, "user": who["username"], "usage": usage}

    t = time.time()
    history, prefs = recall(actor, conversation, prompt)
    jr.add("AgentCore Memory", "ListEvents + RetrieveMemoryRecords", t,
           f"{len(history) // 2} earlier turns · {len(prefs)} long-term records: "
           + "; ".join(f"{p['text'][:60]} ({p['score']})" for p in prefs))

    form = None
    if payload.get("claim_form_png_b64"):
        t = time.time()
        r = read_claim_form(base64.b64decode(payload["claim_form_png_b64"]))
        form = r["fields"]
        for k in usage:
            usage[k] += r["usage"].get(k, 0)
        jr.add("Bedrock Converse (vision)", "Converse + image + toolChoice=record_claim_form", t,
               f"{ENV['VISION_MODEL']} · {json.dumps(form)[:220]}")

    t = time.time()
    gw = MCPClient(url=ENV["GATEWAY_URL"], headers={"Authorization": f"Bearer {who['token']}"}, startup_timeout=30)
    with gw:
        gw_tools = gw.list_tools_sync()
        jr.add("AgentCore Gateway (MCP)", "initialize + tools/list (with the caller's token)", t,
               f"{len(gw_tools)} tools visible to {who['username']} after Policy: "
               + ", ".join(sorted(x.tool_name for x in gw_tools)))
        agent = Agent(name="claims_concierge",
                      model=MeteredModel(model_id=ENV["MODEL_ARN"], temperature=0.1, max_tokens=1500),
                      # PROMPT CACHING: everything before the cachePoint (tool specs + system prompt) is cached
                      system_prompt=[{"text": system}, {"cachePoint": {"type": "default"}}],
                      tools=[search_policy_wording, calculate_payout, *gw_tools],
                      messages=history, callback_handler=None, hooks=[JourneyHooks("Nova 2 Lite (application profile)")],
                      trace_attributes={"session.id": session_id, "user.id": actor})
        context_lines = [f"[customer username={who['username']}] [today={datetime.now(timezone.utc):%Y-%m-%d}]"]
        context_lines += [f"[memory] {p['text']}" for p in prefs]
        if form:
            context_lines.append(f"[claim form] {json.dumps(form)}")
        try:
            result = agent("\n".join(context_lines) + "\n" + prompt)
            raw = "".join(b.get("text", "") for b in result.message["content"])
        except Exception as e:  # noqa: BLE001 - a failed loop still returns its journey
            log.warning("agent loop failed: %s", e)
            jr.add("Strands agent loop", "stopped", time.time(), f"{type(e).__name__}: {e}"[:200], "error")
            raw = "Sorry, I could not finish this request. A claims agent will contact you."
    answer = re.sub(r"<thinking>.*?</thinking>", "", raw, flags=re.S).strip()
    for row in jr.rows:
        for k, v in row.get("tokens", {}).items():
            usage[k] += v

    t = time.time()
    gout = guardrail(answer, "OUTPUT")
    jr.add("Bedrock Guardrails (output)", "bedrock-runtime:ApplyGuardrail source=OUTPUT", t,
           ", ".join(gout["findings"]) or "nothing detected", "masked" if gout["intervened"] else "ok")
    answer = gout["text"]

    t = time.time()
    remember(actor, conversation, prompt, answer)
    jr.add("AgentCore Memory", "CreateEvent (long-term extraction runs asynchronously)", t,
           f"actor {actor} · session {conversation[:24]}…")
    log.info("answered session=%s user=%s steps=%d", session_id, who["username"], len(jr.rows))
    return {"answer": answer, "journey": jr.rows, "trace_id": _trace_id(), "session_id": session_id,
            "conversation_id": conversation, "user": who["username"], "claim_form": form, "usage": usage,
            "total_ms": round((time.time() - jr.t0) * 1000)}


if __name__ == "__main__":
    app.run()
