# MortgageLens AI

[Live demo](https://huggingface.co/spaces/shivMi/mortgage-lens-ai) · [Source code](https://github.com/ShiwangiMishra-Git/mortgage-lens-ai)

A mortgage underwriting decision-support application built with LangGraph and Gradio.
It runs the actual LangGraph human-in-the-loop workflow: credit, income,
asset and collateral specialists, deterministic finding validation and risk
scoring, mandatory Critic review of every specialist report, evidence collection,
and human review.
The original notebook and mock UI are not needed at runtime.

## High-level architecture and workflow

The architecture follows Hello Interview's agentic system design framework.
[System design](docs/HLD.md) · [Architecture pillars](docs/HLD.md#architecture-pillars) · [Event sequence](docs/HLD.md#event-sequence) · [Hello Interview framework](https://www.hellointerview.com/learn/agentic-system-design/in-a-hurry/delivery)

### Requirements

Review a synthetic mortgage application against the bundled policy, surface
findings and blocking evidence gaps, and produce an explainable recommendation
and decision memo. The workflow redacts direct identifiers, records review events,
and requires underwriter sign-off by default.

### Core entities

- **Application and workflow run** hold the sanitized case data and session state.
- **Specialist report and validated finding** capture domain analysis, supporting
  evidence, and the findings that drive the decision rules.
- **Evidence request and underwriter decision** record the two kinds of human
  input. The run tracks the AI recommendation and the final outcome separately.

### System interface

In the browser, users start a run from application JSON, submit a requested evidence
packet with document reference IDs, or submit a decision with rationale and any
conditions. The workspace shows the current status, findings, memo, and audit trail.

### High-level design

```mermaid
flowchart TD
    Client["Browser client (Gradio)"] -->|Submit application| Server
    subgraph Backend["Application server (one Python process)"]
        Server["Case service<br/>Validate and sanitize input"] -->|Start or resume case| Orchestrator
        subgraph Workflow["Workflow boundary"]
            Orchestrator["Workflow orchestrator (LangGraph)"] --> Specialists["Specialist analysis<br/>Credit, income, assets, and collateral"]
            Specialists --> Quality["Validation and quality gate<br/>Deterministic rules and Critic review"]
            Quality -->|Corrections needed| Specialists
            Quality -->|More evidence needed| Evidence["Pause for evidence<br/>Validate reviewer submission"]
            Evidence -->|Rerun affected specialists| Specialists
            Quality -->|Critic passed and no blocking evidence gaps| Decision["Decision engine<br/>Recommendation and risk score"]
            Quality -->|Escalate case for manual review| Human["Human review<br/>Validate underwriter decision"]
            Decision -->|Sign-off required| Human
            Decision -->|Settings and policy permit| Finalize["Finalize case"]
            Human -->|Validated decision| Finalize
        end
    end
    Finalize --> Outcome["Case outcome<br/>Decision memo and audit trail"]

    classDef access fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef workflow fill:#ede9fe,stroke:#7c3aed,color:#2e1065
    classDef validation fill:#dcfce7,stroke:#15803d,color:#14532d
    class Client,Server,Outcome access
    class Orchestrator,Specialists,Decision,Finalize workflow
    class Quality validation
    style Backend fill:transparent,stroke:#64748b,stroke-width:2px
    style Workflow fill:transparent,stroke:#7c3aed,stroke-width:2px
```

The application server starts or resumes the workflow. LangGraph returns a pending
request when it needs evidence or sign-off, and the reviewer responds through the
browser client. The workflow state store holds the pending request. A retrieval
layer supplies policy passages from the in-memory Chroma index for specialist and
Critic prompts.

### Deep dives

- **Decision authority.** Deterministic rules validate findings, set the recommendation,
  and score risk. The model drafts the memo narrative, which the app validates
  against the recorded decision and findings. After two failed attempts, the
  app uses a fixed fallback narrative.
- **Review and recovery.** The Critic checks individual reports and cross-report
  consistency. Valid corrections or accepted evidence rerun the affected specialists.
  Invalid submissions keep the case paused. Exhausted specialist or Critic retries
  route to an underwriter without an AI recommendation.

### Evals

Offline tests cover policy rules, Critic regressions, and evidence and sign-off
flows through the real graph with stubbed model and retrieval responses. The
synthetic Case 2 smoke test checks the live provider path through a conditional
recommendation and underwriter handoff. See [validation](#validation) and
[real-provider Case 2 verification](#real-provider-case-2-verification).

## Deploy to Hugging Face Spaces

1. Create a **Gradio** Space (CPU hardware is sufficient; model inference is remote).
2. Upload the **contents of this folder** to the Space repository root. Include
   `app.py`, `requirements.txt`, `underwriting/`, `data/`, and `assets/`. Keep a
   `README.md` in the Space repository with the YAML configuration below at the top.
3. Under **Settings → Variables and secrets**, add the secret `OPENAI_API_KEY`.
4. Optional variables:
   - `OPENAI_MODEL`: default `gpt-4o-mini`.
   - `OPENAI_EMBEDDING_MODEL`: default `text-embedding-3-small`.
   - `OPENAI_BASE_URL`: custom OpenAI-compatible endpoint, including `/v1`.
     The legacy `OPENAI_API_BASE` name also works. For the course proxy use
     `https://aibe.mygreatlearning.com/openai/v1` with a compatible course key.
5. Wait for the build, open the App tab, choose a synthetic case and click
   **Run AI analysis**. Both chat and embedding APIs must be supported by
   your provider. The first run embeds the bundled policy PDF and takes longer.

<details>
<summary>Hugging Face Space README configuration</summary>

```yaml
---
title: MortgageLens AI
emoji: 🏠
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.26.0
python_version: '3.13'
app_file: app.py
pinned: false
---
```

</details>

The UI starts without a key and displays setup instructions. Actual analysis
requires the secret and incurs API usage. Tavily is not required.

Configuration follows the official [Gradio Spaces guide](https://huggingface.co/docs/hub/spaces-sdks-gradio)
and [Spaces configuration reference](https://huggingface.co/docs/hub/spaces-config-reference).

## Run locally

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY='your-key'
# Optional: export OPENAI_BASE_URL='https://aibe.mygreatlearning.com/openai/v1'
python app.py
```

Open http://localhost:7860. `.env.example` documents configuration;
`.env` files are not automatically loaded. Do not upload local credentials,
notebook outputs, virtual environments, or prebuilt vector indexes.

## Use the UI

Open **API connection setup → Test API connection** to check chat and embeddings
separately. This makes small billable API calls. The results distinguish authentication,
model/endpoint, quota, connectivity and server errors without showing credentials.
Restart the app after changing environment variables.

- Select one of six bundled synthetic applications. The editor displays sanitized
  data by default, preserving case IDs and financial evidence. Workflow-entry
  sanitization remains in place for manually edited inputs.
- Keep **Require underwriter sign-off for every case** enabled (the UI default). Analysis
  produces an AI recommendation and pauses for your input before finalization.
  Disable it before starting a run to use the original policy-triggered review mode.
- Run analysis; inspect the specialist reports, findings, metrics and audit events.
- When evidence is requested, edit the full prefilled domain packet. Supply
  document reference IDs one per line. For multiple findings use
  `FINDING-ID: REFERENCE-ID` on each line; the UI creates the backend mapping. The pending-request tab
  describes exactly what the workflow needs. Submit to resume affected agents.
- In **Underwriter workspace**, review the case findings and choose your decision.
  Sample wording appears for the selected outcome. Optionally copy it into your editable
  draft, replace every bracketed prompt with case-specific evidence, and enter conditions
  for conditional approval (one per line). Approval and denial require empty conditions.
  Click **Submit my decision → finalize case** to record your decision. Loading an example
  never submits it. Notes require at least 20 characters.
- Invalid evidence/review submissions stay paused and show validation errors.
  A final decision appears only when the workflow completes.

## Structure

| File | Responsibility |
| --- | --- |
| `app.py` | Gradio UI and event handlers |
| `underwriting/service.py` | Case validation and per-session start/resume boundary |
| `underwriting/workflow.py` | LangGraph graph factory with isolated in-memory checkpoints |
| `underwriting/engine.py` | Original structured schemas, agents, deterministic rules and HITL nodes |
| `underwriting/prompts.py` | Specialist system prompts and prompt builders |
| `underwriting/tools.py` | Seven original underwriting calculators |
| `underwriting/runtime.py` | Lazy model, embeddings and PDF retrieval configuration |
| `underwriting/helpers.py` | Sanitized report views and runner helpers |
| `data/` | Policy PDF and six synthetic applications |
| `tests/` | Ported rule regression tests and graph/UI integration tests |

The notebook's deterministic rules are preserved; specialist prompts include the current accepted evidence.
The Critic is mandatory, matching the original standard workflow: it checks
all four reports for completeness, contradictions, policy compliance, missing
information, and unsupported narrative claims, as well as structured ambiguities.
Its findings appear in the **Critic review** tab. Actionable corrections rerun
affected specialists, followed by another Critic review. Failed reviews retry
once and then pause for human review without an AI recommendation; exhausted
specialist corrections also escalate. The Decision Agent requires a passing
Critic review. This replaces the later notebook HITL variant's ambiguity-only
Critic trigger. Specialists run in
coordinator order, as in its HITL graph. Notebook package installs, credentials,
interactive widgets, test execution cells, and stale Chroma indexes are excluded.
The legacy mock UI is not the backend for this application.

## Validation

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Tests cover deterministic rule behavior and run the real graph with a stubbed
model/retriever for straight-through approval, evidence resumption, invalid
review/retry, finalization and session isolation. They do not call paid APIs.
A live provider end-to-end run is still required after configuring the Space.

See the [demo timing report](docs/demo-timing-report.md) for benchmark results and recommendations.

## Scope and session lifetime

This is an educational prototype for synthetic data. Human review is a UI role,
not an authenticated authorization boundary. Use a private Space when restricting
access to the app and its API budget. There is no connected document-verification
service, borrower database, durable audit store, or production underwriting approval.

Each browser session holds its own graph/checkpointer; sessions expire after
one hour of inactivity and disappear on restart. Starting another case replaces
the current case. The shared policy index contains only the bundled policy PDF
and is rebuilt in memory after restart. No applicant records are written to disk.
Provider/model failures require starting a fresh case. Risk scoring retains the
course's rubric: zero scored risk flags does not imply policy eligibility.

## Deposit evidence and empty finding sections

The asset calculator and deterministic validator share one deposit-evidence
rule. Material deposits with supplied `VERIFIED` status and a non-empty document
reference satisfy the project's sourcing check. Missing verification or a reference
creates a documentation condition; deposit size alone does not create a scored
risk flag. These checks use supplied evidence, not an external verification service.

The Critic checks asset narratives against that evidence. A targeted consistency
check prevents explicit unresolved-sourcing claims from passing when all material
deposits are supported, and the memo validator checks the same contradiction.
This language check is scoped to deposit-sourcing claims, not a guarantee of general
narrative correctness. The memo explains the scope of empty finding sections:
no validated violations, no outstanding conditions, or no rubric-supported risk
flags. A score of zero is not a claim that an application is risk-free.

## Memo presentation

The memo places the decision summary, Human Review (when submitted), and
Rationale before Policy Violations, Conditions, Risk Flags, Risk Score
Interpretation, and Verified Metrics. Before required review is submitted, the
header labels the result as an AI recommendation awaiting human review. Empty
human conditions display as “None.” Narrative instructions require exact metric
comparisons and distinguish deposit materiality from supplied sourcing evidence.

## Workspace layout

Three persistent cards distinguish AI recommendation, submitted underwriter decision,
and final outcome. A status banner identifies the active case and next action.
The workspace opens the appropriate tab after each successful operation:

- **AI assessment**: validated findings, readable specialist reports and Critic review.
- **Additional evidence**: requested fields/documents, why each is needed, an editable
  domain packet and one-reference-per-line entry. No document-upload service is connected.
- **Underwriter workspace**: decision, justification, conditions and optional draft examples.
- **Decision memo**: recommendation before sign-off and final memo after completion.
- **Audit and technical details**: raw sanitized report and workflow request.

Application JSON and technical details are collapsed or separated from reviewer tasks.

## Grounded Critic corrections

Every model-proposed report correction must identify one affected specialist,
select a `report_excerpt_id` belonging to that specialist, specify a concrete
`required_change`, and select an `evidence_id` from a server-generated evidence catalog.
The server resolves the exact current report quote, evidence path, and value.
Unknown IDs, wrong report owners, and empty edits fail validation before retries.
Correct/consistent observations belong in `confirmed_observations` and do not
trigger correction retries. These observations are retained in Critic review details. Invalid correction contracts retry the Critic and preserve
specialist retry budgets. The Critic receives feedback about rejected contracts.
Independent conditions (late-payment explanations, deposit sourcing and repairs)
are explicitly not contradictions merely because they belong to different domains.
Grounding validates references; semantic judgment still depends on the model.
When retries exhaust, the UI clearly labels the AI recommendation as blocked.

Specialist prompts include credit-note context and current condo approval, repair
classification, and holdback status. Correction retries receive the previous report
and domain findings. Both specialists and the Critic are instructed to distinguish
a deposit description from verification and preserve outstanding sourcing conditions.
These instructions improve consistency; they do not replace mandatory Critic review
or guarantee model compliance.

## Individual and cross-agent Critic review

Each mandatory Critic pass now makes four scoped report reviews followed by one
cross-agent consistency review. The server derives CONSISTENT, MATERIAL_ERROR, or MISSING_INFORMATION from
validated review contents. These status labels are not model response fields. Reference choices are constrained to the current catalog
in the structured response schema and checked again on the server.

The cross-agent response schema uses owner-specific alternatives: each permits
exactly one affected owner, an excerpt from that owner, and a counterpart excerpt
from a different specialist. A cross-agent correction must cite those two excerpts,
identify the shared fact and time period, and use case evidence to establish
which report needs correction. Independent conditions, different reporting
windows, and omitted topics outside a specialist's domain are not conflicts.

Before model-proposed corrections reach specialists, deterministic checks verify
references, report owners, and explicit deposit amount/date mismatches. A separate
model call then checks relevance, redundancy, and support against the full reports
and evidence. Every proposal must receive VALID_CORRECTION. Any rejected or
incomplete verification retries the Critic; it cannot silently drop the proposal
and pass the case. Unresolved new evidence questions escalate to human review
without an AI recommendation; existing structured ambiguities use the evidence
collection workflow. Mandatory review and retry limits remain in effect.

Critic details retain phase_reviews, correction_assessments, and unresolved_review_items.
There are five base model calls per review pass, plus one when corrections require
semantic verification. A phase with novel evidence requests also invokes a separate
evidence-need check. This increases latency and API usage. Semantic verification
still depends on model judgment and does not guarantee factual correctness.
The saved synthetic Case 2 response is in tests/fixtures/case2_critic_failure.json.

### Closing conditions versus decision evidence

Existing validated closing conditions are included separately in each review input.
The model can propose `new_decision_evidence` with a constrained evidence ID,
description, and reason it is needed before a recommendation. A request citing
an existing CONDITION is recorded as a condition observation, not a new blocker.
Other requests undergo a separate check: an equivalent existing condition must
name its valid finding ID, a genuine new eligibility gap may pause for human
attention, and unsupported requests fail the Critic review. Assigned material
ambiguities continue to use the structured additional-evidence workflow.
No validated conditions are cleared by this classification. Obsolete free-text
`missing_information` and model-generated `assessment` response fields are rejected;
the server supplies these output fields after classification.

### Policy-owned routing and shared facts

References into validated findings retain their existing type: CONDITION,
INFORMATION_GAP, POLICY_VIOLATION, RISK, or AMBIGUOUS. Explicit governed raw
fields (including outstanding material deposit verification and condo status)
resolve to their existing policy findings without model reclassification.
Policy-required repair judgment is recorded with `review_origin=deterministic_policy`;
the model's original ambiguity response is preserved separately for audit.

After an initial mandatory Critic attempt, known policy information gaps and
repair-assessment requests proceed to structured evidence collection even if
that attempt failed. The failure remains visible. Accepted evidence triggers
reanalysis and a new mandatory Critic review; no AI recommendation bypasses it.

Cross-agent corrections must also pass a conservative shared-topic check for
supported underwriting facts, with explicit deposit amount/date and late-payment
window comparisons. Unrecognized or unrelated pairs fail closed; this is a bounded
check, not a general natural-language proof. The semantic correction verifier
still checks supported pairs for actual contradiction and necessary edits.

### Independent correction validation and targeted review retries

Each proposed correction receives its own reference/relevance checks. Invalid
proposals are reported individually while other proposals still reach semantic
verification. Missing, duplicate, rejected, or unsupported verifier results keep
their owning review phase blocked; no proposal is silently discarded to pass a case.

A failed Critic attempt retains successful phase results in session-local state.
On retry, only failed phases are regenerated if the complete review context is
identical (run identity, reports, evidence catalog, ambiguities, policy text, and
model name). Any context change invalidates reuse. Successful correction checks
are reused under the same restriction. Provider failures are isolated to their
phase. All phases still must validate before specialist corrections or an AI
recommendation can proceed, except that known policy evidence requests retain
their existing information-collection route.

The UI exposes `phase_validation_errors`, `correction_assessments`, and
`reused_phases`. Internal cache contents are omitted from browser reports.
The saved independent-proposal regression uses the latest synthetic failed run.

## Real-provider Case 2 verification

The API setup accordion and sanitized workflow report show the source build ID
captured when the server starts. Restart the process after changing Python code;
refreshing a browser does not reload the server.

With the app already running in a Terminal configured for OpenAI, run:

```bash
python scripts/live_case2.py --output live_test_results/case2
```

This uses the same Gradio event queue as the UI, with synthetic Case 2 and synthetic
condo/repair references. It does not read an API key or submit an authoritative
human decision. It refuses mismatched builds and unexpected evidence requests,
and checks for a passing Critic, conditional recommendation, the three expected
closing conditions, and a human-review handoff. Real model/API calls incur usage.
Outputs are saved locally under the ignored live_test_results directory.

### Local live-fix development

To reload source changes automatically, stop the regular app and run
`../.venv/bin/python scripts/dev_server.py` from this folder in the same
configured Terminal. This local launcher inherits the normal environment,
never reads or saves API keys, and only restarts its own app process. Source
changes clear temporary sessions. Use `python app.py` for ordinary use and Spaces.

The Critic verifies each proposed correction against the full owning report and
relevant evidence, explicitly checking whether the requested content is already
present. A verifier cannot approve an edit while reporting that it is already
satisfied or identifying no material error. Failed phases receive their previous
response and validation errors; unresolved failures still block recommendations.

### Visual design

The workspace uses an original blue, white, and muted-gold identity, an application sidebar, and an editorial review layout. The generated architectural header image is bundled at `assets/underwriting-hero.png`; include the assets folder when uploading to Spaces. Only that asset directory is registered for static serving. The design takes broad visual inspiration from established insurance websites without using their logos, copy, or photographs.
