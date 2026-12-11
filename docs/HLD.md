# MortgageLens AI high-level design

MortgageLens AI helps a reviewer evaluate a synthetic mortgage application, resolve missing evidence, and record a decision with a case memo. Gradio provides the review workspace, and LangGraph coordinates the underwriting workflow. This design follows [Hello Interview’s Agentic System Design Delivery Framework](https://www.hellointerview.com/learn/agentic-system-design/in-a-hurry/delivery).

## 1. Requirements

### Functional requirements

1. **Analyze an application.** A reviewer selects or edits a synthetic application and gets credit, income, asset, and collateral reports, validated findings, and an AI recommendation when the case clears the decision gates.
2. **Resolve decision-blocking evidence.** When policy requires more information, the reviewer sees what is missing and why. The workflow accepts a structured evidence packet and reference IDs, then reruns the affected analysis.
3. **Review and finalize.** The reviewer can inspect evidence, findings, the Critic’s assessment, and any AI recommendation. The underwriter can submit an outcome, rationale, and applicable conditions. The workspace shows the final decision and memo with case audit events.

### Non-functional requirements

| Priority | Requirement | How to assess it |
| --- | --- | --- |
| Policy fidelity | Eligibility, risk score, and review routing follow the application’s deterministic rules. | Check the decision, findings, and risk score against labeled cases. Test that updated evidence updates the affected reports. |
| Decision control | The AI recommendation requires validated findings and a passing Critic review. The UI requires underwriter sign-off by default. | Treat any bypass of a required gate as a release blocker in the evaluation set. |
| Traceability | Keep the recommendation, submitted underwriter decision, and final outcome distinguishable. | Check outcome provenance and the case audit events. |
| Reliability | Resume an active case at its pending evidence or sign-off request. Preserve the pause when a submission is invalid. | Exercise pause, resume, invalid submissions, and session isolation. |
| Latency | Show the first reviewable result promptly and rerun only affected specialists after accepted evidence or corrections. | Measure median and p95 time from submission to the first result or pause. Measure processing after resumption separately from reviewer wait time. |
| Cost | Reuse the policy index and eligible Critic work. Bound retries. | Record provider calls, token usage, and cost per case, including retries and reruns. |

### Proposed p95 latency targets

These are starting targets for representative synthetic cases at low concurrency. Start timing at the browser action and include server and provider processing. Measure each stage separately so reviewer wait time and host wake-up can be reported on their own.

| Workflow | Measurement | Proposed p95 target |
| --- | --- | --- |
| Start analysis with a warm policy index | Submit an application → display the first reviewable result or evidence request. | **≤ 120 seconds** |
| Start analysis with a cold policy index | Submit the first application on a running server → display the first result or request, including policy indexing. | **≤ 150 seconds** |
| Resume with evidence | Submit valid evidence → display the next request or updated recommendation. | **≤ 75 seconds** |
| Finalize after sign-off | Submit a valid underwriter decision → display the final outcome and memo. | **≤ 30 seconds** |

Benchmark each path and report errors and timeouts alongside latency. Use the same runs to establish a cost baseline.

The prototype handles synthetic data. Borrower onboarding, external document verification, loan origination, and authenticated production approval are outside its scope.

## 2. Core entities

| Entity | Contents and ownership |
| --- | --- |
| Application | Case ID and sanitized credit, employment, loan, asset, debt, and property data. The accepted case data supplies evidence to the workflow. |
| Workflow run | Session-local checkpoint holding status, specialist reports, verified metrics, findings, retry counts, pending requests, and audit events. A new analysis starts a new run. |
| Finding | Policy violation, closing condition, information gap, scored risk, or ambiguity. Findings reference case evidence and policy. Deterministic validation produces the authoritative finding set for the decision. |
| Evidence request and submission | Required fields or document references, affected domains, reviewer-supplied values and IDs, and validation status. The underlying documents stay outside the application. |
| Decision record | AI recommendation, human decision when submitted, authoritative outcome, and decision memo. The record keeps these values distinct through finalization. |
| Policy corpus | Bundled policy PDF and its derived Chroma index. The index is shared within the process and contains policy text only. |

## 3. System interface

The reviewer uses a browser client. Gradio serves the UI and queues underwriting requests on the Python application server. Server-side handlers call the case service and return the latest case state. [UI handlers](../app.py) · [Case service](../underwriting/service.py)

| Reviewer action | Request | Result |
| --- | --- | --- |
| **Run AI analysis** | Application JSON and the sign-off setting. | Specialist reports and validated findings, followed by a pending evidence request, review handoff, or completed case. |
| **Submit evidence** | Full edited domain packet, document reference IDs, and optional notes. | Validation errors with the request still open, or the updated analysis after targeted reruns. |
| **Submit my decision → finalize case** | Decision, rationale, and conditions for conditional approval. | Validation errors with review still open, or the final outcome and memo. |

Evidence and review submissions are accepted only when the current run is paused at the matching request. The response includes the case status, any pending request, and the sanitized reports and audit events available at that point.

## 4. High-level design

```mermaid
---
config:
  flowchart:
    nodeSpacing: 22
    rankSpacing: 40
---
flowchart TB
    Client["Browser client (Gradio)"]
    subgraph Backend["Application server (one Python process)"]
        Server["Application interface (Python)<br/>Validate and route case requests"]
        subgraph Workflow["Workflow boundary"]
            Orchestrator["Workflow orchestrator (LangGraph)<br/>Specialist analysis, review, and finalization"]
        end
        Server <-->|Start, resume, and get status| Orchestrator
        Orchestrator <-->|Read and write workflow state| State[("Workflow state<br/>In-memory checkpoints (LangGraph)")]
        Orchestrator <-->|Verified metrics| Tools["Deterministic tools (Python)<br/>Financial calculators and underwriting rules"]
        Orchestrator <-->|Knowledge Retrieval| Retrieval["Policy retrieval (Python)<br/>Chroma vector DB (in memory)<br/>Reference source (policy PDF)"]
    end
    Client <-->|Inputs and results| Server
    Orchestrator <-->|Model context and responses| Model["Model API (OpenAI-compatible)<br/>Text generation and embeddings"]
    Retrieval <-->|Document and query embeddings| Model

    classDef access fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef orchestration fill:#ede9fe,stroke:#7c3aed,color:#2e1065
    classDef state fill:#fef3c7,stroke:#b45309,color:#78350f
    classDef tools fill:#cffafe,stroke:#0e7490,color:#164e63
    classDef knowledge fill:#dcfce7,stroke:#15803d,color:#14532d
    classDef inference fill:#fce7f3,stroke:#be185d,color:#831843
    class Client,Server access
    class Orchestrator orchestration
    class State state
    class Tools tools
    class Retrieval knowledge
    class Model inference
    style Backend fill:transparent,stroke:#64748b,stroke-width:2px
    style Workflow fill:transparent,stroke:#7c3aed,stroke-width:2px
```

### Architecture pillars

#### Components

| Where | What runs there | Role |
| --- | --- | --- |
| **Client (browser)** | Gradio review interface | Accepts an application, evidence, or an underwriter decision and shows the current case status. |
| **Application server** | One Python process with the case service, LangGraph workflow with finding validation and Critic review nodes, financial calculators, and Chroma retriever | Runs specialists in order, validates findings, pauses for evidence or sign-off, and finalizes the case. |
| **External dependencies** | OpenAI-compatible model API | Embeds policy text and retrieval queries, generates specialist and Critic responses, and drafts memo explanations. |

#### Workflow state and model context

| Item | Where it lives or goes | What it holds |
| --- | --- | --- |
| **Workflow state (LangGraph checkpoint)** | **Server memory**, per case run | Sanitized case data, specialist reports, verified metrics, findings, retry counts, pending requests, and audit events. |
| **Chroma policy index** | **Server memory**, shared per process | Embeddings of the bundled underwriting policy PDF and the corresponding policy passages. |
| **Policy retrieval context** | **Server memory → embeddings API** | Policy chunks when building the index and a policy search query when retrieving passages. The retriever returns matching excerpts to the workflow. |
| **Specialist model context** | **Server memory → model API** | Specialist instructions + relevant case evidence + calculator results + policy excerpts. A correction can include the prior domain report and feedback. |
| **Critic model context** | **Server memory → model API** | Review instructions + relevant report excerpts + case evidence + unresolved findings and closing conditions + policy excerpts. Each review uses the evidence for its scope. |
| **Memo model context** | **Server memory → model API** | The calculated or human decision + risk score + validated findings + verified metrics. Includes the underwriter’s rationale and conditions when provided. |

The application server runs LangGraph in the same Python process. The workflow boundary shows the steps LangGraph coordinates, including the pauses for evidence and underwriter review. [Policy retrieval](../underwriting/runtime.py) · [Specialist prompts](../underwriting/prompts.py) · [Critic review](../underwriting/critic_review.py) · [Memo generation](../underwriting/engine.py)

### Analyze and recommend

The case service checks the incoming JSON and initializes a sanitized case. The coordinator runs the credit, income, asset, and collateral specialists in order. Python prepares each specialist’s input from relevant case data, calculator results, and retrieved policy passages. The model returns a structured specialist report. The finding validator reconciles those reports with deterministic rules and verified metrics. The Critic checks each report and then checks for contradictions across reports. After a passing review and resolution of decision-blocking findings, the Decision Agent computes the recommendation and risk score from validated findings. The model drafts the memo from those results. [Workflow graph](../underwriting/workflow.py) · [Rules and state](../underwriting/engine.py)

### Gather evidence and resume

After an initial Critic attempt, a known policy gap can open an evidence request even if that review attempt failed. The graph pauses and retains the pending request in the session checkpoint. The service validates the response against that request. If accepted, the updated case data is used to rerun the affected specialists, finding validation, and mandatory Critic review. Supported Critic corrections also trigger targeted reanalysis. Unresolved novel evidence questions and exhausted retries route to underwriter review without an AI recommendation.

### Review and finalize

The workspace pauses for an underwriter decision by default. If the user turns off mandatory sign-off, policy still requires review for a denial, a high-severity risk, a rubric score of at least 65, or a bias flag. A validated human decision becomes authoritative when review is required. When the settings and policy permit direct finalization, the AI recommendation becomes the prototype’s final outcome. Finalization records the outcome and memo in the case view.

**Example.** In synthetic Case 2, condo approval and repair assessment block the recommendation. The reviewer provides the requested property updates and synthetic references. The workflow reruns collateral analysis and rechecks the case. The live smoke script expects a passing Critic, a conditional recommendation with three closing conditions, and an underwriter handoff. [Case 2 smoke script](../scripts/live_case2.py)

### Event sequence

Blue marks the request and result, purple marks workflow execution, and green marks validation. LangGraph follows a fixed underwriting workflow, with scoped reruns after accepted evidence or supported corrections.

```mermaid
---
config:
  sequence:
    actorMargin: 26
    wrap: true
---
sequenceDiagram
    participant C as Browser client (Gradio)
    participant S as Application server (Python)
    participant W as Workflow (LangGraph, in-process)
    participant R as Policy retriever (in-process)
    participant G as Critic review (LangGraph node)
    participant M as Model API (remote)

    rect rgba(59, 130, 246, 0.18)
        C->>S: Submit application
        S->>W: Start case analysis
    end
    rect rgba(124, 58, 237, 0.16)
        W->>W: Calculate verified metrics
        W->>R: Search for applicable policy
        R->>M: Embed the search query
        M-->>R: Return query embedding
        R-->>W: Return matching policy excerpts
        W->>M: Request structured specialist reports
        Note over W,M: Specialist instructions, domain evidence, calculator results, and policy excerpts
        M-->>W: Return specialist reports
    end
    rect rgba(22, 163, 74, 0.16)
        W->>W: Finding validation (LangGraph node)
        W->>G: Review validated findings and specialist reports
        G->>M: Request Critic assessment
        Note over G,M: Review instructions, report excerpts, relevant evidence, findings, and policy excerpts
        M-->>G: Return review results
        G-->>W: Return Critic outcome
    end

    loop While more evidence or a supported correction is needed
        opt Reviewer evidence is needed
            W-->>S: Return evidence request
            S-->>C: Show request
            C->>S: Submit evidence
            S->>W: Resume and validate submitted evidence
        end
        W->>W: Rerun affected analysis and review
    end

    alt Critic review passed and no blocking evidence gaps remain
        W->>W: Compute recommendation and risk score
        W->>M: Draft recommendation explanation
        Note over W,M: Recommendation, risk score, validated findings, and verified metrics
        M-->>W: Return explanation
        opt Sign-off required
            W-->>S: Return sign-off request
        end
    else Review blocked
        W-->>S: Escalate case for manual review
    end
    opt Underwriter decision required
        S-->>C: Show case findings and review request
        C->>S: Submit decision and rationale
        S->>W: Resume with underwriter decision
        W->>W: Validate the decision
        W->>M: Draft final memo with decision and rationale
        M-->>W: Return explanation
    end
    W->>W: Finalize outcome and memo
    rect rgba(59, 130, 246, 0.18)
        W-->>S: Return final outcome and decision memo
        S-->>C: Display result
    end
```

## 5. Deep dives

### CAP theorem and partition behavior

CAP applies to replicated data. During a network partition, a replicated store must trade off a single up-to-date view of the data against accepting operations at every healthy replica. [Gilbert and Lynch’s CAP proof](https://www.comp.nus.edu.sg/~gilbert/pubs/BrewersConjecture-SigAct.pdf)

MortgageLens currently keeps each case checkpoint in one server process. If case state becomes replicated, **favor consistency for finalization**. A replica that cannot confirm the latest evidence and underwriter decision should leave finalization pending. Resume against the current case version and use a stable submission ID so a retry records the outcome once. A model-provider outage is a separate failure mode and can require restarting the current in-memory run.

### Workflow control and decision authority

The domain sequence, authorized operations, and stopping rules are known ahead of time, so LangGraph controls when specialists run, when a report receives another review, and when the workflow pauses. Model calls supply structured proposals and narrative. Python controls the tools, checks the results, sets the risk score and recommendation, and applies human decisions. The prototype gives the model no external lending actions. The Gradio reviewer role is a workflow position and has no authenticated identity enforcement.

### Policy retrieval and model context

On first use, the runtime loads the policy PDF, splits it into overlapping chunks, and calls the embedding provider to build a process-local Chroma index. At query time, task-specific searches retrieve up to six matches for policy context. Domain-specific prompts keep case inputs focused and include current evidence on reruns. Structured schemas keep model responses parseable. Separate checks verify applicability and support. A plausible response or a retrieved passage can still miss a policy exception. Evaluate known exceptions and compare retrieval recall and downstream finding quality before adopting changes such as section-aware chunking or hybrid search. [Policy runtime](../underwriting/runtime.py) · [Specialist prompts](../underwriting/prompts.py) · [Calculators](../underwriting/tools.py)

### Keeping model context within budget

Large evidence packets, prior reports, and correction feedback can enlarge a stage’s prompt. A future token budget could reserve room for structured output and trim lower-priority excerpts while retaining policy thresholds, verified figures, and evidence IDs. Test that the trimmed context still supports known policy exceptions and correction reruns.

### Critic guardrails, latency, and cost

A full base Critic pass uses four scoped report reviews and one cross-agent review. Separate verification calls can check proposed corrections or new evidence needs. A correction must identify the affected report excerpt and evidence, and cross-agent disputes must concern the same fact. Deterministic checks validate references and ownership before semantic verification. Known closing conditions retain their policy classification and can remain on a conditional recommendation. This extra review increases latency and provider usage. The workflow can reuse successful review phases on an identical retry and reruns only implicated specialists when accepted evidence or corrections change the case. Measure call counts, input and output tokens, retries, and time per phase before changing scope, model tier, or concurrency. [Critic review](../underwriting/critic_review.py) · [Correction contract](../underwriting/critic_contract.py)

### Checkpoint recovery and review ownership

Per-session memory keeps the demo simple and supports evidence and sign-off pauses while the server is running. Sessions expire after an hour of inactivity and are lost on restart. The audit trail shares that lifetime. For a durable deployment, a design would need authenticated reviewer identity, a persistent case and checkpoint store, and an audit record tied to the submitted outcome and evidence version. Bind review submissions to the pending request and case version, and make finalization idempotent so a retry cannot record the outcome twice. This would make a restart recoverable at the cost of storage, identity, and retention operations. [Checkpoint setup](../underwriting/workflow.py) · [Session lifecycle](../README.md#scope-and-session-lifetime)

## 6. Evals

**Set the bar.** Require every labeled test case to respect the evidence, Critic, and sign-off gates. Score finding precision and recall by type, agreement on recommendation, and whether the memo’s material claims follow from the evidence. Track unnecessary escalations as well as missed ones. Record processing time and cost alongside quality.

**Build the case set.** Use the six bundled synthetic applications and regression fixtures, with separate expected results for clean approval, policy violations, closing conditions, and blocking evidence. Include cases with a verified deposit, a wrong report or evidence reference, conflicting reports, and fresh evidence that changes the correct recommendation. Keep a separate set of synthetic cases for evaluating changes after prompt tuning. [Synthetic cases](../data/mortgage_test_cases.json) · [Critic regression fixtures](../tests/fixtures)

**Grade with code and review.** Check metric values, finding codes, route transitions, and finalization preconditions with exact assertions. For open-ended memo text, have a reviewer grade claim support and clarity against the case record. If a model judge is added, validate its agreement with human labels before using it to score releases.

**Compare versions.** The existing suite tests deterministic rules and the real graph with stubbed model and retrieval responses. Captured provider responses exercise Critic failures and retries. A separate live smoke test checks the synthetic Case 2 route through underwriter handoff. For a prompt, model, policy, or retrieval change, compare baseline and candidate on the same versioned inputs over repeated runs and record which phase failed. [Rule tests](../tests/test_rules.py) · [Graph tests](../tests/test_app.py) · [Critic retry tests](../tests/test_critic_phase_retry.py)

**Feed confirmed failures back into the set.** When a synthetic run fails, compare the retrieved policy, structured report, validated findings, Critic result, and memo to locate the error. Add a sanitized fixture with the expected behavior and rerun it with future changes. The current fixtures and smoke test verify specific behavior. Broader accuracy, latency, and cost require the comparison described above.

## 7. Future improvements

### Give underwriter sign-off a dedicated queue

Starting analysis, submitting evidence, and finalizing a decision currently share one worker. In the three-user benchmark, the slowest sign-off took 70.7 seconds, including 67.1 seconds in the queue. [Current queue configuration](../app.py#L294-L297)

Use two bounded queues on the application server. The analysis queue handles new applications and evidence submissions. A dedicated sign-off worker handles the underwriter’s decision and generates the final memo. This lets one case finalize while another is being analyzed. Keep actions for the same case serialized and accept sign-off only when the current case is waiting for underwriter review.

Repeat the three-user synthetic benchmark. Measure from sign-off submission to the final memo, and record queue wait and processing time separately. Compare the result with the proposed sign-off p95 target of 30 seconds or less, and verify that concurrent actions preserve the case’s review gate.
