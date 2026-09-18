"""Read-only, escaped presentation of workflow status and outstanding work."""
from html import escape

LABELS = {'APPROVED': 'Approved', 'CONDITIONAL_APPROVAL': 'Conditional approval', 'DENIED': 'Denied'}


def dashboard(state=None, pending=None):
    state, pending = state or {}, pending or {}
    kind = pending.get('interrupt_type')
    complete = state.get('workflow_status') == 'COMPLETED'
    blockers = {item.get('type') for item in state.get('pending_items', [])}
    blocked = not state.get('final_decision') and bool(blockers & {'CORRECTION_RETRY_EXHAUSTED', 'CRITIC_FAILURE', 'SPECIALIST_FAILURE', 'INVALID_SPECIALIST_STATE'})
    if complete:
        title, action, tone = 'Review complete', 'The final decision and memo are ready.', 'complete'
    elif blocked:
        title, action, tone = 'AI recommendation blocked', 'Unresolved analysis or Critic review errors require underwriter attention. No AI recommendation was produced. Inspect the Critic details and review brief.', 'action'
    elif kind == 'INFORMATION_COLLECTION':
        title, action, tone = 'Additional evidence needed', 'Action: provide the requested information and document references in Additional evidence.', 'action'
    elif kind == 'HUMAN_REVIEW':
        title, action, tone = 'Waiting for the underwriter', 'Action: review the AI findings, then enter and submit your decision in Underwriter workspace.', 'action'
    else:
        title, action, tone = 'Ready to analyze', 'Choose an application and select Run AI analysis.', 'ready'
    if state.get('case_id'):
        title = f"{state['case_id']} · {title}"
    ai = LABELS.get(state.get('final_decision'), 'Not available yet')
    if blocked:
        ai = 'Blocked — unresolved review'
    final = LABELS.get(state.get('authoritative_decision'), 'Not finalized')
    human = LABELS.get(state.get('human_decision'), 'Not submitted') if state.get('human_review_completed') else 'Not submitted'
    critic = (state.get('critic_result') or {}).get('status', 'Not run')
    score = state.get('risk_score')
    score = 'Pending' if score is None else str(score)
    return f'''<div class="status-banner {tone}"><strong>{escape(title)}</strong><p>{escape(action)}</p></div>
<div class="decision-cards">
<section class="decision-card ai-card"><span>AI RECOMMENDATION</span><h2>{escape(ai)}</h2><p>Advisory result · Critic: {escape(critic.replace('_', ' ').title())}</p></section>
<section class="decision-card human-card"><span>UNDERWRITER DECISION</span><h2>{escape(human)}</h2><p>Recorded only after you submit a valid review</p></section>
<section class="decision-card final-card"><span>FINAL OUTCOME</span><h2>{escape(final)}</h2><p>Compensable risk score: {escape(score)}</p></section>
</div>'''


def evidence_rows(pending):
    rows = []
    for item in (pending or {}).get('pending_items', []):
        requirements = item.get('required_information') or [{}]
        for req in requirements:
            rows.append([item.get('finding_id', ''), item.get('source_agent', ''),
                         req.get('field_or_evidence', ''), req.get('description') or item.get('description', ''),
                         req.get('why_required') or item.get('policy_reference', '')])
    return rows


def finding_rows(state):
    rows = []
    for field, label in [('policy_violations', 'Policy violation'), ('conditions', 'Closing condition'), ('risk_flags', 'Scored risk')]:
        for item in state.get(field) or []:
            rows.append([label, item.get('description', ''), item.get('evidence', ''), item.get('policy_reference', '')])
    return rows


def active_workspace(state, pending):
    if state.get('workflow_status') == 'COMPLETED':
        return 'memo'
    return {'INFORMATION_COLLECTION': 'evidence', 'HUMAN_REVIEW': 'review'}.get((pending or {}).get('interrupt_type'), 'ai')


def reference_payload(text):
    """Convert reviewer-friendly one-reference-per-line input into the backend contract."""
    import json
    lines = [line.strip() for line in (text or '').splitlines() if line.strip()]
    if not lines:
        return '[]'
    mapped = [':' in line for line in lines]
    if any(mapped) and not all(mapped):
        raise ValueError('Use either reference IDs only or FINDING-ID: REFERENCE-ID on every line.')
    if all(mapped):
        result = {}
        for line in lines:
            finding, reference = (part.strip() for part in line.split(':', 1))
            if not finding or not reference:
                raise ValueError('Each mapped reference needs a finding ID and a reference ID.')
            result.setdefault(finding, []).append(reference)
        return json.dumps(result)
    return json.dumps(lines)
