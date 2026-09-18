"""Reviewer guidance and editable examples; never submits a decision."""

TEMPLATES = {
    'APPROVED': (
        'I approve this application based on [specific verified evidence and policy references]. '
        'I addressed the identified risks by [explain compensating factors or why none apply]. '
        'Any difference from the AI recommendation is justified by [explanation].', ''),
    'CONDITIONAL_APPROVAL': (
        'I conditionally approve this application based on [specific evidence and policy references]. '
        'Before final approval, the following outstanding requirements must be satisfied: '
        '[explain the required actions and how they will be verified].',
        '[Required action] — evidence: [document/reference]; owner: [responsible party]; due: [deadline]'),
    'DENIED': (
        'I deny this application because [specific unmet eligibility requirement]. '
        'This is supported by [verified evidence and applicable policy reference]. '
        'I considered [any documented exception or clarification] and concluded [reason].', ''),
}


def sample_text(decision):
    return TEMPLATES.get(decision, ('Choose a reviewer decision to see sample wording.', ''))


def review_context(session):
    if session.result.get('workflow_status') == 'COMPLETED':
        return 'Review complete. The final decision is recorded. Start a new run to review another application.'
    pending = session.pending or {}
    if pending.get('interrupt_type') != 'HUMAN_REVIEW':
        return 'The review form unlocks when analysis and any evidence requests are complete.'
    state = session.result
    lines = [
        'YOUR ACTION IS REQUIRED: choose a decision, write your justification, then submit.',
        f"AI recommendation: {state.get('final_decision') or 'Blocked — the AI review did not complete.'}",
        'Explain the evidence you relied on and any difference from the AI recommendation.',
    ]
    for field, label in [('policy_violations', 'Policy violations'), ('conditions', 'Outstanding conditions'), ('risk_flags', 'Risk flags'), ('pending_items', 'Unresolved items')]:
        items = state.get(field) or []
        lines.append(f'\n{label}: {len(items)}')
        for item in items:
            if isinstance(item, dict) and item.get('type') == 'CRITIC_FAILURE':
                lines.append('- The Critic could not complete a valid review within the allowed attempts.')
                critic = state.get('critic_result') or {}
                lines.append('  ' + critic.get('review_summary', 'Open Critic review details for the failure reason.'))
                for error in critic.get('validation_errors', []):
                    lines.append('  Review check: ' + str(error))
                if critic.get('error_type'):
                    lines.append('  Error category: ' + critic['error_type'])
            else:
                lines.append('- ' + (str(item.get('description', item)) if isinstance(item, dict) else str(item)))
    lines.append('\nApproval/denial: leave conditions empty. Conditional approval: provide at least one actionable condition. Notes must contain at least 20 characters. Replace all bracketed sample prompts with your own review.')
    return '\n'.join(lines)
