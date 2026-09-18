"""Application boundary: isolated graph sessions, input validation, safe views."""
import json
from dataclasses import dataclass, field
from typing import Any
from langgraph.types import Command
from .runtime import DATA_DIR, require_configuration, get_policy_store
from .workflow import build_graph
from .version import BUILD_ID
from .helpers import build_plain_hitl_run, extract_plain_interrupt, build_safe_checkpoint_view
from .engine import redact_direct_identifiers, validate_loan_program

CASES = json.loads((DATA_DIR / 'mortgage_test_cases.json').read_text())['test_cases']


def parse_object(text):
    if len(text) > 100_000:
        raise ValueError('JSON input must be smaller than 100 KB.')
    try:
        value = json.loads(text)
    except (ValueError, TypeError) as error:
        raise ValueError('Enter valid JSON.') from error
    if not isinstance(value, dict):
        raise ValueError('Enter a JSON object.')
    return value


@dataclass
class Session:
    graph: Any
    config: dict
    result: dict = field(default_factory=dict)
    failed: bool = False

    @property
    def pending(self):
        return extract_plain_interrupt(self.result)

    def invoke(self, value):
        try:
            self.result = self.graph.invoke(value, self.config)
        except Exception:
            self.failed = True
            raise
        return self


def start_case(text, require_reviewer_decision=False):
    case = parse_object(text)
    if not isinstance(case.get('case_id'), str) or not case['case_id'].strip():
        raise ValueError('case_id must be a non-empty string.')
    for section in ('employment', 'loan', 'assets', 'debts', 'property', 'credit_history'):
        if not isinstance(case.get(section), dict):
            raise ValueError(f'{section} must be a JSON object. Start from a sample case.')
    validate_loan_program(case)
    require_configuration()
    get_policy_store()
    run = build_plain_hitl_run(case)
    run['inputs']['require_reviewer_decision'] = bool(require_reviewer_decision)
    config = {**run['config'], 'recursion_limit': 100}
    return Session(build_graph(), config).invoke(run['inputs'])


def resume_case(session, response, kind):
    if session is None or session.failed:
        raise ValueError('Start a new case first; this session is missing or failed.')
    if not session.pending or session.pending.get('interrupt_type') != kind:
        raise ValueError('This case is not waiting for that response.')
    return session.invoke(Command(resume=response))


def submit_information(session, packet, references, notes):
    provided = parse_object(packet)
    try:
        refs = json.loads(references or '[]')
    except ValueError as error:
        raise ValueError('Document references must be a JSON list or object.') from error
    valid = (isinstance(refs, list) and all(isinstance(x, str) for x in refs)) or (
        isinstance(refs, dict) and all(isinstance(v, list) and all(isinstance(x, str) for x in v) for v in refs.values()))
    if not valid:
        raise ValueError('Use a list of reference IDs or a finding-ID to list mapping.')
    return resume_case(session, {'provided_information': provided, 'document_references': refs,
                                'notes': notes}, 'INFORMATION_COLLECTION')


def submit_review(session, decision, notes, conditions):
    import re
    if re.search(r'\[[^\]]+\]', (notes or '') + (conditions or '')):
        raise ValueError('Replace the bracketed sample prompts with your own evidence, reasoning and conditions before submitting.')
    return resume_case(session, {'decision': decision, 'notes': notes,
        'conditions': [line.strip() for line in conditions.splitlines() if line.strip()]}, 'HUMAN_REVIEW')


def view(session):
    result = session.result
    pending = redact_direct_identifiers(session.pending or {})
    report = build_safe_checkpoint_view(result, include_details=True)
    report['app_build'] = BUILD_ID
    # Provider error text can contain request details; keep it out of the browser.
    report.pop('memo_validation_errors', None)
    # Keep the review visible while excluding provider error bodies.
    def safe_critic(item):
        return {key: value for key, value in item.items() if key not in {'error', 'phase_cache'}} if isinstance(item, dict) else item
    report['critic_result'] = safe_critic(report.get('critic_result'))
    report['critic_history'] = [safe_critic(item) for item in report.get('critic_history', [])]
    pending['critic_result'] = safe_critic(pending.get('critic_result'))
    pending['critic_history'] = [safe_critic(item) for item in pending.get('critic_history', [])]
    analyses = {name: redact_direct_identifiers(result.get(f'{name}_analysis') or 'Pending')
                for name in ('credit', 'income', 'asset', 'collateral')}
    return report, pending, analyses
