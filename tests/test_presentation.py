import json
from underwriting.presentation import dashboard, active_workspace, evidence_rows, reference_payload


def test_separate_recommendation_and_unsubmitted_decision():
    state = {'case_id': 'CASE-1', 'final_decision': 'APPROVED', 'human_decision': 'DENIED', 'human_review_completed': False}
    text = dashboard(state, {'interrupt_type': 'HUMAN_REVIEW'})
    assert 'AI RECOMMENDATION' in text and 'UNDERWRITER DECISION' in text
    assert 'Not submitted' in text and 'Not finalized' in text
    assert 'Waiting for the underwriter' in text
    assert active_workspace(state, {'interrupt_type': 'HUMAN_REVIEW'}) == 'review'


def test_evidence_and_completion_open_the_correct_workspace():
    pending = {'interrupt_type': 'INFORMATION_COLLECTION', 'pending_items': [{'finding_id': 'INCOME-1', 'source_agent': 'income', 'required_information': [{'field_or_evidence': 'employment.monthly_income', 'description': 'Verified income', 'why_required': 'Capacity calculation'}]}]}
    assert active_workspace({}, pending) == 'evidence'
    assert evidence_rows(pending)[0] == ['INCOME-1', 'income', 'employment.monthly_income', 'Verified income', 'Capacity calculation']
    assert active_workspace({'workflow_status': 'COMPLETED'}, {}) == 'memo'


def test_reference_input_supports_single_and_multiple_findings():
    assert json.loads(reference_payload('PAY-1\nPAY-2')) == ['PAY-1', 'PAY-2']
    assert json.loads(reference_payload('INCOME-1: PAY-1\nASSET-1: BANK-1')) == {'INCOME-1': ['PAY-1'], 'ASSET-1': ['BANK-1']}


def test_dashboard_escapes_case_identifier():
    assert '<script>' not in dashboard({'case_id': '<script>alert(1)</script>'})


def test_findings_report_escapes_user_supplied_content():
    from underwriting.presentation import findings_report
    markup = findings_report({'case_id': 'CASE-2', 'conditions': [{
        'description': '<script>alert(1)</script>',
        'evidence': '<img src=x onerror=alert(1)>',
        'policy_reference': '<b>Policy</b>',
    }]})
    assert '<script>' not in markup
    assert '<img' not in markup
    assert '&lt;script&gt;' in markup
    assert '&lt;b&gt;Policy&lt;/b&gt;' in markup
    assert 'Conditions to clear' in markup
