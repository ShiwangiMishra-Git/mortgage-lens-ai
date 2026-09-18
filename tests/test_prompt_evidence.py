"""Regression checks for case facts previously omitted from specialist inputs."""
from underwriting.prompts import build_credit_user_prompt, build_collateral_user_prompt


def test_credit_receives_processing_error_context():
    notes = 'One 30-day late payment: payment processing error, resolved.'
    prompt = build_credit_user_prompt('', {'credit_history': {
        'credit_notes': notes, 'late_payments_12mo': 1, 'late_payments_24mo': 2}}, '')
    assert notes in prompt
    assert 'Late Payments (24mo): 2' in prompt


def test_collateral_receives_updated_evidence_on_each_call():
    case = {'property': {'condo_project_status': None,
                        'repair_classification': None, 'repair_holdback_status': None}}
    before = build_collateral_user_prompt('', case, '')
    assert 'Condo Project Status: None' in before
    case['property'].update(condo_project_status='APPROVED',
                            repair_classification='MINOR', repair_holdback_status='APPROVED')
    after = build_collateral_user_prompt('', case, '')
    assert 'Condo Project Status: APPROVED' in after
    assert 'Repair Classification: MINOR' in after
    assert 'Repair Holdback Status: APPROVED' in after
