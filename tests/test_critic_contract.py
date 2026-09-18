from underwriting.critic_contract import correction_errors
from underwriting.presentation import dashboard


def issue():
    return {'affected_agents': ['credit'], 'report_quote': 'No late payments.',
            'evidence_path': 'sanitized_data.credit_history.late_payments_12mo',
            'evidence_value': '1', 'description': 'Report says no late payments but one is recorded.',
            'feedback': 'Report the one recent late payment and its explanation condition.'}


def test_correction_requires_real_quote_and_exact_evidence():
    state = {'credit_analysis': 'No late payments.', 'sanitized_data': {'credit_history': {'late_payments_12mo': 1}}}
    assert correction_errors([issue()], state) == []
    assert correction_errors([{**issue(), 'report_quote': 'Invented quote'}], state)
    assert correction_errors([{**issue(), 'evidence_value': '0'}], state)
    assert correction_errors([{**issue(), 'evidence_path': 'sanitized_data.nonexistent'}], state)


def test_exhaustion_banner_explains_missing_recommendation():
    state = {'workflow_status': 'PENDING_HUMAN_REVIEW', 'pending_items': [{'type': 'CORRECTION_RETRY_EXHAUSTED'}]}
    html = dashboard(state, {'interrupt_type': 'HUMAN_REVIEW'})
    assert 'AI recommendation blocked' in html
    assert 'No AI recommendation was produced' in html
    assert 'Not available yet' not in html


def test_catalog_resolves_case_two_evidence_without_model_json_encoding():
    from underwriting.critic_contract import evidence_catalog, bind_correction_evidence
    state = {
        'income_analysis': 'There are unexplained employment gaps.',
        'sanitized_data': {
            'expected_decision': 'CONDITIONAL_APPROVAL',
            'employment': {'gap_explanation': '3-month gap documented with offer letter.'},
            'assets': {'recent_deposits': [{'verification_status': 'PENDING', 'amount': 9500}]},
            'property': {'repair_classification': 'MINOR', 'repair_holdback_status': 'APPROVED'},
        },
    }
    catalog = evidence_catalog(state)
    assert not any('expected_decision' in e['path'] for e in catalog)
    for entry in catalog:
        correction = {
            'affected_agents': ['income'], 'report_quote': state['income_analysis'],
            'description': 'Correct the claim against the cited evidence.',
            'feedback': 'Use the supplied evidence.', 'evidence_id': entry['evidence_id'],
            'evidence_path': 'fabricated.path', 'evidence_value': 'fabricated value',
        }
        assert bind_correction_evidence([correction], catalog) == []
        assert correction_errors([correction], state) == []
        assert correction['evidence_path'] == entry['path']
    correction['report_quote'] = 'An invented quote'
    assert correction_errors([correction], state)


def test_unknown_catalog_reference_cannot_use_forged_path():
    from underwriting.critic_contract import evidence_catalog, bind_correction_evidence
    state = {'sanitized_data': {'credit_history': {'late_payments_12mo': 1}}}
    correction = {**issue(), 'evidence_id': 'E9999'}
    assert bind_correction_evidence([correction], evidence_catalog(state))
    assert 'evidence_path' not in correction
    assert 'evidence_value' not in correction


def test_report_ids_resolve_exact_text_and_reject_wrong_owner_or_old_ids():
    from underwriting.critic_contract import report_catalog, bind_report_excerpts
    state = {'asset_analysis': 'Deposit is pending.\nDocumentation remains outstanding.'}
    catalog = report_catalog(state)
    correction = {'affected_agents': ['asset'], 'report_excerpt_id': catalog[1]['report_excerpt_id'],
                  'required_change': 'Clarify the source.', 'report_quote': 'Invented quote'}
    assert bind_report_excerpts([correction], catalog) == []
    assert correction['report_quote'] == 'Documentation remains outstanding.'
    correction['affected_agents'] = ['credit']
    assert bind_report_excerpts([correction], catalog)
    assert 'report_quote' not in correction
    correction['report_excerpt_id'] = 'UNKNOWN'
    assert bind_report_excerpts([correction], catalog)


def test_confirmation_without_action_cannot_be_a_correction():
    from underwriting.critic_contract import report_catalog, bind_report_excerpts
    catalog = report_catalog({'asset_analysis': 'Deposit remains unverified.'})
    correction = {'affected_agents': ['asset'], 'report_excerpt_id': catalog[0]['report_excerpt_id'],
                  'required_change': '   ', 'feedback': 'The report correctly identifies sourcing requirements.'}
    assert any('confirmed_observations' in e for e in bind_report_excerpts([correction], catalog))
