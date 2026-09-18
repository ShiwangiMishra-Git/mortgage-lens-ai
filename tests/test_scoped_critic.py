import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from pydantic import ValidationError
from underwriting import engine, service
from underwriting.critic_review import (phase_schema, phase_errors, correction_relevance_errors,
                                       CorrectionVerification, EvidenceNeedVerification, derive_assessment, classify_evidence_requests, review_reports)
from underwriting.critic_contract import bind_report_excerpts, report_catalog
from test_app import FakeModel, offline, sample


def catalog_from(messages, heading, end):
    return json.loads(messages[1].content.split(heading + ':\n')[1].split('\n\n' + end + ':')[0])


def test_exact_case_two_response_has_wrong_deposit_and_invalid_excerpt():
    saved = json.loads((Path(__file__).parent / 'fixtures/case2_critic_failure.json').read_text())
    issues = saved['latest_review']['cross_agent_issues']
    state = {'sanitized_data': {'assets': {'recent_deposits': [
        {'amount': 8000, 'date': '2024-12-20'}, {'amount': 9500, 'date': '2024-11-15'}]}}}
    errors = correction_relevance_errors(issues, state, [])
    assert any('different deposits' in e for e in errors)
    # The saved collateral ID is not one of the exact allowed IDs, not a typo to auto-correct.
    excerpts = [{'report_excerpt_id': 'COLLATERAL-0041', 'source_agent': 'collateral', 'text': 'Repairs remain required.'}]
    assert bind_report_excerpts([issues[2]], excerpts)
    # This fixture also captures a request to repeat what the quote already says.
    assert issues[1]['report_quote'] == 'A letter of explanation for the recent late payment is required to clarify the circumstances surrounding it.'


def test_dynamic_schema_restricts_reference_choices():
    excerpts = [{'report_excerpt_id': 'ASSET-0001', 'source_agent': 'asset', 'text': 'Pending.'}]
    evidence = [{'evidence_id': 'E0001', 'path': 'sanitized_data.assets', 'value': {}}]
    schema = phase_schema('asset', excerpts, evidence, engine.CrossAgentIssue, engine.StructuredCriticResult)
    issue = {'affected_agents': ['asset'], 'description': 'Error', 'feedback': 'Correct it',
             'required_change': 'Correct it', 'report_excerpt_id': 'COLLATER-0041', 'evidence_id': 'E0001'}
    with pytest.raises(ValidationError):
        schema(review_summary='Error', cross_agent_issues=[issue])
    issue['report_excerpt_id'] = 'ASSET-0001'
    issue['evidence_id'] = 'E9999'
    with pytest.raises(ValidationError):
        schema(review_summary='Error', cross_agent_issues=[issue])


def test_scoped_reviews_then_cross_agent_check_receive_correct_context(offline, monkeypatch):
    phases = []
    class RecordingModel(FakeModel):
        def with_structured_output(self, schema):
            phase = getattr(schema, 'review_phase', None)
            if phase:
                def review(messages):
                    phases.append(phase)
                    evidence = catalog_from(messages, 'EVIDENCE CATALOG', 'AMBIGUOUS FINDINGS')
                    if phase == 'credit':
                        assert not any(e['path'].startswith('sanitized_data.assets') for e in evidence)
                    if phase == 'asset':
                        assert any(e['path'].startswith('sanitized_data.assets') for e in evidence)
                        assert not any(e['path'].startswith('sanitized_data.credit_history') for e in evidence)
                    return schema(review_summary='No material error.')
                return SimpleNamespace(invoke=review)
            return super().with_structured_output(schema)
    monkeypatch.setattr(engine, 'get_model', lambda: RecordingModel())
    run = service.start_case(sample(0), require_reviewer_decision=True)
    assert phases == ['credit', 'income', 'asset', 'collateral', 'cross_agent']
    assert run.result['critic_result']['status'] == 'PASSED'


def test_redundant_correction_retries_critic_not_specialists(offline, monkeypatch):
    class RedundantModel(FakeModel):
        def with_structured_output(self, schema):
            if getattr(schema, 'review_phase', None) == 'credit':
                def review(messages):
                    evidence = catalog_from(messages, 'EVIDENCE CATALOG', 'AMBIGUOUS FINDINGS')
                    return schema(review_summary='Repeat the report.', cross_agent_issues=[{
                        'affected_agents': ['credit'], 'description': 'Report is correct but should repeat its conclusion.',
                        'report_excerpt_id': 'CREDIT-0001', 'required_change': 'Repeat the conclusion.',
                        'evidence_id': evidence[0]['evidence_id'], 'feedback': 'Emphasize it.'}])
                return SimpleNamespace(invoke=review)
            if schema is CorrectionVerification:
                return SimpleNamespace(invoke=lambda messages: schema(assessments=[{
                    'correction_index': 0, 'verdict': 'REDUNDANT', 'already_satisfied': True, 'material_error': '', 'reason': 'The requested information is already present.'}]))
            return super().with_structured_output(schema)
    monkeypatch.setattr(engine, 'get_model', lambda: RedundantModel())
    run = service.start_case(sample(0))
    assert run.result['pending_items'] == [{'type': 'CRITIC_FAILURE'}]
    assert all(n == 0 for n in run.result['specialist_retry_counts'].values())
    assert not run.result.get('final_decision')
    assert 'REDUNDANT' in run.result['critic_result']['validation_errors'][0]


def test_cross_agent_conflict_has_two_quotes_and_only_wrong_owner_is_corrected(offline, monkeypatch):
    run = service.start_case(sample(0), require_reviewer_decision=True)
    state = dict(run.result)
    state['credit_analysis'] = 'No employment gap is recorded.'
    state['income_analysis'] = 'A three-month employment gap is documented.'
    state['sanitized_data'] = {**state['sanitized_data'], 'employment': {'gap_explanation': 'Three-month documented gap.'}}
    class ConflictModel(FakeModel):
        def with_structured_output(self, schema):
            if getattr(schema, 'review_phase', None) == 'cross_agent':
                def review(messages):
                    evidence = catalog_from(messages, 'EVIDENCE CATALOG', 'AMBIGUOUS FINDINGS')
                    return schema(review_summary='Reports contradict about the same employment gap.', cross_agent_issues=[{
                        'affected_agents': ['credit'], 'description': 'Credit denies the gap documented in income.',
                        'report_excerpt_id': 'CREDIT-0001', 'counterpart_excerpt_id': 'INCOME-0002',
                        'shared_fact': 'Borrower employment gap in the supplied history',
                        'required_change': 'Acknowledge the documented gap.', 'feedback': 'Use supplied employment evidence.',
                        'evidence_id': next(e['evidence_id'] for e in evidence if e['path'] == 'sanitized_data.employment.gap_explanation')}])
                return SimpleNamespace(invoke=review)
            return super().with_structured_output(schema)
    monkeypatch.setattr(engine, 'get_model', lambda: ConflictModel())
    result = engine.structured_hitl_critic_node(state)['critic_result']
    assert result['status'] == 'CORRECTIONS_REQUIRED'
    issue = result['cross_agent_issues'][0]
    assert issue['affected_agents'] == ['credit']
    assert issue['counterpart_agent'] == 'income'
    assert issue['counterpart_quote'] == state['income_analysis']
    assert result['correction_assessments'][0]['verdict'] == 'VALID_CORRECTION'


def test_missing_cross_agent_evidence_escalates_without_ai_decision(offline, monkeypatch):
    class MissingModel(FakeModel):
        def with_structured_output(self, schema):
            if schema is EvidenceNeedVerification:
                return SimpleNamespace(invoke=lambda messages: schema(assessments=[{'request_index': 0, 'verdict': 'PRE_DECISION', 'condition_id': '', 'reason': 'Required to resolve eligibility.'}]))
            if getattr(schema, 'review_phase', None) == 'cross_agent':
                return SimpleNamespace(invoke=lambda messages: schema(
                    new_decision_evidence=[{'evidence_id': 'E0001', 'description': 'Obtain verification resolving conflicting source claims.', 'why_before_decision': 'Cannot assess eligibility without resolving the conflict.'}],
                    review_summary='Evidence cannot resolve the discrepancy.'))
            return super().with_structured_output(schema)
    monkeypatch.setattr(engine, 'get_model', lambda: MissingModel())
    run = service.start_case(sample(0))
    assert run.result['critic_result']['status'] == 'MATERIAL_EVIDENCE_REQUIRED'
    assert run.result['pending_items'][0]['type'] == 'CRITIC_EVIDENCE_REQUIRED'
    assert run.pending['interrupt_type'] == 'HUMAN_REVIEW'
    assert not run.result.get('final_decision')


def test_assessment_is_derived_from_content_not_model_label():
    review = {'assessment': 'CONSISTENT', 'review_summary': 'No errors.',
              'cross_agent_issues': [{'affected_agents': ['credit']}], 'ambiguity_reviews': []}
    assert derive_assessment(review) == 'MATERIAL_ERROR'
    review['missing_information'] = ['New eligibility evidence']
    assert derive_assessment(review) == 'MISSING_INFORMATION'


def test_same_owner_pair_and_multiple_owners_rejected_by_schema():
    entries = [
        {'report_excerpt_id': 'COLLATERAL-0038', 'source_agent': 'collateral', 'text': 'Project approval missing.'},
        {'report_excerpt_id': 'COLLATERAL-0037', 'source_agent': 'collateral', 'text': 'Repairs required.'},
        {'report_excerpt_id': 'ASSET-0029', 'source_agent': 'asset', 'text': 'Deposit sourcing required.'},
    ]
    schema = phase_schema('cross_agent', entries, [{'evidence_id': 'E0115'}], engine.CrossAgentIssue, engine.StructuredCriticResult)
    saved = json.loads((Path(__file__).parent / 'fixtures/case2_phase_failure.json').read_text())
    issue = saved['latest_review']['cross_agent_issues'][0]
    with pytest.raises(ValidationError):
        schema(review_summary='Review', cross_agent_issues=[issue])
    issue = {**issue, 'counterpart_excerpt_id': 'ASSET-0029', 'affected_agents': ['asset', 'collateral']}
    with pytest.raises(ValidationError):
        schema(review_summary='Review', cross_agent_issues=[issue])
    assert 'assessment' not in schema.model_fields
    assert 'missing_information' not in schema.model_fields


def test_condition_reference_cannot_become_predecision_blocker():
    state = {'final_findings': [{'finding_id': 'ASSET-D001', 'source_agent': 'asset',
                                'finding_type': 'CONDITION', 'description': 'Source the deposit.'}]}
    review = {'new_decision_evidence': [{'evidence_id': 'E0001', 'description': 'Need source documents.',
                                        'why_before_decision': 'Source must be verified.'}]}
    catalog = [{'evidence_id': 'E0001', 'path': 'final_findings.0.description', 'value': 'Source the deposit.'}]
    def forbidden(*args):
        raise AssertionError('Known condition must be resolved deterministically')
    assert classify_evidence_requests(review, state, catalog, None, forbidden) == []
    assert review['closing_conditions'] == ['ASSET-D001']
    assert review['missing_information'] == []
    assert derive_assessment(review) == 'CONSISTENT'


def test_raw_evidence_request_equivalent_to_condition_is_kept_as_condition():
    state = {'final_findings': [{'finding_id': 'ASSET-D001', 'finding_type': 'CONDITION'}]}
    review = {'new_decision_evidence': [{'evidence_id': 'E0001', 'description': 'Provide deposit documents.',
                                        'why_before_decision': 'Deposit pending.'}]}
    catalog = [{'evidence_id': 'E0001', 'path': 'sanitized_data.assets.recent_deposits.1.verification_status', 'value': 'PENDING'}]
    model = SimpleNamespace(with_structured_output=lambda schema: schema)
    def invoke(schema, messages):
        return schema(assessments=[{'request_index': 0, 'verdict': 'EXISTING_CONDITION',
                                   'condition_id': 'ASSET-D001', 'reason': 'This is already a validated sourcing condition.'}])
    assert classify_evidence_requests(review, state, catalog, model, invoke) == []
    assert review['missing_information'] == []
    assert review['closing_conditions'] == ['ASSET-D001']


def test_assigned_ambiguity_is_not_duplicated_as_unstructured_blocker():
    state = {'final_findings': [{'finding_id': 'COLLATERAL-A001', 'finding_type': 'AMBIGUOUS'}]}
    review = {'ambiguity_reviews': [{'finding_id': 'COLLATERAL-A001', 'outcome': 'MATERIAL_EVIDENCE_REQUIRED'}],
              'new_decision_evidence': [{'evidence_id': 'E0001', 'description': 'Repair assessment.', 'why_before_decision': 'Safety unknown.'}]}
    catalog = [{'evidence_id': 'E0001', 'path': 'final_findings.0.finding_id', 'value': 'COLLATERAL-A001'}]
    assert classify_evidence_requests(review, state, catalog, None, None) == []
    assert review['missing_information'] == []
    assert derive_assessment(review) == 'MISSING_INFORMATION'


def test_obsolete_response_fields_are_rejected_not_silently_ignored():
    schema = phase_schema('credit', [], [], engine.CrossAgentIssue, engine.StructuredCriticResult)
    with pytest.raises(ValidationError):
        schema(review_summary='Evidence missing.', missing_information=['Old field'])
    with pytest.raises(ValidationError):
        schema(review_summary='Review.', assessment='CONSISTENT')


def test_case_two_conditions_do_not_block_structured_property_evidence_collection(offline, monkeypatch):
    class CaseTwoModel(FakeModel):
        def with_structured_output(self, schema):
            phase = getattr(schema, 'review_phase', None)
            if phase in ('collateral', 'asset'):
                def review(messages):
                    if phase == 'asset':
                        evidence = catalog_from(messages, 'EVIDENCE CATALOG', 'AMBIGUOUS FINDINGS')
                        entry = next(e for e in evidence if e['path'].startswith('final_findings.') and e['path'].endswith('.description'))
                        return schema(review_summary='Deposit sourcing remains a closing condition.',
                                      new_decision_evidence=[{'evidence_id': entry['evidence_id'],
                                                             'description': 'Source the deposit.',
                                                             'why_before_decision': 'Documentation pending.'}])
                    ambiguities = catalog_from(messages, 'AMBIGUOUS FINDINGS', 'REPORT EXCERPT CATALOG')
                    return schema(review_summary='Property judgment requires supporting evidence.', ambiguity_reviews=[{
                        'finding_id': a['finding_id'], 'source_agent': 'collateral',
                        'outcome': 'MATERIAL_EVIDENCE_REQUIRED', 'issue_type': 'MATERIAL_JUDGMENT_REQUIRED',
                        'feedback': 'Provide repair classification and holdback evidence.',
                        'affected_agents': ['collateral']} for a in ambiguities])
                return SimpleNamespace(invoke=review)
            return super().with_structured_output(schema)
    monkeypatch.setattr(engine, 'get_model', lambda: CaseTwoModel())
    run = service.start_case(sample(1))
    assert run.result['critic_result']['status'] == 'MATERIAL_EVIDENCE_REQUIRED'
    assert run.result['critic_result']['unresolved_review_items'] == []
    assert run.pending['interrupt_type'] == 'INFORMATION_COLLECTION'
    assert not run.result.get('final_decision')
    asset_phase = next(p for p in run.result['critic_result']['phase_reviews'] if p['phase'] == 'asset')
    assert asset_phase['assessment'] == 'CONSISTENT'
    assert asset_phase['closing_conditions']


def test_latest_live_response_cannot_reclassify_governed_findings_or_compare_unrelated_facts():
    from underwriting.critic_review import same_fact_errors, governed_finding, retain_policy_ambiguities
    saved = json.loads((Path(__file__).parent / 'fixtures/case2_finding_reclassification.json').read_text())['latest_review']
    for issue in saved['cross_agent_issues'][1:]:
        assert same_fact_errors(issue)  # Condo approval vs credit score.
    findings = [
        {'finding_id': 'ASSET-D001', 'finding_code': 'LARGE_DEPOSIT_DOCUMENTATION_REQUIRED', 'finding_type': 'CONDITION'},
        {'finding_id': 'COLLATERAL-I001', 'finding_code': 'CONDO_PROJECT_STATUS_REQUIRED', 'finding_type': 'INFORMATION_GAP'},
    ]
    state = {'final_findings': findings, 'sanitized_data': {
        'employment': {'monthly_income': 9500},
        'assets': {'recent_deposits': [{'amount': 8000, 'verification_status': 'VERIFIED', 'document_reference': 'DOC'},
                                      {'amount': 9500, 'verification_status': 'PENDING', 'document_reference': ''}]}}}
    for entry, expected in [
        ({'evidence_id': 'E0015', 'path': 'sanitized_data.assets.recent_deposits.1.verification_status'}, 'CONDITION'),
        ({'evidence_id': 'E0114', 'path': 'final_findings.1.required_information.0.field'}, 'INFORMATION_GAP'),
        ({'evidence_id': 'E0067', 'path': 'sanitized_data.property.condo_project_status'}, 'INFORMATION_GAP')]:
        assert governed_finding(entry, state)['finding_type'] == expected
        review = {'new_decision_evidence': [{'evidence_id': entry['evidence_id'], 'description': 'Existing requirement', 'why_before_decision': 'Model claims blocker'}]}
        assert classify_evidence_requests(review, state, [entry], None, None) == []
        assert review['missing_information'] == []
        assert review['governed_evidence_requests'][0]['finding_type'] == expected
    review = {'ambiguity_reviews': []}
    retain_policy_ambiguities(review, [{'finding_id': 'COLLATERAL-A001', 'source_agent': 'collateral', 'finding_code': 'PROPERTY_REPAIR_JUDGMENT_REQUIRED'}])
    assert review['ambiguity_reviews'][0]['review_origin'] == 'deterministic_policy'
    assert derive_assessment(review) == 'MISSING_INFORMATION'


def test_same_fact_gate_handles_windows_and_real_conflicts():
    from underwriting.critic_review import same_fact_errors
    assert same_fact_errors({'report_quote': 'One late payment in 12 months.', 'counterpart_quote': 'Two late payments in 24 months.'})
    assert same_fact_errors({'report_quote': '$8,000 deposit on 2024-12-20 verified.', 'counterpart_quote': '$9,500 deposit on 2024-11-15 pending.'})
    assert same_fact_errors({'report_quote': 'No employment gap is recorded.', 'counterpart_quote': 'A three-month employment gap is documented.'}) == []
    assert same_fact_errors({'report_quote': '$9,500 deposit on 2024-11-15 verified.', 'counterpart_quote': '$9,500 deposit on 2024-11-15 pending.'}) == []


def test_failed_critic_does_not_block_known_policy_evidence_collection(offline, monkeypatch):
    class FailingModel(FakeModel):
        def with_structured_output(self, schema):
            if getattr(schema, 'review_phase', None):
                raise RuntimeError('Synthetic Critic failure')
            return super().with_structured_output(schema)
    monkeypatch.setattr(engine, 'get_model', lambda: FailingModel())
    run = service.start_case(sample(1))
    assert run.result['critic_result']['status'] == 'FAILED'
    assert run.pending['interrupt_type'] == 'INFORMATION_COLLECTION'
    assert not run.result.get('final_decision')
    assert any(p['finding_id'] == 'COLLATERAL-I001' for p in run.result['pending_items'])
    assert any(p['finding_id'] == 'COLLATERAL-A001' for p in run.result['pending_items'])


@pytest.mark.parametrize('field', ['amount', 'date', 'description', 'verification_status', 'document_reference'])
def test_outstanding_deposit_identity_fields_keep_existing_condition(field):
    from underwriting.critic_review import governed_finding
    condition = {'finding_id': 'ASSET-D001', 'source_agent': 'asset', 'finding_type': 'CONDITION',
                 'finding_code': 'LARGE_DEPOSIT_DOCUMENTATION_REQUIRED'}
    state = {'sanitized_data': {'employment': {'monthly_income': 9500}, 'assets': {'recent_deposits': [
        {'amount': 8000, 'date': '2024-12-20', 'description': 'Bonus', 'verification_status': 'VERIFIED', 'document_reference': 'DOC-1'},
        {'amount': 9500, 'date': '2024-11-15', 'description': 'Regular salary', 'verification_status': 'PENDING', 'document_reference': ''}]}},
        'final_findings': [condition]}
    entry = {'evidence_id': 'E1', 'path': f'sanitized_data.assets.recent_deposits.1.{field}'}
    review = {'new_decision_evidence': [{'evidence_id': 'E1', 'description': 'Source the $9,500 deposit.', 'why_before_decision': 'Source unknown.'}]}
    def forbidden(*args): raise AssertionError('Do not ask a model to reclassify a known condition.')
    assert classify_evidence_requests(review, state, [entry], None, forbidden) == []
    assert review['closing_conditions'] == ['ASSET-D001']
    assert not review['missing_information']
    # The verified deposit is a different entity; do not attach its requests to this condition.
    assert governed_finding({'path': f'sanitized_data.assets.recent_deposits.0.{field}'}, state) is None


def test_large_cross_agent_schema_stays_within_provider_enum_budget():
    from langchain_core.utils.function_calling import convert_to_openai_function
    excerpts = [{'report_excerpt_id': f'R{i}', 'source_agent': ('credit', 'income', 'asset', 'collateral')[i % 4],
                 'text': f'Claim {i}.'} for i in range(42)]
    evidence = [{'evidence_id': f'E{i}'} for i in range(200)]
    schema = phase_schema('cross_agent', excerpts, evidence, engine.CrossAgentIssue, engine.StructuredCriticResult)
    def enum_count(value):
        if isinstance(value, dict):
            return len(value.get('enum', [])) + sum(enum_count(v) for v in value.values())
        if isinstance(value, list): return sum(enum_count(v) for v in value)
        return 0
    # Count the wire-format schema, not Pydantic's compact $ref representation.
    assert enum_count(convert_to_openai_function(schema)) < 1000
    issue = {'affected_agents': ['credit'], 'report_excerpt_id': 'R0', 'counterpart_excerpt_id': 'R1',
             'evidence_id': 'E199', 'shared_fact': 'Shared fact', 'description': 'Contradiction',
             'required_change': 'Correct fact', 'feedback': 'Use evidence'}
    assert schema(review_summary='Review', cross_agent_issues=[issue])
    with pytest.raises(ValidationError):
        schema(review_summary='Review', cross_agent_issues=[{**issue, 'counterpart_excerpt_id': 'R4'}])
    with pytest.raises(ValidationError):
        schema(review_summary='Review', cross_agent_issues=[{**issue, 'affected_agents': ['income']}])
