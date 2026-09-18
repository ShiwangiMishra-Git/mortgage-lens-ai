import json
from copy import deepcopy
from types import SimpleNamespace
import pytest
from underwriting import engine, service
from underwriting.critic_review import CorrectionVerification


class FakeModel:
    def with_structured_output(self, schema):
        if schema is engine.StructuredSpecialistResult:
            return SimpleNamespace(invoke=lambda messages: schema(analysis='Synthetic test analysis.', findings=[]))
        if schema is CorrectionVerification:
            return SimpleNamespace(invoke=lambda messages: schema(assessments=[{'correction_index': i['correction_index'], 'verdict': 'VALID_CORRECTION', 'already_satisfied': False, 'material_error': 'Synthetic factual error.', 'reason': 'Synthetic verifier confirms a necessary correction.'} for i in json.loads(messages[1].content)['proposed_corrections']]))
        if issubclass(schema, engine.StructuredCriticResult):
            return SimpleNamespace(invoke=lambda messages: schema(review_summary='Report checked against evidence; no corrections required.'))
        raise AssertionError('Unexpected schema')

    def invoke(self, messages):
        return SimpleNamespace(content='No compensable risk flags were validated.')


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(service, 'require_configuration', lambda: None)
    monkeypatch.setattr(service, 'get_policy_store', lambda: object())
    monkeypatch.setattr(engine, 'get_policy_store', lambda: object())
    monkeypatch.setattr(engine, 'retrieve_relevant_policies', lambda *args: 'Synthetic policy context')
    monkeypatch.setattr(engine, 'get_model', lambda: FakeModel())


def sample(index):
    return json.dumps(service.CASES[index])


def test_straight_through_real_graph_and_session_isolation(offline):
    a = service.start_case(sample(0))
    b = service.start_case(sample(0))
    assert a.result['authoritative_decision'] == 'APPROVED'
    assert a.result['workflow_status'] == 'COMPLETED'
    assert a.pending is None
    assert a.config != b.config
    assert a.graph.checkpointer is not b.graph.checkpointer
    report, pending, analyses = service.view(a)
    assert len(analyses) == 4
    assert 'applicant_data' not in report
    with pytest.raises(ValueError, match='not waiting'):
        service.submit_review(a, 'APPROVED', 'Review', '')


def test_real_review_interrupt_rejects_empty_notes_then_resumes(offline):
    run = service.start_case(sample(5))
    assert run.pending['interrupt_type'] == 'HUMAN_REVIEW'
    service.submit_review(run, 'APPROVED', '', '')
    assert run.pending['validation_errors']
    service.submit_review(run, 'APPROVED', 'Reviewed the compensating factors and verified evidence.', '')
    assert run.result['authoritative_decision'] == 'APPROVED'
    assert run.result['workflow_status'] == 'COMPLETED'


def test_real_income_evidence_interrupt_and_resume(offline):
    case = deepcopy(service.CASES[0])
    case['employment']['monthly_income'] = 0
    run = service.start_case(json.dumps(case))
    assert run.pending['interrupt_type'] == 'INFORMATION_COLLECTION'
    packet = deepcopy(run.pending['packet_template'])
    packet['employment']['monthly_income'] = service.CASES[0]['employment']['monthly_income']
    service.submit_information(run, json.dumps(packet), '["SYNTHETIC-PAYSTUB-001"]', 'Verified synthetic income.')
    assert run.result['workflow_status'] == 'COMPLETED'
    assert run.result['authoritative_decision'] == 'APPROVED'


def test_missing_secret_is_actionable(monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    with pytest.raises(ValueError, match='OPENAI_API_KEY'):
        service.start_case(sample(0))


@pytest.mark.parametrize('value', ['[]', 'broken', 'null'])
def test_invalid_json_is_rejected(value):
    with pytest.raises(ValueError):
        service.parse_object(value)


def test_ui_builds_without_api_key(monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    import app
    assert len(app.demo.blocks) > 20


def test_review_every_case_pauses_before_finalizing(offline):
    run = service.start_case(sample(0), require_reviewer_decision=True)
    assert run.pending['interrupt_type'] == 'HUMAN_REVIEW'
    assert run.result['final_decision'] == 'APPROVED'
    assert not run.result.get('authoritative_decision')
    service.submit_review(run, 'CONDITIONAL_APPROVAL',
                          'Reviewer requires an updated employment verification before closing.',
                          'Obtain current employment verification before closing.')
    assert run.result['authoritative_decision'] == 'CONDITIONAL_APPROVAL'
    assert run.result['human_review_completed']


def test_sample_draft_does_not_submit_or_change_case(offline):
    from underwriting.reviewer import sample_text, review_context
    run = service.start_case(sample(0), require_reviewer_decision=True)
    before = deepcopy(run.result)
    notes, conditions = sample_text('APPROVED')
    assert 'YOUR ACTION IS REQUIRED' in review_context(run)
    with pytest.raises(ValueError, match='bracketed'):
        service.submit_review(run, 'APPROVED', notes, conditions)
    assert run.result == before
    assert run.pending['interrupt_type'] == 'HUMAN_REVIEW'


def test_review_form_enabled_only_at_review_interrupt(offline):
    import app
    run = service.start_case(sample(0), require_reviewer_decision=True)
    rendered = app.render(run)
    assert len(rendered) == 22
    assert rendered[14]['interactive'] is True
    service.submit_review(run, 'APPROVED', 'Verified the supporting evidence and applicable policy.', '')
    assert app.render(run)[14]['interactive'] is False


def test_critic_runs_even_without_ambiguities(offline):
    run = service.start_case(sample(0), require_reviewer_decision=True)
    assert run.result['ambiguous_findings'] == []
    assert run.result['critic_result']['status'] == 'PASSED'
    assert len(run.result['critic_history']) == 1
    chain = run.result['reasoning_chain']
    critic_index = next(i for i, line in enumerate(chain) if line.startswith('Critic: completed'))
    decision_index = next(i for i, line in enumerate(chain) if line.startswith('Decision Agent:'))
    assert critic_index < decision_index
    report, _, _ = service.view(run)
    assert report['critic_result']['review_summary']


def test_critic_narrative_correction_reruns_specialist_then_reviews_again(offline, monkeypatch):
    class CorrectingModel(FakeModel):
        reviews = 0
        def with_structured_output(self, schema):
            if getattr(schema, 'review_phase', None) == 'asset':
                def review(messages):
                    self.reviews += 1
                    if self.reviews == 1:
                        return schema(review_summary='Asset narrative contradicts verified deposit evidence.', cross_agent_issues=[{
                            'affected_agents': ['asset'], 'description': 'Verified deposits described as unsourced.',
                            'report_excerpt_id': 'ASSET-0003', 'required_change': 'Correct the unsupported sourcing assertion.', 'evidence_id': next(e['evidence_id'] for e in json.loads(messages[1].content.split('EVIDENCE CATALOG:\n')[1].split('\n\nAMBIGUOUS FINDINGS:')[0]) if e['path'] == 'sanitized_data.assets.recent_deposits.0.verification_status'),
                            'feedback': 'Use supplied verification status and reference IDs; remove unsupported sourcing claims.'}])
                    return schema(review_summary='Corrected reports are consistent with evidence.')
                return SimpleNamespace(invoke=review)
            return super().with_structured_output(schema)
    model = CorrectingModel()
    monkeypatch.setattr(engine, 'get_model', lambda: model)
    run = service.start_case(sample(0), require_reviewer_decision=True)
    assert model.reviews == 2
    assert run.result['specialist_retry_counts']['asset'] == 1
    assert [item['status'] for item in run.result['critic_history']] == ['CORRECTIONS_REQUIRED', 'PASSED']
    assert run.pending['interrupt_type'] == 'HUMAN_REVIEW'


def test_critic_failure_cannot_silently_reach_decision(offline, monkeypatch):
    class FailedCritic(FakeModel):
        def with_structured_output(self, schema):
            if getattr(schema, 'review_phase', None) == 'credit':
                raise RuntimeError('PRIVATE-PROVIDER-ERROR')
            return super().with_structured_output(schema)
    monkeypatch.setattr(engine, 'get_model', lambda: FailedCritic())
    run = service.start_case(sample(0))
    assert run.pending['interrupt_type'] == 'HUMAN_REVIEW'
    assert run.result['pending_items'] == [{'type': 'CRITIC_FAILURE'}]
    assert not run.result.get('final_decision')
    assert len(run.result['critic_history']) == 2
    report, pending, _ = service.view(run)
    assert 'PRIVATE-PROVIDER-ERROR' not in json.dumps([report, pending])


def test_decision_rejects_missing_critic_review():
    with pytest.raises(ValueError, match='passing Critic'):
        engine.hitl_decision_agent_node({'finding_validation_complete': True})


def test_verified_deposits_have_no_invented_sourcing_condition():
    from underwriting.evidence import deposit_evidence
    from underwriting.tools import check_large_deposits
    case = service.CASES[0]
    evidence = deposit_evidence(case['assets']['recent_deposits'], case['employment']['monthly_income'])
    assert len(evidence['material']) == 3
    assert evidence['outstanding'] == []
    text = check_large_deposits.invoke({'deposits': case['assets']['recent_deposits'], 'monthly_income': case['employment']['monthly_income']})
    assert 'Outstanding deposit sourcing conditions: 0' in text
    assert text.count('Sourcing satisfied') == 3


def test_missing_reference_creates_condition_but_not_scored_risk():
    case = deepcopy(service.CASES[0])
    case['assets']['recent_deposits'][0]['document_reference'] = None
    result = engine.evaluate_underwriting_findings(case)
    views = engine.derive_final_finding_views(result['validated_findings'])
    assert any(x.get('finding_code') == 'LARGE_DEPOSIT_DOCUMENTATION_REQUIRED' for x in views['conditions'])
    assert views['risk_flags'] == []
    assert views['policy_violations'] == []


def test_critic_pass_cannot_override_verified_deposit_narrative_conflict(offline):
    state = engine.initialize_human_review_application({'case_id': 'TEST', 'applicant_data': service.CASES[0]})
    state['asset_analysis'] = 'The large deposits require additional sourcing documentation.'
    result = engine.structured_hitl_critic_node(state)
    assert result['critic_result']['status'] == 'CORRECTIONS_REQUIRED'
    assert result['critic_result']['cross_agent_issues'][0]['affected_agents'] == ['asset']


def test_critic_cannot_pass_its_own_unsupported_sourcing_claim(offline, monkeypatch):
    class InconsistentCritic(FakeModel):
        def with_structured_output(self, schema):
            if getattr(schema, 'review_phase', None) == 'credit':
                return SimpleNamespace(invoke=lambda messages: schema(review_summary='The only area requiring attention is the sourcing of large deposits. No actionable errors.'))
            return super().with_structured_output(schema)
    monkeypatch.setattr(engine, 'get_model', lambda: InconsistentCritic())
    state = engine.initialize_human_review_application({'case_id': 'TEST', 'applicant_data': service.CASES[0]})
    result = engine.structured_hitl_critic_node(state)
    assert result['critic_result']['status'] == 'FAILED'


def test_no_finding_memo_explains_scope_and_rejects_invented_deposit_concern(offline):
    run = service.start_case(sample(0))
    views = engine.derive_final_finding_views(run.result['final_findings'])
    inputs = engine.build_memo_input(run.result, 'APPROVED', 0, views)
    memo = engine.render_governed_memo(inputs, 'Large deposits require additional sourcing documentation.')
    assert 'No policy violations were validated' in memo
    assert 'No outstanding conditions were validated' in memo
    assert 'does not mean the application is risk-free' in memo
    assert engine.validate_decision_memo(memo, inputs)


@pytest.mark.parametrize('text', [
    'No additional deposit sourcing documentation is required.',
    'Deposit sourcing is satisfied by the supplied evidence.',
    'There are no outstanding deposit documentation requirements.',
])
def test_satisfied_deposit_statements_do_not_trigger_correction(text):
    from underwriting.evidence import deposit_evidence, unsupported_deposit_claim
    case = service.CASES[0]
    evidence = deposit_evidence(case['assets']['recent_deposits'], case['employment']['monthly_income'])
    assert not unsupported_deposit_claim(text, evidence)


def test_sample_editor_sanitizes_without_mutating_fixtures():
    import app
    before = deepcopy(service.CASES[0])
    displayed = json.loads(app.load_case(before['case_id']))
    assert displayed['name'] == '[NAME]'
    assert displayed['ssn'] == '[SSN]'
    assert displayed['loan'] == before['loan']
    assert displayed['assets'] == before['assets']
    assert service.CASES[0] == before


def test_memo_orders_review_and_rationale_before_findings(offline):
    run = service.start_case(sample(0), require_reviewer_decision=True)
    draft = run.result['decision_memo']
    assert 'AI recommendation (awaiting human review): APPROVED' in draft
    assert '## Human Review' not in draft
    service.submit_review(run, 'APPROVED', 'Reviewed the supplied financial evidence and applicable policy.', '')
    memo = run.result['final_reconciled_memo']
    assert memo.index('## Human Review') < memo.index('## Rationale') < memo.index('## Policy Violations')
    assert 'Human conditions: None.' in memo
    assert 'awaiting human review' not in memo
    assert run.result['memo_status'] == 'VALIDATED'


@pytest.mark.parametrize('narrative', [
    'DTI is well within acceptable limits.',
    'All deposit evidence has been verified as material.',
])
def test_memo_rejects_misleading_metric_and_deposit_wording(narrative):
    views = engine.derive_final_finding_views([])
    inputs = engine.build_memo_input({}, 'APPROVED', 0, views)
    memo = engine.render_governed_memo(inputs, narrative)
    assert engine.validate_decision_memo(memo, inputs)


def test_broad_critic_request_retries_critic_not_all_specialists(offline, monkeypatch):
    class BroadCritic(FakeModel):
        reviews = 0
        def with_structured_output(self, schema):
            if getattr(schema, 'review_phase', None) == 'credit':
                def review(messages):
                    self.reviews += 1
                    if self.reviews == 1:
                        return schema.model_construct(review_summary='Unrelated conditions conflict.', cross_agent_issues=[{
                            'affected_agents': ['credit', 'income', 'asset', 'collateral'],
                            'description': 'Late payments, employment gaps and repairs conflict.',
                            'report_excerpt_id': 'CREDIT-0001', 'required_change': 'Revise reports.',
                            'evidence_id': next(e['evidence_id'] for e in json.loads(messages[1].content.split('EVIDENCE CATALOG:\n')[1].split('\n\nAMBIGUOUS FINDINGS:')[0]) if e['path'] == 'sanitized_data.credit_score'),
                            'feedback': 'Revise all reports.'}])
                    assert 'name exactly one specialist' in messages[1].content
                    return schema(review_summary='Independent concerns are not contradictions; no report correction is needed.')
                return SimpleNamespace(invoke=review)
            return super().with_structured_output(schema)
    model = BroadCritic()
    monkeypatch.setattr(engine, 'get_model', lambda: model)
    run = service.start_case(sample(0), require_reviewer_decision=True)
    assert model.reviews == 2
    assert all(count == 0 for count in run.result['specialist_retry_counts'].values())
    assert run.result['critic_result']['status'] == 'PASSED'
    assert run.result['final_decision'] == 'APPROVED'


def test_unknown_critic_evidence_blocks_decision_and_audits_failure(offline, monkeypatch):
    class InvalidEvidenceModel(FakeModel):
        def with_structured_output(self, schema):
            if getattr(schema, 'review_phase', None) == 'income':
                return SimpleNamespace(invoke=lambda messages: schema.model_construct(
                    review_summary='A report needs correction.', cross_agent_issues=[{
                        'affected_agents': ['income'], 'report_excerpt_id': 'INCOME-0002', 'required_change': 'Revise report.',
                        'evidence_id': 'E9999', 'description': 'Unsupported correction.',
                        'feedback': 'Change the report.'}]))
            return super().with_structured_output(schema)
    monkeypatch.setattr(engine, 'get_model', lambda: InvalidEvidenceModel())
    run = service.start_case(sample(0))
    assert run.result['pending_items'] == [{'type': 'CRITIC_FAILURE'}]
    assert not run.result.get('final_decision')
    assert all(n == 0 for n in run.result['specialist_retry_counts'].values())
    events = [e for e in run.result['audit_log'] if e['node'] == 'critic']
    assert len(events) == 2
    assert all(e['event'] == 'REVIEW_FAILED' and e['status'] == 'FAILED' for e in events)
    assert 'evidence_id' in run.result['critic_result']['validation_errors'][0]


def test_specialist_retry_receives_prior_report_and_validated_conditions(offline, monkeypatch):
    captured = []
    class CapturingModel(FakeModel):
        def with_structured_output(self, schema):
            if schema is engine.StructuredSpecialistResult:
                def invoke(messages):
                    captured.extend(messages)
                    return schema(analysis='Salary description acknowledged; sourcing remains pending.', findings=[])
                return SimpleNamespace(invoke=invoke)
            return super().with_structured_output(schema)
    monkeypatch.setattr(engine, 'get_model', lambda: CapturingModel())
    state = {
        'sanitized_data': sample(1), 'asset_analysis': 'Previous asset narrative.',
        'specialist_findings': [], 'rejected_findings': [],
        'correction_feedback': {'asset': [{'feedback': 'Acknowledge salary description.'}]},
        'final_findings': [{'source_agent': 'asset', 'finding_type': 'CONDITION',
                            'description': 'Source the pending $9,500 deposit.'}],
    }
    engine.invoke_structured_hitl_specialist(state, 'asset', 'asset_analysis', '', '')
    prompt = captured[0].content
    assert 'Previous asset narrative.' in prompt
    assert 'Source the pending $9,500 deposit.' in prompt
    assert 'Acknowledge salary description.' in prompt
    assert 'not verified documentary evidence' in prompt


def test_critic_confirmations_do_not_trigger_correction_retries(offline, monkeypatch):
    class ConfirmingModel(FakeModel):
        def with_structured_output(self, schema):
            if getattr(schema, 'review_phase', None) == 'credit':
                return SimpleNamespace(invoke=lambda messages: schema(
                    confirmed_observations=['Asset report correctly retains sourcing documentation.',
                                            'Credit and collateral conditions are correctly stated.'],
                    cross_agent_issues=[], review_summary='No actionable report corrections.'))
            return super().with_structured_output(schema)
    monkeypatch.setattr(engine, 'get_model', lambda: ConfirmingModel())
    run = service.start_case(sample(0), require_reviewer_decision=True)
    assert run.result['critic_result']['status'] == 'PASSED'
    assert len(run.result['critic_result']['confirmed_observations']) == 2
    assert all(n == 0 for n in run.result['specialist_retry_counts'].values())
    assert run.pending['interrupt_type'] == 'HUMAN_REVIEW'
