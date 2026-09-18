import json
from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
from underwriting import engine
from underwriting.critic_review import review_reports, CorrectionVerification
from test_app import FakeModel
from test_scoped_critic import catalog_from


def invoke(model, messages):
    return model.invoke(messages)


def run_review(state, model, policies='Test policy'):
    return review_reports(state, policies, model, invoke, engine.CrossAgentIssue, engine.StructuredCriticResult)


def test_saved_response_verifies_valid_proposals_despite_invalid_cross_agent_issue():
    saved = json.loads((Path(__file__).parent / 'fixtures/case2_independent_corrections.json').read_text())['latest_review']
    state = {
        'workflow_run_id': 'independent-test',
        'sanitized_data': {'credit_history': {'credit_notes': 'Processing error, resolved.'}, 'assets': {'checking': 68000}},
        'credit_analysis': saved['cross_agent_issues'][0]['report_quote'],
        'asset_analysis': saved['cross_agent_issues'][1]['report_quote'],
        'income_analysis': saved['cross_agent_issues'][2]['counterpart_quote'],
        'collateral_analysis': 'Condominium approved.',
    }
    class Model(FakeModel):
        def __init__(self):
            self.phases = []
            self.checked = []
        def with_structured_output(self, schema):
            phase = getattr(schema, 'review_phase', None)
            if phase:
                def review(messages):
                    self.phases.append(phase)
                    evidence = catalog_from(messages, 'EVIDENCE CATALOG', 'AMBIGUOUS FINDINGS')
                    excerpts = catalog_from(messages, 'REPORT EXCERPT CATALOG', 'EXISTING CLOSING CONDITIONS (not decision blockers)')
                    if phase == 'asset' and self.phases.count(phase) > 1:
                        feedback = messages[1].content.split('\n\nEVIDENCE CATALOG:')[0]
                        assert 'REDUNDANT' in feedback
                        assert 'unrelated topics' not in feedback
                    # Second pass fixes only failed phases; successful credit is reused.
                    if phase in ('income', 'collateral') or self.phases.count(phase) > 1:
                        return schema(review_summary='No corrections.')
                    source = 'credit' if phase == 'cross_agent' else phase
                    issue = deepcopy(saved['cross_agent_issues'][{'credit': 0, 'asset': 1, 'cross_agent': 2}[phase]])
                    for key in ('report_quote', 'evidence_path', 'evidence_value', 'counterpart_quote', 'counterpart_agent'):
                        issue.pop(key, None)
                    issue['evidence_id'] = evidence[0]['evidence_id']
                    issue['report_excerpt_id'] = next(e['report_excerpt_id'] for e in excerpts if e['source_agent'] == source)
                    if phase == 'cross_agent':
                        issue['counterpart_excerpt_id'] = next(e['report_excerpt_id'] for e in excerpts if e['source_agent'] == 'income')
                    return schema(review_summary='Check proposed correction.', cross_agent_issues=[issue])
                return SimpleNamespace(invoke=review)
            if schema is CorrectionVerification:
                def verify(messages):
                    proposals = json.loads(messages[1].content)['proposed_corrections']
                    self.checked.extend(p['correction_index'] for p in proposals)
                    return schema(assessments=[{'correction_index': p['correction_index'],
                        'already_satisfied': p['affected_agents'] == ['asset'], 'material_error': '' if p['affected_agents'] == ['asset'] else 'Credit factual error.',
                        'verdict': 'REDUNDANT' if p['affected_agents'] == ['asset'] else 'VALID_CORRECTION',
                        'reason': 'Sourcing is already stated.' if p['affected_agents'] == ['asset'] else 'Credit correction supported.'}
                        for p in proposals])
                return SimpleNamespace(invoke=verify)
            return super().with_structured_output(schema)
    model = Model()
    first = run_review(state, model)
    assert model.checked == [0, 1]  # Bad cross-agent proposal does not suppress these checks.
    assert first['phase_validation_errors']['asset']
    assert first['phase_validation_errors']['cross_agent']
    assert first['phase_cache']['credit']['validated']
    assert first['phase_cache']['income']['validated']
    assert first['phase_cache']['collateral']['validated']
    assert any(a['verdict'] == 'REDUNDANT' for a in first['correction_assessments'])
    state['critic_result'] = {**first, 'status': 'FAILED'}
    second = run_review(state, model)
    assert model.phases[5:] == ['asset', 'cross_agent']
    assert set(second['reused_phases']) == {'credit', 'income', 'collateral'}
    assert model.checked == [0, 1]  # Successful credit verification is reused too.
    assert second['validation_errors'] == []
    assert second['cross_agent_issues'][0]['affected_agents'] == ['credit']


def test_changed_inputs_invalidate_all_cached_phase_reviews():
    class Model(FakeModel):
        def __init__(self): self.phases = []
        def with_structured_output(self, schema):
            phase = getattr(schema, 'review_phase', None)
            if phase: self.phases.append(phase)
            return super().with_structured_output(schema)
    initial = {'case_id': 'CASE', 'workflow_run_id': 'RUN', 'sanitized_data': {'credit_score': 680},
               'credit_analysis': 'Credit score 680.', 'income_analysis': 'Income documented.',
               'asset_analysis': 'Assets documented.', 'collateral_analysis': 'Property approved.'}
    model = Model()
    first = run_review(initial, model)
    for field, value in [('credit_analysis', 'Credit score is now 700.'),
                         ('sanitized_data', {'credit_score': 700}), ('workflow_run_id', 'OTHER')]:
        state = {**initial, field: value, 'critic_result': {**first, 'status': 'PASSED'}}
        result = run_review(state, model)
        assert result['reused_phases'] == []
    result = run_review({**initial, 'critic_result': {**first, 'status': 'PASSED'}}, model, policies='Changed policy')
    assert result['reused_phases'] == []


def test_failed_phase_does_not_discard_successful_phases():
    class Model(FakeModel):
        def __init__(self): self.calls = []
        def with_structured_output(self, schema):
            phase = getattr(schema, 'review_phase', None)
            if phase:
                self.calls.append(phase)
                if phase == 'asset': raise RuntimeError('PRIVATE PROVIDER DETAIL')
            return super().with_structured_output(schema)
    model = Model()
    state = {'sanitized_data': {}}
    result = run_review(state, model)
    assert len(model.calls) == 5
    assert result['phase_validation_errors']['asset']
    assert result['phase_cache']['credit']['validated']
    assert 'PRIVATE PROVIDER DETAIL' not in json.dumps(result)
    retry = run_review({**state, 'critic_result': {**result, 'status': 'FAILED'}}, model)
    assert model.calls[5:] == ['asset']
    assert retry['validation_errors']


def test_live_fixture_rejects_self_contradictory_verifier_and_repairs_only_bad_phases():
    state = json.loads((Path(__file__).parent / 'fixtures/case2_live_redundancy.json').read_text())
    saved = state.pop('critic_result')
    class Model(FakeModel):
        def __init__(self): self.calls = []; self.verifications = 0
        def with_structured_output(self, schema):
            phase = getattr(schema, 'review_phase', None)
            if phase:
                def review(messages):
                    self.calls.append(phase)
                    if phase not in ('asset', 'cross_agent'):
                        return schema(review_summary='No corrections.')
                    if self.calls.count(phase) > 1:
                        previous = json.loads(messages[1].content.split('PREVIOUS RESPONSE TO REPAIR:\n')[1].split('\nRetract')[0])
                        assert previous['cross_agent_issues']  # Exact bad proposal is available for repair.
                        return schema(review_summary='Earlier proposal retracted; no factual correction needed.')
                    issue = deepcopy(saved['cross_agent_issues'][0 if phase == 'asset' else 1])
                    evidence = catalog_from(messages, 'EVIDENCE CATALOG', 'AMBIGUOUS FINDINGS')
                    excerpts = catalog_from(messages, 'REPORT EXCERPT CATALOG', 'EXISTING CLOSING CONDITIONS (not decision blockers)')
                    issue['evidence_id'] = next(e['evidence_id'] for e in evidence if e['path'] == issue['evidence_path'])
                    issue['report_excerpt_id'] = next(e['report_excerpt_id'] for e in excerpts if e['text'] == issue['report_quote'])
                    if phase == 'cross_agent':
                        issue['counterpart_excerpt_id'] = next(e['report_excerpt_id'] for e in excerpts if e['text'] == issue['counterpart_quote'])
                    for key in ('report_quote', 'evidence_path', 'evidence_value', 'counterpart_quote', 'counterpart_agent'):
                        issue.pop(key, None)
                    return schema(review_summary='Proposed edit.', cross_agent_issues=[issue])
                return SimpleNamespace(invoke=review)
            if schema is CorrectionVerification:
                def verify(messages):
                    self.verifications += 1
                    data = json.loads(messages[1].content)
                    assert len(data['proposed_corrections']) == 1
                    assert data['current_report'] == state['asset_analysis']
                    assert not any(e['path'].startswith('sanitized_data.credit_history') for e in data['evidence'])
                    return schema(assessments=[{'correction_index': data['proposed_corrections'][0]['correction_index'],
                        'verdict': 'VALID_CORRECTION', 'already_satisfied': True, 'material_error': '',
                        'reason': 'The report already says sourcing documentation is outstanding.'}])
                return SimpleNamespace(invoke=verify)
            return super().with_structured_output(schema)
    model = Model()
    first = run_review(state, model)
    assert first['phase_validation_errors']['asset']
    assert first['phase_validation_errors']['cross_agent']
    assert not first['phase_cache']['asset']['validated']
    assert model.verifications == 1
    second = run_review({**state, 'critic_result': {**first, 'status': 'FAILED'}}, model)
    assert model.calls[5:] == ['asset', 'cross_agent']
    assert second['cross_agent_issues'] == []
    assert second['validation_errors'] == []
    assert len(state['final_findings']) == 3
