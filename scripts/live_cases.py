"""Exercise the other sample cases through the local app with real provider calls.

No API key is read by this runner. Authentication/provider configuration stays
in the existing app. No underwriter decision is submitted. Saves sanitized app
outputs; failures are evidence, never replaced with a forced passing result.
"""
import argparse
import json
from pathlib import Path
import sys
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from underwriting.version import BUILD_ID


def run(base, output, case_id, expected):
    if not base.startswith(('http://127.0.0.1:', 'http://localhost:')):
        raise ValueError('This runner is restricted to the local test app.')
    output.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(base + '/config', timeout=10) as response:
        config = json.load(response)
    if not any(BUILD_ID in str(c.get('props', {}).get('value', '')) for c in config['components']):
        raise RuntimeError('Running app build differs from local source. Restart the app before spending API calls.')
    components = {c['id']: c for c in config['components']}
    def handler(text, event):
        component = next(c['id'] for c in components.values()
                         if c.get('props', {}).get('label') == text or c.get('props', {}).get('value') == text)
        return next(d for d in config['dependencies'] if [component, event] in d.get('targets', []))
    session = uuid.uuid4().hex
    def submit(dependency, data, name):
        payload = {'fn_index': dependency['id'], 'data': data, 'session_hash': session}
        request = urllib.request.Request(base + '/gradio_api/queue/join', data=json.dumps(payload).encode(),
                                         headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=30) as response:
            ticket = json.load(response)
        print(name + ': queued', flush=True)
        with urllib.request.urlopen(base + '/gradio_api/queue/data?session_hash=' + session, timeout=600) as stream:
            for line in stream:
                if not line.startswith(b'data: '):
                    continue
                message = json.loads(line[6:])
                if message.get('event_id') != ticket['event_id'] or message.get('msg') != 'process_completed':
                    continue
                if not message.get('success'):
                    raise RuntimeError('App handler failed: ' + str(message.get('output', {}).get('error', 'No error detail.')))
                values = message['output']['data']
                labeled = {components[c].get('props', {}).get('label') or str(c): v for c, v in zip(dependency['outputs'], values)}
                (output / (name + '.json')).write_text(json.dumps(labeled, indent=2))
                return values, labeled
        raise RuntimeError('Stream closed without completion; inspect existing session before retrying.')
    values, _ = submit(handler('Application for the next run', 'change'), [case_id], '01_load')
    _, result = submit(handler('Run AI analysis', 'click'), [values[0], True], '02_initial')
    initial = result['Current workflow request']
    if case_id == 'MTG-2025-003' and initial.get('interrupt_type') == 'INFORMATION_COLLECTION':
        packet = initial['packet_template']
        required = {f['finding_id'] for f in initial['pending_items']}
        if set(packet) != {'property'} or required != {'COLLATERAL-A001'}:
            raise RuntimeError('Unexpected Case 3 evidence request; inspect saved output.')
        packet['property'].update(repair_classification='MATERIAL', repair_holdback_status='NOT_AUTHORIZED')
        _, result = submit(handler('Send evidence → rerun affected analysis', 'click'),
                           [None, json.dumps(packet), 'COLLATERAL-A001: SYNTHETIC-MATERIAL-REPAIR-ASSESSMENT-003',
                            'Synthetic test assessment only: material repairs; holdback not authorized. Foundation, roof, and HVAC issues remain unresolved.'],
                           '03_after_synthetic_evidence')
    report = result['Sanitized workflow report and audit events']
    pending = result['Current workflow request']
    critic = report.get('critic_result') or {}
    recommendation = pending.get('ai_recommendation') or report.get('final_decision')
    passed = (pending.get('interrupt_type') == 'INFORMATION_COLLECTION' and critic.get('status') in ('PASSED', 'MATERIAL_EVIDENCE_REQUIRED') and not critic.get('validation_errors') if expected == 'PENDING_INFORMATION'
              else critic.get('status') == 'PASSED' and recommendation == expected and pending.get('interrupt_type') == 'HUMAN_REVIEW')
    summary = {'case_id': case_id, 'expected': expected, 'passed': passed,
               'build': report.get('app_build'), 'run_id': report.get('workflow_run_id'),
               'critic_status': critic.get('status'), 'validation_errors': critic.get('validation_errors'),
               'recommendation': recommendation, 'interrupt_type': pending.get('interrupt_type'),
               'authoritative_decision': report.get('authoritative_decision'),
               'conditions': len(report.get('conditions', [])), 'violations': len(report.get('policy_violations', [])),
               'pending_items': report.get('pending_items', [])}
    if summary['authoritative_decision'] is not None:
        raise RuntimeError('Unexpected human decision in live test.')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-url', default='http://127.0.0.1:7860')
    parser.add_argument('--output', type=Path, default=ROOT / 'live_test_results' / 'other_cases')
    parser.add_argument('--cases', nargs='+', default=['001', '003', '004', '005', '006'])
    args = parser.parse_args()
    cases = json.loads((ROOT / 'data/mortgage_test_cases.json').read_text())['test_cases']
    results = []
    for case in cases:
        if case['case_id'].split('-')[-1] in args.cases:
            results.append(run(args.base_url.rstrip('/'), args.output / case['case_id'], case['case_id'], case['expected_decision']))
            (args.output / 'summary.json').write_text(json.dumps(results, indent=2))
