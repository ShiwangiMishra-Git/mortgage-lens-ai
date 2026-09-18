"""Exercise a running local app using real provider calls and synthetic Case 2.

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


def run(base, output):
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
    values, _ = submit(handler('Application for the next run', 'change'), ['MTG-2025-002'], '01_load')
    _, initial = submit(handler('Run AI analysis', 'click'), [values[0], True], '02_initial')
    pending = initial['Current workflow request']
    if pending.get('interrupt_type') != 'INFORMATION_COLLECTION':
        raise RuntimeError('Expected initial evidence collection; inspect 02_initial.json.')
    packet = pending['packet_template']
    if set(packet) != {'property'}:
        raise RuntimeError('Unexpected evidence domain; refusing to invent evidence outside the planned property fixture.')
    packet['property'].update(condo_project_status='APPROVED', repair_classification='MINOR', repair_holdback_status='APPROVED')
    allowed = {'COLLATERAL-I001': 'SYNTHETIC-CONDO-APPROVAL-LIVE-001', 'COLLATERAL-A001': 'SYNTHETIC-REPAIR-ASSESSMENT-LIVE-001'}
    required = {item['finding_id'] for item in pending['pending_items']}
    if not required <= allowed.keys():
        raise RuntimeError('Unexpected finding requires evidence; inspect saved initial output.')
    refs = '\n'.join(f'{key}: {allowed[key]}' for key in sorted(required))
    _, final = submit(handler('Send evidence → rerun affected analysis', 'click'),
                      [None, json.dumps(packet), refs,
                       'Synthetic live-test fixture: approved condo project; expert-classified minor repairs and approved holdback. Test references only.'], '03_after_evidence')
    report = final['Sanitized workflow report and audit events']
    critic = report.get('critic_result') or {}
    request = final['Current workflow request']
    summary = {'build': report.get('app_build'), 'run_id': report.get('workflow_run_id'),
               'critic_status': critic.get('status'), 'validation_errors': critic.get('validation_errors'),
               'recommendation': request.get('ai_recommendation') or report.get('final_decision'),
               'interrupt_type': request.get('interrupt_type'), 'authoritative_decision': report.get('authoritative_decision'),
               'condition_count': len(report.get('conditions', []))}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    if critic.get('status') != 'PASSED' or request.get('interrupt_type') != 'HUMAN_REVIEW':
        raise SystemExit('Live review is not complete. Results saved for diagnosis.')
    expected_codes = {'RECENT_LATE_EXPLANATION_REQUIRED', 'LARGE_DEPOSIT_DOCUMENTATION_REQUIRED', 'PROPERTY_REPAIR_COMPLETION_REQUIRED'}
    if summary['recommendation'] != 'CONDITIONAL_APPROVAL' or {f.get('finding_code') for f in report.get('conditions', [])} != expected_codes:
        raise RuntimeError('Unexpected recommendation or conditions; inspect the saved live result.')
    if report.get('authoritative_decision') is not None:
        raise RuntimeError('Unexpected authoritative decision in test session.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-url', default='http://127.0.0.1:7860')
    parser.add_argument('--output', type=Path, default=ROOT / 'live_test_results' / 'current')
    args = parser.parse_args()
    run(args.base_url.rstrip('/'), args.output)
