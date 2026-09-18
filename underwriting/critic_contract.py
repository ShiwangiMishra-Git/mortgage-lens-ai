"""Validate correction evidence before allowing the Critic to rerun specialists."""
import json
import re


def evidence_catalog(state):
    """Create run-local references; the model selects IDs, never encodes values."""
    entries = []

    def visit(value, path):
        if isinstance(value, dict) and value:
            for key in sorted(value):
                if key != 'expected_decision':
                    visit(value[key], f'{path}.{key}')
        elif isinstance(value, list) and value:
            for index, item in enumerate(value):
                visit(item, f'{path}.{index}')
        else:
            entries.append({'evidence_id': f'E{len(entries) + 1:04d}',
                            'path': path, 'value': value})

    for name in ('sanitized_data', 'verified_metrics', 'final_findings'):
        visit(state.get(name, {}), name)
    return entries


def bind_correction_evidence(issues, catalog):
    """Resolve only IDs from the exact catalog supplied for this invocation."""
    by_id = {entry['evidence_id']: entry for entry in catalog}
    errors = []
    for index, issue in enumerate(issues, 1):
        # Never trust path/value fields supplied by a model or earlier review.
        issue.pop('evidence_path', None)
        issue.pop('evidence_value', None)
        entry = by_id.get(issue.get('evidence_id'))
        if entry is None:
            errors.append(f'Correction {index}: choose an evidence_id from the supplied EVIDENCE CATALOG.')
        else:
            issue['evidence_path'] = entry['path']
            issue['evidence_value'] = json.dumps(entry['value'], ensure_ascii=False)
    return errors


def correction_errors(issues, state):
    errors = []
    roots = {name: state.get(name, {}) for name in ('sanitized_data', 'verified_metrics', 'final_findings')}
    for index, issue in enumerate(issues, 1):
        prefix = f'Correction {index}'
        agents = issue.get('affected_agents', [])
        if len(agents) != 1:
            errors.append(f'{prefix}: name exactly one specialist whose report must change; submit separate evidenced corrections for other reports.')
            continue
        quote = issue.get('report_quote', '').strip()
        report = state.get(f'{agents[0]}_analysis') or ''
        if not quote or quote not in report:
            errors.append(f'{prefix}: report_quote must be an exact nonempty excerpt from the affected specialist report.')
        path = issue.get('evidence_path', '').split('.')
        value = roots
        try:
            for part in path:
                value = value[int(part)] if isinstance(value, list) else value[part]
            expected = json.loads(issue.get('evidence_value', ''))
            if expected != value:
                errors.append(f'{prefix}: evidence_value does not match the supplied value at evidence_path.')
        except (KeyError, IndexError, TypeError, ValueError):
            errors.append(f'{prefix}: provide a valid evidence_path and its exact JSON-encoded evidence_value.')
        if not issue.get('description', '').strip() or not issue.get('feedback', '').strip():
            errors.append(f'{prefix}: explain the specific disagreement about the same fact and the exact correction.')
    return errors


def report_catalog(state):
    """Assign invocation-local IDs to exact substrings of current reports."""
    entries = []
    for agent in ('credit', 'income', 'asset', 'collateral'):
        report = state.get(f'{agent}_analysis') or ''
        for text in re.split(r'(?<=[.!?])\s+|\n+', report):
            text = text.strip()
            if text:
                entries.append({'report_excerpt_id': f'{agent.upper()}-{len(entries) + 1:04d}',
                                'source_agent': agent, 'text': text})
    return entries


def bind_report_excerpts(issues, catalog):
    by_id = {entry['report_excerpt_id']: entry for entry in catalog}
    errors = []
    for index, issue in enumerate(issues, 1):
        issue.pop('report_quote', None)
        entry = by_id.get(issue.get('report_excerpt_id'))
        if entry is None:
            errors.append(f'Correction {index}: choose a report_excerpt_id from the current REPORT EXCERPT CATALOG.')
        elif issue.get('affected_agents') != [entry['source_agent']]:
            errors.append(f'Correction {index}: name exactly one specialist matching the selected report excerpt owner.')
        else:
            issue['report_quote'] = entry['text']
        if not issue.get('required_change', '').strip():
            errors.append(f'Correction {index}: required_change must specify an actionable edit; put confirmations in confirmed_observations.')
    return errors
