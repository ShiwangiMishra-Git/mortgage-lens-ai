"""Hugging Face Spaces entry point."""
import json
import os
from pathlib import Path
import gradio as gr
from underwriting import service
from underwriting.version import BUILD_ID
from underwriting.engine import sanitize_hitl_input
from underwriting.errors import describe_error
from underwriting.runtime import check_connection
from underwriting.reviewer import sample_text, review_context
from underwriting.presentation import dashboard, evidence_rows, findings_report, active_workspace, reference_payload


def load_case(case_id):
    case = next(case for case in service.CASES if case['case_id'] == case_id)
    return json.dumps(sanitize_hitl_input(case), indent=2)


def render(session):
    report, pending, analyses = service.view(session)
    kind = pending.get('interrupt_type')
    status = report.get('workflow_status', 'IN_PROGRESS')
    decision = report.get('authoritative_decision') or 'Awaiting completion'
    recommendation = report.get('final_decision') or 'Pending'
    summary = dashboard(session.result, pending)
    # Use text components for model-generated narratives and user-provided content.
    return (session, summary, report, '\n\n'.join(f'{name.upper()} ANALYSIS\n{text}' for name, text in analyses.items()),
            report.get('final_memo', ''),
            gr.update(visible=kind == 'INFORMATION_COLLECTION'),
            gr.update(visible=True),
            pending,
            json.dumps(pending.get('packet_template', {}), indent=2),
            '\n'.join(str(x) for x in pending.get('validation_errors', [])),
            review_context(session),
            gr.update(value=session.result.get('human_decision'), interactive=kind == 'HUMAN_REVIEW'),
            gr.update(value=session.result.get('human_notes') or '', interactive=kind == 'HUMAN_REVIEW'),
            gr.update(value='\n'.join(session.result.get('human_conditions') or []), interactive=kind == 'HUMAN_REVIEW'),
            gr.update(interactive=kind == 'HUMAN_REVIEW'),
            gr.update(interactive=kind == 'HUMAN_REVIEW'),
            {'latest_review': report.get('critic_result'), 'review_history': report.get('critic_history', [])},
            gr.update(selected=active_workspace(session.result, pending)),
            evidence_rows(pending), findings_report(session.result, pending),
            (report.get('critic_result') or {}).get('review_summary', 'Critic review has not completed.'),
            gr.update(visible=bool(pending.get('validation_errors'))))


def handle(action, *args):
    try:
        return render(action(*args))
    except ValueError as error:
        raise gr.Error(str(error)) from None
    except Exception as error:
        # Do not expose provider responses, credentials, or borrower data in UI/logs.
        print(f'Underwriting request failed: {type(error).__name__}')
        raise gr.Error(describe_error(error)) from None


ASSET_DIR = Path(__file__).resolve().parent / 'assets'
gr.set_static_paths(paths=[ASSET_DIR])

CSS = """
body, .gradio-container {background: #f5f7f8 !important;}
.gradio-container {width:100% !important; min-width:0 !important; box-sizing:border-box; max-width: 1280px !important; margin: auto; padding: 0 34px 36px !important;
 --body-background-fill: #f5f7f8; --body-text-color: #233e50; --block-background-fill: #fff;
 --block-border-color: #d5e0e6; --input-background-fill: #fff; --input-text-color: #233e50;
 --block-label-text-color: #365568; --block-title-text-color: #173c54;
 --background-fill-primary: #fff; --background-fill-secondary: #edf3f6; color: #233e50;}
.firm-masthead {display:flex; justify-content:space-between; align-items:center; gap:24px;
 padding:24px 0; border-bottom:1px solid #cfdde5;}
.firm-brand {display:flex; align-items:center; gap:13px; color:#075476;}
.firm-brand svg {width:42px; height:42px; flex-shrink:0;}
.firm-brand strong {display:block; font-size:23px; letter-spacing:-.6px; line-height:1.2;}
.firm-brand small {display:block; font-size:10px; letter-spacing:.18em; text-transform:uppercase; margin-top:5px;}
.firm-nav {display:flex; align-items:center; gap:28px; font-size:13px; font-weight:650;}
.firm-nav a {color:#075476 !important; text-decoration:none !important;}
.firm-nav a:hover {text-decoration:underline !important; text-underline-offset:5px;}
.firm-nav a:last-child {padding:11px 18px; border:1px solid #0c5577; border-radius:3px;}
.desk-header {display:flex; align-items:center; min-height:310px;
 padding:32px; margin:22px 0 0; color:#074e70; position:relative; overflow:hidden;
 background:linear-gradient(90deg,rgba(245,249,251,.98) 0%,rgba(245,249,251,.91) 42%,rgba(245,249,251,.06) 76%),url('__HERO_URL__') center 48% / cover;
 border-bottom:4px solid #d79820;}
.desk-kicker {font-size:11px; letter-spacing:.17em; text-transform:uppercase; color:#446b80; font-weight:700;}
.desk-header h1 {font-family:Arial, sans-serif; font-size:clamp(34px,4vw,50px); line-height:1.12;
 font-weight:400; color:#064e71; margin:15px 0 17px !important; letter-spacing:-1.5px;}
.desk-header p {font-size:15px; line-height:1.7; color:#536b78; max-width:540px; margin:0;}
.desk-header > div {max-width:65%;}
.desk-standard {display:flex; gap:27px; flex-wrap:wrap; align-items:center; padding:15px 0;
 border-top:1px solid #cfdae1; border-bottom:1px solid #cfdae1; margin-bottom:7px;
 color:#315a70; font-size:12px;}
.desk-standard span {display:flex; align-items:center; gap:9px;}
.desk-standard b {color:#0a587c; font-size:11px;}
.desk-standard small {margin-left:auto; color:#637785; font-size:11px;}
#case-controls {background:#fff; padding:19px; border:1px solid #cedce5; border-top:3px solid #075476;
 border-radius:3px; align-items:center;}
#case-controls > div {min-width:0;}
#case-controls .block {border:0 !important; box-shadow:none !important;}
.gradio-container button.primary {background:#075779 !important; border-color:#075779 !important; color:#fff !important;
 border-radius:3px !important; font-weight:650 !important; box-shadow:none !important;}
.gradio-container button.primary:hover {background:#043c57 !important;}
.gradio-container button:focus-visible, .gradio-container a:focus-visible,
.gradio-container input:focus-visible, .gradio-container textarea:focus-visible {
 outline:3px solid #cd8b19 !important; outline-offset:3px;}
.status-banner {border-left:4px solid #327d9e; padding:17px 22px; border-radius:2px; background:#e6f0f5; color:#16455e; margin:14px 0;}
.status-banner strong {font-size:19px; font-weight:600;}
.status-banner p {margin:5px 0 0; font-size:14px; line-height:1.6;}
.status-banner.action {border-color:#bd851b; background:#fff4dc; color:#694a12;}
.status-banner.complete {border-color:#39806b; background:#e7f2ed; color:#245342;}
.decision-cards {display:grid; grid-template-columns:repeat(3,1fr); gap:16px; margin:0 0 20px;}
.decision-card {padding:22px; border:1px solid #d1dfe7; border-top:3px solid #397b9b; border-radius:3px; background:#fff; color:#23485e;}
.decision-card span {font-size:10px; font-weight:700; letter-spacing:.14em; color:#426579;}
.decision-card h2 {font-family:Arial,sans-serif; font-size:25px; line-height:1.25; font-weight:400;
 color:#075476; margin:12px 0; letter-spacing:-.5px;}
.decision-card p {font-size:12px; line-height:1.6; color:#5c7381; margin:0;}
.human-card {background:#fffaf0; border-top-color:#d79820;}
.human-card span {color:#825d1b;} .human-card h2 {color:#72551f;}
.final-card {background:#f0f5f7; border-top-color:#253f51;}
#workspaces {background:#fff; border:1px solid #cedce5; border-radius:3px; overflow:hidden;}
#workspaces > .tab-nav {background:#e4edf2; padding:0 8px; gap:2px; border-bottom:1px solid #c7d8e2;}
#workspaces > .tab-nav button {font-size:13px; font-weight:600; padding:17px 15px; color:#446478; border-radius:0;}
#workspaces > .tab-nav button.selected {background:#fff !important; color:#075476 !important; border-bottom:3px solid #d79820 !important;}
#workspaces > .tabitem {padding:24px !important;}
#workspaces h2 {font-family:Arial,sans-serif; font-weight:400; font-size:27px; color:#075476; letter-spacing:-.5px;}
#workspaces h3 {color:#234e67;}
.gradio-container label, .gradio-container .prose {color:#345669;}
.desk-footer {display:flex; justify-content:space-between; gap:15px; border-top:1px solid #ccdce5;
 padding:24px 0 8px; margin-top:20px; color:#627986; font-size:11px;}
@media(max-width:760px) {
 .gradio-container {padding:0 16px 24px !important;}
 .firm-masthead {padding:20px 0;} .firm-brand strong {font-size:20px;}
 .firm-nav {gap:12px;} .firm-masthead {gap:12px;} .firm-brand {gap:9px;} .firm-brand svg {width:30px;height:30px;} .firm-brand strong {font-size:18px;} .firm-brand small {font-size:8px;} .firm-nav a:first-child {display:none;} .firm-nav a:last-child {padding:9px 11px; font-size:11px;}
 .desk-header {padding:25px 20px; min-height:280px; background-position:62% center;} .desk-header > div {max-width:100%;}
 .desk-header h1 {font-size:38px;} .desk-standard {gap:12px 18px;} .desk-standard small {margin-left:0; width:100%;}
 .decision-cards {grid-template-columns:1fr;} .decision-card {padding:18px;}
 #workspaces > .tabitem {padding:16px !important;} .desk-footer {flex-direction:column;}
}

/* Editorial workspace: application rail beside a single primary review area. */
#desk-layout {gap:36px; align-items:flex-start; margin-top:24px;}
#application-rail {padding:0 24px 0 0; border-right:1px solid #cfdae1; min-width:0 !important;}
#application-rail h2 {font-size:24px; font-weight:400; color:#075476;}
#case-controls {padding:0; border:0; background:transparent; align-items:stretch;}
#case-controls .block {background:transparent !important;}
#case-controls button {width:100%; margin-top:4px;}
#review-main {min-width:0 !important;}
.status-banner {background:transparent; border-left:0; border-bottom:1px solid #c9dce6; padding:0 0 15px; margin:0 0 18px; border-radius:0;}
.status-banner strong {font-size:24px; font-weight:400;}
.status-banner.action, .status-banner.complete {padding:14px 18px;}
.decision-cards {grid-template-columns:1.25fr 1fr; grid-template-rows:auto auto; gap:0 26px; margin-bottom:25px;}
.decision-card {border:0; border-radius:0; padding:0; background:transparent;}
.decision-card:first-child {grid-row:1 / 3; padding:19px 22px; background:#e7f0f5; border-left:3px solid #075476;}
.decision-card:first-child h2 {font-size:30px; margin:16px 0;}
.decision-card.human-card {padding:4px 0 13px; border-bottom:1px solid #d9e2e7;}
.decision-card.final-card {padding:13px 0 0;}
.human-card h2, .final-card h2 {font-size:19px; margin:5px 0;}
.human-card span {color:#825d1b;}
#workspaces {border:0; border-top:1px solid #c9dce6; background:transparent; overflow:visible;}
#workspaces > .tab-nav {background:transparent; padding:0; gap:4px;}
#workspaces > .tab-nav button {padding:14px 12px;}
#workspaces > .tab-nav button.selected {background:transparent !important;}
#workspaces > .tabitem {padding:24px 0 !important;}
#workspaces h2 {font-size:25px;}
@media(max-width:760px) {
 #desk-layout {display:flex; flex-direction:column; gap:28px;}
 #application-rail {width:100%; padding:0 0 20px; border-right:0; border-bottom:1px solid #cfdae1;}
 #review-main {width:100%; flex-basis:auto !important;}
 .decision-cards {grid-template-columns:1fr; gap:18px;}
 .decision-card:first-child {grid-row:auto;}
 .desk-header h1 {font-size:39px;}
 #workspaces > .tabitem {padding:20px 0 !important;}
}

/* A single reading surface for the review, with supporting evidence on demand. */
.review-verdict {padding:6px 0 22px; margin-bottom:4px;}
.verdict-heading > span {font-size:11px; color:#4a6575; letter-spacing:.08em;}
.verdict-heading h2 {font-size:30px; font-weight:400; color:#075476; margin:8px 0;}
.verdict-heading p {font-size:13px; color:#627581; margin:0 0 20px;}
.decision-record {display:flex; flex-wrap:wrap; gap:15px 30px; margin:0; padding-top:14px; border-top:1px solid #d7e0e5;}
.decision-record dt {font-size:10px; color:#657b88; letter-spacing:.04em;}
.decision-record dd {margin:5px 0 0; font-size:14px; color:#304d5e;}
.findings-report, .findings-empty {background:#fff; padding:26px 30px; border:1px solid #dce4e9; margin-bottom:18px;}
.findings-report > h2, .findings-empty h2 {margin:0 0 24px !important;}
.finding-section {padding:0 0 22px; margin:0 0 22px; border-bottom:1px solid #e0e6ea;}
.finding-section h3 {font-size:18px; font-weight:600; margin:0 0 7px;}
.finding-section h3 span {font-size:13px; color:#768894; font-weight:400; margin-left:8px;}
.finding-intro, .finding-none {font-size:14px; color:#617783; margin:0; line-height:1.6;}
.finding-section ol {padding-left:21px; margin:16px 0 0;}
.finding-section li {padding:0 0 18px 5px; line-height:1.6; font-size:15px;}
.finding-section li:last-child {padding-bottom:0;}
.finding-section li > p {margin:0 0 7px; color:#243f50;}
.finding-section details {font-size:12px; color:#527083;}
.finding-section summary {cursor:pointer; text-decoration:underline; text-underline-offset:3px;}
.finding-section details dl {background:#f2f6f8; padding:12px 15px; margin:10px 0 0;}
.finding-section details dt {font-weight:600; margin-top:5px;}
.finding-section details dd {margin:3px 0 8px; overflow-wrap:anywhere; white-space:pre-wrap;}
.finding-footnote {font-size:12px; line-height:1.6; color:#70818b; margin:0;}
.evidence-notice {border-left:3px solid #b3862c; padding-left:16px;}
@media(max-width:760px) {.findings-report,.findings-empty {padding:20px 17px;} .decision-record {gap:15px 20px;}}
""".replace('__HERO_URL__', '/gradio_api/file=' + (ASSET_DIR / 'underwriting-hero.png').as_posix())

THEME = gr.themes.Base(primary_hue='sky', secondary_hue='amber', neutral_hue='slate',
                       font=['Arial', 'sans-serif'])



def submit_evidence(session, packet, references, notes):
    return service.submit_information(session, packet, reference_payload(references), notes)


def build_app():
    with gr.Blocks(title='Underwriting Desk | Mortgage Review') as demo:
        gr.HTML('''<div class="firm-masthead">
          <div class="firm-brand"><svg viewBox="0 0 48 48" fill="none" aria-hidden="true">
            <path d="M5 42V21L24 6l19 15v21H5Z" stroke="currentColor" stroke-width="2.5"/>
            <path d="M14 42V23h11v19M32 25h5M32 32h5" stroke="currentColor" stroke-width="2.5"/>
            <path d="m31 8 9 7" stroke="#d79820" stroke-width="4"/></svg>
            <div><strong>Underwriting Desk</strong><small>Mortgage review workspace</small></div></div>
          <nav class="firm-nav" aria-label="Workspace navigation"><a href="#case-controls">Applications</a>
          <a href="#workspaces">Review workspace ↗</a></nav></div>
          <header class="desk-header"><div><div class="desk-kicker">Mortgage services / Underwriting</div>
            <h1>Mortgage<br>underwriting</h1>
            <p>Review the facts. Resolve outstanding evidence.<br>
            Make an informed decision, with a complete record behind it.</p></div>
            </header>
          <div class="desk-standard"><span><b>APPLICATION WORKSPACE</b></span>
          <small>Educational prototype · Synthetic applications</small></div>''')
        with gr.Row(elem_id='desk-layout'):
            with gr.Column(scale=1, min_width=240, elem_id='application-rail'):
                gr.Markdown('## Application\nSelect a file to begin your review.')
                session = gr.State(None, time_to_live=3600)
                with gr.Column(elem_id="case-controls"):
                    case = gr.Dropdown([x['case_id'] for x in service.CASES], value=service.CASES[0]['case_id'], label='Application for the next run', scale=2)
                    review_all = gr.Checkbox(value=True, label='Require underwriter sign-off for every case', scale=3)
                    start = gr.Button('Run AI analysis', variant='primary', scale=1)
                with gr.Accordion('View or edit sanitized application', open=False):
                    gr.Markdown('Selection and edits apply to the next run. The current result stays visible until a new run succeeds.')
                    application = gr.Code(value=load_case(service.CASES[0]['case_id']), language='json', label='Sanitized application data', lines=14)
                if not os.getenv('OPENAI_API_KEY'):
                    gr.Markdown('**Setup needed:** configure `OPENAI_API_KEY` before running AI analysis.')
                with gr.Accordion('API connection setup', open=False):
                    gr.Markdown(f'App build: `{BUILD_ID}` · Restart the app to load code updates.')
                    gr.Markdown('Set environment variables before starting the app. Restart after changing settings. This test makes small billable chat and embedding requests.')
                    test_api = gr.Button('Test API connection')
                    connection_status = gr.Textbox(label='Connection results', interactive=False, lines=4)
                    test_api.click(check_connection, outputs=connection_status, api_name=False, concurrency_id='underwriting', concurrency_limit=1)
            with gr.Column(scale=3, min_width=400, elem_id='review-main'):
                summary = gr.HTML(dashboard())
                with gr.Group(visible=False) as validation_group:
                    errors = gr.Textbox(label='Action required — correct your submission', interactive=False)
                with gr.Tabs(selected='ai', elem_id='workspaces') as workspaces:
                    with gr.Tab('AI assessment', id='ai'):
                        findings = gr.HTML(findings_report())
                        with gr.Accordion('Quality review summary', open=False):
                            critic_summary = gr.Textbox(label='Critic review', lines=4, interactive=False)
                        with gr.Accordion('Read specialist reports', open=False):
                            analyses = gr.Textbox(label='Credit, income, assets and collateral', lines=18, interactive=False)
                        with gr.Accordion('Critic review details and correction history', open=False):
                            critic_report = gr.JSON(label='Critic findings and history')
                    with gr.Tab('Evidence', id='evidence'):
                        gr.Markdown('## Additional information and documents\nThis step supplies evidence so the AI can complete its assessment. It does not record an approval or denial.')
                        gr.Markdown('If no request appears below, there is no active evidence task. Follow the status banner for the next action.')
                        with gr.Group(visible=False) as info_group:
                            evidence_table = gr.Dataframe(headers=['Finding ID', 'Reviewer / agent', 'Requested field or document', 'What to provide', 'Why it is needed'], datatype=['str'] * 5, interactive=False, wrap=True, label='Your evidence checklist')
                            gr.Markdown('### A. Update the requested information\nEdit the requested fields in the prefilled packet and retain its existing fields.')
                            packet = gr.Code(language='json', label='Requested information packet', lines=12)
                            gr.Markdown('### B. Add document references\nUse identifiers from your evidence source. This demo records references; it does not upload or authenticate documents.')
                            refs = gr.Textbox(label='Document reference IDs — one per line', lines=3, placeholder='PAYSTUB-001\nFor multiple findings: INCOME-001: PAYSTUB-001')
                            info_notes = gr.Textbox(label='What changed or what the evidence supports', lines=3)
                            send_info = gr.Button('Send evidence → rerun affected analysis', variant='primary')
                    with gr.Tab('Your decision', id='review'):
                        gr.Markdown('## Your decision and justification\nReview the AI assessment, then enter your own decision here. Only the submit button records your decision.')
                        with gr.Group(visible=True) as review_group:
                            guide = gr.Textbox(value='Waiting for AI analysis. Any evidence requests must be resolved before this form unlocks.', label='Review brief — current findings and required action', lines=6, interactive=False)
                            decision = gr.Radio([('Approve', 'APPROVED'), ('Approve with conditions', 'CONDITIONAL_APPROVAL'), ('Deny', 'DENIED')], label='Your underwriting decision', interactive=False)
                            notes = gr.Textbox(label='Your justification', info='At least 20 characters. Cite the evidence and explain any difference from the AI recommendation.', lines=4, interactive=False)
                            conditions = gr.Textbox(label='Conditions for your conditional approval', info='One action per line. Leave empty for approval or denial.', lines=3, interactive=False)
                            with gr.Accordion('Need help writing? View sample input', open=False):
                                gr.Markdown('Choose a decision to see sample wording. Copying it only creates a draft; replace all bracketed prompts before submitting.')
                                sample_notes = gr.Textbox(label='Example justification', interactive=False, lines=4)
                                sample_conditions = gr.Textbox(label='Example condition format', interactive=False, lines=2)
                                use_sample = gr.Button('Copy example into my draft', interactive=False)
                            send_review = gr.Button('Submit my decision → finalize case', variant='primary', interactive=False)
                    with gr.Tab('Memo', id='memo'):
                        gr.Markdown('## Decision memo\nBefore sign-off, this is the AI recommendation. After a valid review, it includes your authoritative decision and notes.')
                        memo = gr.Textbox(label='Recommendation / final decision memo', lines=25, interactive=False)
                    with gr.Tab('Audit', id='audit'):
                        report = gr.JSON(label='Sanitized workflow report and audit events')
                        pending = gr.JSON(label='Current workflow request')
        gr.HTML('<footer class="desk-footer"><span>Underwriting Desk · Mortgage review workspace</span><span>Educational prototype · Sessions are temporary</span></footer>')
        outputs = [session, summary, report, analyses, memo, info_group, review_group, pending, packet, errors, guide, decision, notes, conditions, send_review, use_sample, critic_report, workspaces, evidence_table, findings, critic_summary, validation_group]
        decision.change(sample_text, decision, [sample_notes, sample_conditions], api_name=False)
        use_sample.click(sample_text, decision, [notes, conditions], api_name=False)
        case.change(load_case, case, application, api_name=False)
        start.click(lambda text, required: handle(service.start_case, text, required), [application, review_all], outputs, api_name=False, concurrency_id='underwriting', concurrency_limit=1)
        send_info.click(lambda *args: handle(submit_evidence, *args), [session, packet, refs, info_notes], outputs, api_name=False, concurrency_id='underwriting', concurrency_limit=1)
        send_review.click(lambda *args: handle(service.submit_review, *args), [session, decision, notes, conditions], outputs, api_name=False, concurrency_id='underwriting', concurrency_limit=1)
    return demo.queue(max_size=16)


demo = build_app()
if __name__ == '__main__':
    demo.launch(server_name='0.0.0.0', server_port=int(os.getenv('PORT', '7860')), show_error=False, css=CSS, theme=THEME)
