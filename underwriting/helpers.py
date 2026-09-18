"""Extracted from Project 3; executable without Jupyter or notebook side effects."""
from __future__ import annotations
import json
from copy import deepcopy
from uuid import uuid4
from typing import Any, Dict, Optional
from .engine import sanitize_hitl_input, redact_direct_identifiers
def build_plain_hitl_run(case_data: Dict[str, Any], run_id: str = None) -> dict:
    """Build isolated graph inputs/config for one case without invoking the graph."""

    workflow_run_id = run_id or str(uuid4())
    case_id = case_data["case_id"]
    return {
        "inputs": {
            "case_id": case_id,
            "applicant_data": sanitize_hitl_input(case_data),
            "workflow_run_id": workflow_run_id,
        },
        "config": {
            "configurable": {
                "thread_id": f"{case_id}:{workflow_run_id}"
            }
        },
        "case_id": case_id,
        "workflow_run_id": workflow_run_id,
        "result": None,
        "interrupt_payload": None,
    }

def extract_plain_interrupt(result: dict) -> Optional[dict]:
    """Return the first LangGraph interrupt payload, if present."""

    interrupts = result.get("__interrupt__", []) if isinstance(result, dict) else []
    return interrupts[0].value if interrupts else None

def build_safe_checkpoint_view(
    state: Dict[str, Any], include_details: bool = False
) -> Dict[str, Any]:
    """Return a compact PII-safe view; optionally include sanitized details."""

    compact_fields = (
        "case_id", "workflow_run_id", "hitl_implementation_version",
        "workflow_status", "next_agent", "specialist_status",
        "specialist_retry_counts", "critic_retry_count", "final_decision",
        "authoritative_decision", "risk_score", "memo_status",
        "memo_validation_errors", "memo_attempts",
    )
    view = {
        key: deepcopy(state.get(key))
        for key in compact_fields if key in state
    }
    view["finding_counts"] = {
        "final": len(state.get("final_findings", [])),
        "risk": len(state.get("risk_flags", [])),
        "policy_violation": len(state.get("policy_violations", [])),
        "condition": len(state.get("conditions", [])),
        "pending": len(state.get("pending_items", [])),
    }
    view["audit_event_count"] = len(state.get("audit_log", []))
    final_memo = state.get("final_reconciled_memo") or state.get("decision_memo")
    view["memo_available"] = bool(final_memo)

    if include_details:
        detail_fields = (
            "critic_result", "critic_history", "final_findings", "risk_flags",
            "policy_violations", "conditions", "pending_items",
            "verified_metrics", "audit_log", "sanitized_data",
        )
        view.update({
            key: deepcopy(state.get(key))
            for key in detail_fields if key in state
        })
        if final_memo:
            view["final_memo"] = final_memo
    return redact_direct_identifiers(view)

from .engine import DOCUMENT_REQUIREMENT_TOKENS
HITL_CASE_SUMMARIES = {
    "MTG-2025-001": {
        "title": "Strong straight-through application",
        "purpose": "Verify that a complete, policy-compliant application can finish without information collection or human review.",
        "expected_path": "Specialists -> Validator -> Decision -> Finalization",
        "expected_result": "APPROVED with risk score 0",
    },
    "MTG-2025-002": {
        "title": "Resolvable property condition",
        "purpose": "Verify one evidence request for condo-project approval and repair assessment, while retaining late-payment and deposit-documentation conditions.",
        "expected_path": "Specialists -> Validator -> Critic -> Information Collection -> Collateral rerun -> Validator -> Decision -> Finalization",
        "expected_result": "CONDITIONAL_APPROVAL after condo approval and acceptable repair evidence, with remaining closing conditions",
    },
    "MTG-2025-003": {
        "title": "Multiple confirmed eligibility failures",
        "purpose": "Verify that collateral clarification cannot override confirmed bankruptcy, credit, capacity, or asset policy failures.",
        "expected_path": "Specialists -> Validator -> Critic -> Information Collection -> Collateral rerun -> Validator -> Decision -> Human Review -> Finalization",
        "expected_result": "DENIED after required clarification and authoritative review",
    },
    "MTG-2025-004": {
        "title": "Missing qualifying income",
        "purpose": "Verify complete employment-packet collection, Income and dependent Asset reruns, and preservation of unrelated accepted findings.",
        "expected_path": "Specialists -> Validator -> Information Collection -> Income and Asset reruns -> Validator -> Decision -> Human Review -> Finalization",
        "expected_result": "PENDING_INFORMATION initially; final result depends on verified income and remaining findings",
    },
    "MTG-2025-005": {
        "title": "Compensable risk below review threshold",
        "purpose": "Verify that a supported declining-income risk affects the risk score without becoming a policy violation.",
        "expected_path": "Specialists -> Validator -> Decision -> Finalization",
        "expected_result": "APPROVED with risk score 18 and no human review",
    },
    "MTG-2025-006": {
        "title": "Policy-eligible at the human-review threshold",
        "purpose": "Verify that approved policy exceptions remain compensable risks and that a score at the threshold triggers human review.",
        "expected_path": "Specialists -> Validator -> Decision -> Human Review -> Finalization",
        "expected_result": "AI recommendation APPROVED with risk score 65; human review required",
    },
}

def print_hitl_case_summary(case_data: Dict[str, Any]) -> None:
    """Print the scenario contract before a live HITL case is executed."""

    case_id = case_data.get("case_id", "UNKNOWN")
    summary = HITL_CASE_SUMMARIES.get(case_id)
    if summary is None:
        print(f"\nCase: {case_id}\nNo scenario summary is registered.")
        return

    print("\n" + "=" * 78)
    print(f"USE CASE: {case_id} - {summary['title']}")
    print(f"Purpose: {summary['purpose']}")
    print(f"Expected path: {summary['expected_path']}")
    print(f"Expected result: {summary['expected_result']}")
    print("=" * 78)

def show_plain_response_template(session: dict) -> Optional[dict]:
    """Show the correct response shape without conflating evidence and decisions."""

    payload = session.get("interrupt_payload")
    if not payload:
        print("No interrupt is pending.")
        return None
    interrupt_type = payload.get("interrupt_type")
    print("Pending items:")
    print(json.dumps(payload.get("pending_items", []), indent=2, default=str))
    if interrupt_type == "INFORMATION_COLLECTION":
        pending = payload.get("pending_items", [])
        document_finding_ids = [
            finding.get("finding_id")
            for finding in pending
            if finding.get("finding_id")
            and any(
                any(
                    token in str(req.get("field_or_evidence", "")).lower()
                    for token in DOCUMENT_REQUIREMENT_TOKENS
                )
                for req in finding.get("required_information", [])
            )
        ]
        document_template = (
            {
                finding_id: ["REPLACE_WITH_SECURE_DOCUMENT_REFERENCE"]
                for finding_id in document_finding_ids
            }
            if len(document_finding_ids) > 1
            else ["REPLACE_WITH_SECURE_DOCUMENT_REFERENCE"]
        )
        template = {
            "provided_information": deepcopy(payload.get("packet_template", {})),
            "document_references": document_template,
            "notes": "REPLACE_WITH_EVIDENCE_SUMMARY",
        }
    elif interrupt_type == "HUMAN_REVIEW":
        template = {
            "decision": "REPLACE_WITH_APPROVED_DENIED_OR_CONDITIONAL_APPROVAL",
            "notes": "REPLACE_WITH_DETAILED_UNDERWRITING_JUSTIFICATION",
            "conditions": [],
        }
    else:
        raise ValueError(f"Unsupported interrupt type: {interrupt_type}")
    print("Response template:")
    print(json.dumps(template, indent=2, default=str))
    return template
