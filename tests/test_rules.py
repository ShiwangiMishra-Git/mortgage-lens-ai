"""Regression tests ported from the original notebook helper suite."""

import ast
import json
import re
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


TARGET_FUNCTIONS = {
    "initialize_human_review_application",
    "build_verified_underwriting_metrics",
    "evaluate_underwriting_findings",
    "deterministic_finding_validator_node",
    "derive_final_finding_views",
    "validate_finding_classification_consistency",
    "calculate_risk_score",
    "determine_underwriting_decision",
    "determine_human_review_required",
    "merge_supplemental_information",
    "route_after_information_validation",
    "validate_information_submission_node",
    "hitl_coordinator_node",
    "route_from_hitl_coordinator",
    "build_plain_hitl_run",
    "print_hitl_case_summary",
    "extract_plain_interrupt",
    "make_audit_event",
    "build_memo_input",
    "_format_memo_findings",
    "render_governed_memo",
    "validate_decision_memo",
    "build_safe_checkpoint_view",
    "validate_human_review_node",
    "validate_specialist_proposal_applicability",
    "redact_direct_identifiers",
    "find_direct_identifier_paths",
    "sanitize_hitl_input",
    "replace_agent_bias_flags",
    "derive_requested_information_sections",
    "normalize_document_references",
    "show_plain_response_template",
}
TARGET_CONSTANTS = {
    "HITL_CASE_SUMMARIES",
    "HITL_IMPLEMENTATION_VERSION",
    "RISK_SCORE_CLARIFICATION",
    "RISK_RUBRIC",
    "CATEGORY_WEIGHTS",
    "SEVERITY_SCORES",
    "SEVERITY_ORDER",
    "SPECIALIST_ORDER",
    "DIRECT_IDENTIFIER_KEYS",
    "DIRECT_IDENTIFIER_PATTERNS",
    "AGENT_TO_INFORMATION_SECTIONS",
    "AGENT_PRIMARY_INFORMATION_SECTION",
    "INFORMATION_SECTION_DEPENDENCIES",
    "DOCUMENT_REQUIREMENT_TOKENS",
}


def load_notebook_helpers():
    from underwriting import engine, helpers
    return {name: getattr(engine, name, getattr(helpers, name, None))
            for name in TARGET_FUNCTIONS | TARGET_CONSTANTS}


@pytest.fixture(scope="module")
def helpers():
    """Load notebook helpers once and share them across this test module."""

    return load_notebook_helpers()


def rubric_risk(helpers, risk_code, finding_id=None):
    """Build one governed risk exactly as the notebook rubric defines it."""

    rule = helpers["RISK_RUBRIC"]["rules"][risk_code]
    return {
        "finding_id": finding_id or risk_code,
        "finding_type": "RISK",
        "finding_code": risk_code,
        "risk_code": risk_code,
        "risk_category": rule["category"],
        "severity": rule["severity"],
    }


def test_each_finding_has_one_derived_view(helpers):
    findings = [
        {"finding_type": "RISK", "description": "risk"},
        {"finding_type": "POLICY_VIOLATION", "description": "violation"},
        {"finding_type": "CONDITION", "description": "condition"},
        {"finding_type": "INFORMATION_GAP", "description": "missing income"},
    ]

    views = helpers["derive_final_finding_views"](findings)

    assert len(views["risk_flags"]) == 1
    assert len(views["policy_violations"]) == 1
    assert len(views["conditions"]) == 1
    assert len(views["information_gaps"]) == 1


def test_empty_findings_produce_empty_views(helpers):
    views = helpers["derive_final_finding_views"]([])
    assert all(not value for value in views.values())


def test_empty_risks_score_zero(helpers):
    assert helpers["calculate_risk_score"]([]) == 0


def test_weighted_score_across_categories(helpers):
    risks = [
        rubric_risk(helpers, "MULTIPLE_RECENT_LATES_WITHIN_LIMIT"),
        rubric_risk(helpers, "HIGH_DTI_ALLOWED_EXCEPTION"),
        rubric_risk(helpers, "UNUSUAL_DEPOSIT_PATTERN"),
    ]

    assert helpers["calculate_risk_score"](risks) == 70


def test_highest_severity_used_once_per_category(helpers):
    risks = [
        rubric_risk(helpers, "MULTIPLE_RECENT_LATES_WITHIN_LIMIT"),
        rubric_risk(helpers, "BORDERLINE_CONVENTIONAL_CREDIT_SCORE"),
    ]

    # HIGH credit = 100 * 0.30.
    assert helpers["calculate_risk_score"](risks) == 30


def test_invalid_category_is_rejected(helpers):
    risk = rubric_risk(helpers, "MULTIPLE_RECENT_LATES_WITHIN_LIMIT")
    risk["risk_category"] = "SYSTEM"
    with pytest.raises(ValueError, match="[Rr]isk category"):
        helpers["calculate_risk_score"]([risk])


def test_invalid_severity_is_rejected(helpers):
    risk = rubric_risk(helpers, "MULTIPLE_RECENT_LATES_WITHIN_LIMIT")
    risk["severity"] = "CRITICAL"
    with pytest.raises(ValueError, match="[Rr]isk severity"):
        helpers["calculate_risk_score"]([risk])


def test_risk_rubric_is_versioned_and_traceable(helpers):
    rubric = helpers["RISK_RUBRIC"]
    assert rubric["version"] == "PROJECT_RISK_RUBRIC_V1"
    assert sum(rubric["category_weights"].values()) == pytest.approx(1.0)
    for rule in rubric["rules"].values():
        assert rule["policy_reference"]
        assert rule["policy_basis"]
        assert rule["evidence_requirements"]
        assert rule["evaluation_mode"]


def test_hitl_initialization_records_risk_rubric_version(helpers):
    state = helpers["initialize_human_review_application"]({
        "case_id": "TEST-CASE",
        "workflow_run_id": "TEST-RUN",
        "applicant_data": {"loan": {"program": "CONVENTIONAL"}},
    })

    assert state["risk_rubric_version"] == helpers["RISK_RUBRIC"]["version"]
    assert state["hitl_implementation_version"] == (
        helpers["HITL_IMPLEMENTATION_VERSION"]
    )


def test_all_categories_can_reach_normalized_score_100(helpers):
    risks = [
        rubric_risk(helpers, "BORDERLINE_CONVENTIONAL_CREDIT_SCORE"),
        rubric_risk(helpers, "HIGH_DTI_ALLOWED_EXCEPTION"),
        rubric_risk(helpers, "UNUSUAL_DEPOSIT_PATTERN"),
        rubric_risk(helpers, "DECLINING_MARKET_WITH_COMPENSATING_FACTORS"),
    ]
    assert helpers["calculate_risk_score"](risks) == 100


def test_unsupported_risk_code_is_rejected(helpers):
    with pytest.raises(ValueError, match="Unsupported scored risk_code"):
        helpers["calculate_risk_score"]([{
            "finding_id": "R-UNKNOWN",
            "finding_type": "RISK",
            "risk_code": "INVENTED_RISK",
            "risk_category": "CREDIT",
            "severity": "LOW",
        }])


def test_same_issue_cannot_be_risk_and_violation(helpers):
    risk = rubric_risk(helpers, "BORDERLINE_CONVENTIONAL_CREDIT_SCORE")
    violation = {
        "finding_id": "CREDIT-D001",
        "finding_type": "POLICY_VIOLATION",
        "finding_code": "CREDIT_SCORE_BELOW_MINIMUM",
        "risk_code": None,
    }
    with pytest.raises(ValueError, match="both RISK and POLICY_VIOLATION"):
        helpers["validate_finding_classification_consistency"]([
            risk, violation
        ])


@pytest.mark.parametrize(
    ("violations", "conditions", "expected"),
    [
        ([{"description": "confirmed failure"}], [], "DENIED"),
        ([], [{"description": "document before closing"}], "CONDITIONAL_APPROVAL"),
        ([], [], "APPROVED"),
    ],
)
def test_deterministic_decision_rules(
    helpers, violations, conditions, expected
):
    decision = helpers["determine_underwriting_decision"](
        violations, conditions, []
    )
    assert decision == expected


def test_information_gap_blocks_decision(helpers):
    with pytest.raises(ValueError, match="information is missing"):
        helpers["determine_underwriting_decision"](
            [], [], [{"description": "income unavailable"}]
        )


def test_domain_packet_replacement_does_not_preserve_stale_fields(helpers):
    original = {
        "employment": {"monthly_income": 0, "type": "W2"},
        "loan": {"amount": 300000},
    }

    merged = helpers["merge_supplemental_information"](
        original,
        {"employment": {"monthly_income": 9500}},
    )

    assert original["employment"]["monthly_income"] == 0
    assert merged["employment"]["monthly_income"] == 9500
    assert "type" not in merged["employment"]


def test_protected_pii_update_is_rejected(helpers):
    with pytest.raises(ValueError, match="PII fields"):
        helpers["merge_supplemental_information"](
            {}, {"ssn": "111-22-3333"}
        )


def test_nested_pii_field_is_rejected_and_free_text_is_redacted(helpers):
    with pytest.raises(ValueError, match="employment.email"):
        helpers["merge_supplemental_information"](
            {}, {"employment": {"email": "person@example.com"}}
        )

    merged = helpers["merge_supplemental_information"](
        {},
        {
            "employment": {
                "employer_confirmation": (
                    "Verified without retaining 111-22-3333 or "
                    "person@example.com."
                )
            }
        },
    )
    text = merged["employment"]["employer_confirmation"]
    assert "111-22-3333" not in text
    assert "person@example.com" not in text
    assert "[SSN]" in text
    assert "[EMAIL]" in text


def test_agent_bias_retry_replaces_only_that_agents_flags(helpers):
    result = helpers["replace_agent_bias_flags"](
        [
            "income: Analysis mentions protected characteristic: age",
            "asset: Existing asset flag",
            "System-level flag",
        ],
        "income",
        ["Analysis mentions protected characteristic: marital status"],
    )

    assert "income: Analysis mentions protected characteristic: age" not in result
    assert "income: Analysis mentions protected characteristic: marital status" in result
    assert "asset: Existing asset flag" in result
    assert "System-level flag" in result


def test_audit_details_redact_direct_identifiers(helpers):
    event = helpers["make_audit_event"](
        {"case_id": "CASE-1", "workflow_run_id": "RUN-1"},
        "test",
        "DETAIL_REDACTION",
        details={
            "email": "person@example.com",
            "message": "Contact person@example.com or 555-234-5678.",
        },
    )

    serialized = json.dumps(event)
    assert "person@example.com" not in serialized
    assert "555-234-5678" not in serialized


@pytest.mark.parametrize(
    ("completed", "expected_route"),
    [
        (True, "coordinator"),
        (False, "information_collection"),
    ],
)
def test_information_validation_router(helpers, completed, expected_route):
    route = helpers["route_after_information_validation"]({
        "information_submission_completed": completed
    })
    assert route == expected_route


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("employment.monthly_income", {"employment"}),
        ("debts.total_monthly_debt", {"debts"}),
        ("loan.monthly_piti", {"loan"}),
    ],
)
def test_income_information_template_uses_requested_section(
    helpers, field, expected
):
    sections = helpers["derive_requested_information_sections"]({
        "information_target_agents": ["income"],
        "pending_items": [{
            "source_agent": "income",
            "required_information": [{"field_or_evidence": field}],
        }],
    })

    assert sections == expected


def test_multiple_document_findings_require_finding_specific_references(helpers):
    pending = [
        {
            "finding_id": "INCOME-A001",
            "required_information": [
                {"field_or_evidence": "income_documentation"}
            ],
        },
        {
            "finding_id": "COLLATERAL-A001",
            "required_information": [
                {"field_or_evidence": "collateral_assessment_document"}
            ],
        },
    ]

    _, _, errors = helpers["normalize_document_references"](
        ["DOC-GENERIC-001"], pending
    )
    assert any("Multiple findings" in error for error in errors)

    flattened, mapping, errors = helpers["normalize_document_references"](
        {
            "INCOME-A001": ["DOC-INCOME-001"],
            "COLLATERAL-A001": ["DOC-COLLATERAL-001"],
        },
        pending,
    )
    assert errors == []
    assert set(flattened) == {"DOC-INCOME-001", "DOC-COLLATERAL-001"}
    assert mapping["INCOME-A001"] == ["DOC-INCOME-001"]


def test_response_template_maps_documents_when_multiple_findings_need_them(
    helpers,
):
    pending = [
        {
            "finding_id": "INCOME-A001",
            "required_information": [
                {"field_or_evidence": "income_documentation"}
            ],
        },
        {
            "finding_id": "COLLATERAL-A001",
            "required_information": [
                {"field_or_evidence": "collateral_assessment_document"}
            ],
        },
    ]
    template = helpers["show_plain_response_template"]({
        "interrupt_payload": {
            "interrupt_type": "INFORMATION_COLLECTION",
            "pending_items": pending,
            "packet_template": {},
        }
    })

    assert set(template["document_references"]) == {
        "INCOME-A001", "COLLATERAL-A001"
    }


def completed_statuses():
    return {
        "credit": "completed",
        "income": "completed",
        "asset": "completed",
        "collateral": "completed",
    }


def load_test_case(case_id):
    payload = json.loads(
        (PROJECT_ROOT / "data" / "mortgage_test_cases.json").read_text(encoding="utf-8")
    )
    return next(
        case for case in payload["test_cases"] if case["case_id"] == case_id
    )


def test_favorable_case_has_no_deterministic_adverse_findings(helpers):
    result = helpers["evaluate_underwriting_findings"](
        load_test_case("MTG-2025-001")
    )
    assert result["validated_findings"] == []
    assert result["ambiguous_findings"] == []


def test_open_ended_specialist_concern_is_isolated_as_unscored_ambiguity(
    helpers,
):
    proposal = {
        "finding_id": "CREDIT-001",
        "source_agent": "credit",
        "finding_type": "AMBIGUOUS",
        "description": "A material payment-pattern question needs review.",
        "evidence": "Account timing is unclear in the supplied history.",
        "policy_reference": "Section 1.4 Late Payment History",
        "risk_code": None,
        "risk_category": None,
        "severity": None,
        "required_information": [],
    }
    update = helpers["deterministic_finding_validator_node"]({
        "sanitized_data": load_test_case("MTG-2025-001"),
        "specialist_findings": [proposal],
        "rejected_findings": [],
        "resolved_ambiguity_ids": [],
        "submitted_document_references": [],
    })

    assert update["final_findings"] == []
    assert update["rejected_findings"] == []
    assert update["ambiguous_findings"][0]["finding_id"] == "CREDIT-A001"
    assert update["ambiguous_findings"][0]["risk_code"] is None


def test_ordinary_llm_risk_proposal_remains_non_authoritative(helpers):
    proposal = rubric_risk(
        helpers, "MULTIPLE_RECENT_LATES_WITHIN_LIMIT", "CREDIT-001"
    )
    proposal.update({
        "source_agent": "credit",
        "description": "Advisory model proposal.",
        "evidence": "Advisory evidence.",
        "policy_reference": "Section 1.4 Late Payment History",
        "required_information": [],
    })
    update = helpers["deterministic_finding_validator_node"]({
        "sanitized_data": load_test_case("MTG-2025-001"),
        "specialist_findings": [proposal],
        "rejected_findings": [],
        "resolved_ambiguity_ids": [],
        "submitted_document_references": [],
    })

    assert update["final_findings"] == []
    assert update["ambiguous_findings"] == []
    assert update["rejected_findings"][0]["status"] == "NOT_AUTHORITATIVE"


def test_verified_metrics_keep_dti_and_housing_thresholds_distinct(helpers):
    case = load_test_case("MTG-2025-004")
    case["employment"]["monthly_income"] = 9500
    metrics = helpers["build_verified_underwriting_metrics"](case)

    assert metrics["BACK_END_DTI_PERCENT"] == {
        "value": 28.42,
        "threshold": 43,
        "comparison": "MAXIMUM",
        "status": "PASS",
    }
    assert metrics["HOUSING_EXPENSE_RATIO_PERCENT"] == {
        "value": 23.16,
        "threshold": 28,
        "comparison": "MAXIMUM",
        "status": "PASS",
    }


def test_missing_income_and_asset_shortfall_are_both_preserved(helpers):
    result = helpers["evaluate_underwriting_findings"](
        load_test_case("MTG-2025-004")
    )
    assert [
        item["finding_type"] for item in result["validated_findings"]
    ] == ["INFORMATION_GAP", "POLICY_VIOLATION"]
    assert result["ambiguous_findings"] == []


def test_submitted_income_removes_information_gap(helpers):
    case = load_test_case("MTG-2025-004")
    case["employment"]["monthly_income"] = 9500
    result = helpers["evaluate_underwriting_findings"](case)
    assert [
        item["finding_type"] for item in result["validated_findings"]
    ] == ["POLICY_VIOLATION"]
    assert result["validated_findings"][0]["source_agent"] == "asset"


def test_weak_case_produces_rules_and_repair_ambiguity(helpers):
    result = helpers["evaluate_underwriting_findings"](
        load_test_case("MTG-2025-003")
    )
    types = [item["finding_type"] for item in result["validated_findings"]]
    assert "POLICY_VIOLATION" in types
    assert "CONDITION" in types
    assert result["ambiguous_findings"][0]["source_agent"] == "collateral"


def test_case_3_chapter_13_waiting_period_is_enforced(helpers):
    result = helpers["evaluate_underwriting_findings"](
        load_test_case("MTG-2025-003")
    )
    violations = helpers["derive_final_finding_views"](
        result["validated_findings"]
    )["policy_violations"]
    bankruptcy = next(
        item for item in violations
        if item["finding_code"] == "CHAPTER_13_WAITING_PERIOD_NOT_MET"
    )

    assert "months_since_discharge=6" in bankruptcy["evidence"]
    assert "minimum=24" in bankruptcy["evidence"]
    assert bankruptcy["policy_reference"] == (
        "Section 1.2 Bankruptcy Discharge Requirements"
    )


def test_bankruptcy_without_structured_details_requests_information(helpers):
    case = load_test_case("MTG-2025-003")
    case["credit_history"].pop("bankruptcy_details")
    result = helpers["evaluate_underwriting_findings"](case)
    gaps = helpers["derive_final_finding_views"](
        result["validated_findings"]
    )["information_gaps"]

    assert any(
        item["finding_code"] == "BANKRUPTCY_DETAILS_REQUIRED"
        for item in gaps
    )


@pytest.mark.parametrize(
    ("case_id", "violations", "conditions", "gaps", "ambiguities"),
    [
        ("MTG-2025-001", 0, 0, 0, 0),
        ("MTG-2025-002", 0, 2, 1, 1),
        ("MTG-2025-003", 6, 2, 0, 1),
        ("MTG-2025-004", 1, 0, 1, 0),
        ("MTG-2025-005", 0, 0, 0, 0),
        ("MTG-2025-006", 0, 0, 0, 0),
    ],
)
def test_all_fixture_finding_routes(
    helpers, case_id, violations, conditions, gaps, ambiguities
):
    result = helpers["evaluate_underwriting_findings"](
        load_test_case(case_id)
    )
    views = helpers["derive_final_finding_views"](
        result["validated_findings"]
    )

    assert len(views["policy_violations"]) == violations
    assert len(views["conditions"]) == conditions
    assert len(views["information_gaps"]) == gaps
    assert len(result["ambiguous_findings"]) == ambiguities


def test_case_2_does_not_invent_ltv_or_reserve_risk(helpers):
    result = helpers["evaluate_underwriting_findings"](
        load_test_case("MTG-2025-002")
    )
    views = helpers["derive_final_finding_views"](
        result["validated_findings"]
    )

    assert views["risk_flags"] == []
    assert [item["finding_code"] for item in views["conditions"]] == [
        "RECENT_LATE_EXPLANATION_REQUIRED",
        "LARGE_DEPOSIT_DOCUMENTATION_REQUIRED",
    ]


def test_two_recent_lates_create_risk_and_explanation_condition(helpers):
    case = load_test_case("MTG-2025-001")
    case["credit_history"]["late_payments_12mo"] = 2
    result = helpers["evaluate_underwriting_findings"](case)
    views = helpers["derive_final_finding_views"](
        result["validated_findings"]
    )

    assert [item["risk_code"] for item in views["risk_flags"]] == [
        "MULTIPLE_RECENT_LATES_WITHIN_LIMIT"
    ]
    assert views["risk_flags"][0]["severity"] == "MEDIUM"
    assert views["conditions"][0]["finding_code"] == (
        "RECENT_LATE_EXPLANATION_REQUIRED"
    )


def test_borderline_credit_uses_rubric_not_an_invented_band(helpers):
    case = load_test_case("MTG-2025-001")
    case["credit_score"] = 650
    result = helpers["evaluate_underwriting_findings"](case)
    risks = helpers["derive_final_finding_views"](
        result["validated_findings"]
    )["risk_flags"]

    assert len(risks) == 1
    assert risks[0]["risk_code"] == "BORDERLINE_CONVENTIONAL_CREDIT_SCORE"
    assert risks[0]["severity"] == "HIGH"
    assert helpers["calculate_risk_score"](risks) == 30
    conditions = helpers["derive_final_finding_views"](
        result["validated_findings"]
    )["conditions"]
    assert conditions[0]["finding_code"] == (
        "BORDERLINE_CREDIT_COMPENSATING_FACTORS_REQUIRED"
    )


def test_high_severity_risk_routes_to_review_even_below_score_threshold(
    helpers,
):
    risk = rubric_risk(helpers, "BORDERLINE_CONVENTIONAL_CREDIT_SCORE")
    score = helpers["calculate_risk_score"]([risk])

    assert score == 30
    assert helpers["determine_human_review_required"](
        score, [risk], [], "CONDITIONAL_APPROVAL"
    ) is True


def test_low_aggregate_risk_does_not_force_review(helpers):
    risk = rubric_risk(helpers, "MULTIPLE_RECENT_LATES_WITHIN_LIMIT")
    score = helpers["calculate_risk_score"]([risk])

    assert score == 15
    assert helpers["determine_human_review_required"](
        score, [risk], [], "CONDITIONAL_APPROVAL"
    ) is False


def test_declining_income_is_traceable_and_scored_from_rubric(helpers):
    result = helpers["evaluate_underwriting_findings"](
        load_test_case("MTG-2025-003")
    )
    risks = helpers["derive_final_finding_views"](
        result["validated_findings"]
    )["risk_flags"]

    assert [item["risk_code"] for item in risks] == [
        "DECLINING_INCOME_TREND"
    ]
    assert risks[0]["policy_reference"]
    assert helpers["calculate_risk_score"](risks) == 18


def test_case_3_declining_income_fixture_is_internally_consistent():
    case = load_test_case("MTG-2025-003")
    employment = case["employment"]
    details = employment["income_details"]
    prior_income = details["tax_return_income_2023"]
    current_income = details["tax_return_income_2024"]

    assert current_income == employment["monthly_income"] * 12
    assert prior_income > current_income
    assert round((prior_income - current_income) / prior_income * 100, 1) == 25.0


def test_self_employed_decline_uses_case_specific_evidence_and_policy(helpers):
    result = helpers["evaluate_underwriting_findings"](
        load_test_case("MTG-2025-005")
    )
    risk = helpers["derive_final_finding_views"](
        result["validated_findings"]
    )["risk_flags"][0]

    assert "prior_year_income=132000" in risk["evidence"]
    assert "most_recent_year_income=120000" in risk["evidence"]
    assert "declining by 9.1%" in risk["evidence"]
    assert risk["policy_reference"] == "Section 2.3 Self-Employment Income"


def test_negated_declining_income_text_does_not_create_risk(helpers):
    case = load_test_case("MTG-2025-001")
    case["employment"]["income_details"]["employer_confirmation"] = (
        "Income is stable and not declining."
    )
    result = helpers["evaluate_underwriting_findings"](case)
    risks = helpers["derive_final_finding_views"](
        result["validated_findings"]
    )["risk_flags"]

    assert risks == []


def test_hitl_risk_only_case_is_approved_with_nonzero_score(helpers):
    case = load_test_case("MTG-2025-005")
    result = helpers["evaluate_underwriting_findings"](case)
    findings = result["validated_findings"]
    views = helpers["derive_final_finding_views"](findings)

    assert result["ambiguous_findings"] == []
    assert views["policy_violations"] == []
    assert views["conditions"] == []
    assert views["information_gaps"] == []
    assert [item["risk_code"] for item in views["risk_flags"]] == [
        "DECLINING_INCOME_TREND"
    ]

    score = helpers["calculate_risk_score"](views["risk_flags"])
    decision = helpers["determine_underwriting_decision"](
        views["policy_violations"],
        views["conditions"],
        views["information_gaps"],
    )

    assert score == case["expected_risk_score"] == 18
    assert decision == case["expected_decision"] == "APPROVED"
    assert helpers["determine_human_review_required"](
        score, views["risk_flags"], [], decision
    ) is False


def test_case_6_risk_threshold_requires_human_review(helpers):
    case = load_test_case("MTG-2025-006")
    result = helpers["evaluate_underwriting_findings"](case)
    views = helpers["derive_final_finding_views"](
        result["validated_findings"]
    )

    assert result["ambiguous_findings"] == []
    assert views["policy_violations"] == []
    assert views["conditions"] == []
    assert [item["risk_code"] for item in views["risk_flags"]] == [
        "BORDERLINE_CONVENTIONAL_CREDIT_SCORE",
        "HIGH_DTI_ALLOWED_EXCEPTION",
    ]

    score = helpers["calculate_risk_score"](views["risk_flags"])
    decision = helpers["determine_underwriting_decision"](
        views["policy_violations"],
        views["conditions"],
        views["information_gaps"],
    )

    assert score == case["expected_risk_score"] == 65
    assert decision == case["expected_decision"] == "APPROVED"
    assert helpers["determine_human_review_required"](
        score, views["risk_flags"], [], decision
    ) is case["expected_human_review_required"] is True


def test_policy_exception_without_audit_reference_is_not_accepted(helpers):
    case = load_test_case("MTG-2025-006")
    case["policy_exceptions"]["approval_reference"] = ""
    result = helpers["evaluate_underwriting_findings"](case)
    views = helpers["derive_final_finding_views"](
        result["validated_findings"]
    )

    assert [item["finding_code"] for item in views["policy_violations"]] == [
        "BACK_END_DTI_ABOVE_STANDARD_MAXIMUM"
    ]
    assert [item["finding_code"] for item in views["conditions"]] == [
        "BORDERLINE_CREDIT_COMPENSATING_FACTORS_REQUIRED"
    ]


def test_duplicate_final_finding_ids_are_rejected(helpers):
    first = rubric_risk(
        helpers, "MULTIPLE_RECENT_LATES_WITHIN_LIMIT", "DUPLICATE"
    )
    second = rubric_risk(
        helpers, "BORDERLINE_CONVENTIONAL_CREDIT_SCORE", "DUPLICATE"
    )
    with pytest.raises(ValueError, match="Duplicate finding_id"):
        helpers["validate_finding_classification_consistency"]([
            first, second
        ])


def test_risk_score_clarification_excludes_eligibility_findings(helpers):
    clarification = helpers["RISK_SCORE_CLARIFICATION"]
    assert "Policy violations" in clarification
    assert "excluded from risk_score" in clarification
    assert "does not prove universal low risk" in clarification


def test_coordinator_routes_first_pending_specialist(helpers):
    update = helpers["hitl_coordinator_node"]({
        "specialist_status": {
            "credit": "pending",
            "income": "pending",
            "asset": "pending",
            "collateral": "pending",
        },
        "specialist_retry_counts": {},
        "max_specialist_retries": 1,
    })

    assert update["next_agent"] == "credit"
    assert update["specialist_status"]["credit"] == "running"


def test_coordinator_routes_completed_specialists_to_validator(helpers):
    update = helpers["hitl_coordinator_node"]({
        "specialist_status": completed_statuses(),
        "specialist_retry_counts": {},
        "finding_validation_complete": False,
    })
    assert update["next_agent"] == "finding_validator"


def test_validated_information_gap_routes_to_collection(helpers):
    gap = {"finding_id": "INCOME-RULE-001", "source_agent": "income",
           "finding_type": "INFORMATION_GAP"}
    update = helpers["hitl_coordinator_node"]({
        "specialist_status": completed_statuses(),
        "specialist_retry_counts": {},
        "finding_validation_complete": True,
        "critic_result": {"status": "PASSED"},
        "final_findings": [gap],
        "ambiguous_findings": [],
    })
    assert update["next_agent"] == "information_collection"
    assert update["pending_items"] == [gap]


def test_ambiguity_routes_to_critic(helpers):
    update = helpers["hitl_coordinator_node"]({
        "specialist_status": completed_statuses(),
        "specialist_retry_counts": {},
        "finding_validation_complete": True,
        "final_findings": [],
        "ambiguous_findings": [{"finding_id": "COLLATERAL-AMB-001"}],
        "critic_result": None,
    })
    assert update["next_agent"] == "critic"


def test_material_ambiguity_requests_information_before_decision(helpers):
    violation = {
        "finding_id": "CREDIT-D001",
        "source_agent": "credit",
        "finding_type": "POLICY_VIOLATION",
    }
    ambiguity = {
        "finding_id": "COLLATERAL-D001",
        "source_agent": "collateral",
        "finding_type": "AMBIGUOUS",
    }
    update = helpers["hitl_coordinator_node"]({
        "specialist_status": completed_statuses(),
        "specialist_retry_counts": {},
        "finding_validation_complete": True,
        "final_findings": [violation],
        "ambiguous_findings": [ambiguity],
        "critic_result": {
            "status": "MATERIAL_EVIDENCE_REQUIRED",
            "ambiguity_reviews": [],
            "cross_agent_issues": [],
        },
    })

    assert update["next_agent"] == "information_collection"
    assert update["workflow_status"] == "PENDING_INFORMATION"
    assert update["human_review_required"] is False
    assert update["information_target_agents"] == ["collateral"]
    assert update["reasoning_chain"]
    assert update["policy_violations"] == [violation]
    assert update["final_findings"] == [violation]
    assert update["pending_items"][0]["finding_id"] == ambiguity["finding_id"]
    assert update["pending_items"][0]["required_information"]


def test_repair_ambiguity_requests_structured_classification(helpers):
    result = helpers["evaluate_underwriting_findings"](
        load_test_case("MTG-2025-002")
    )
    ambiguity = result["ambiguous_findings"][0]
    update = helpers["hitl_coordinator_node"]({
        "specialist_status": completed_statuses(),
        "specialist_retry_counts": {},
        "finding_validation_complete": True,
        "final_findings": result["validated_findings"],
        "ambiguous_findings": [ambiguity],
        "critic_result": {
            "status": "MATERIAL_EVIDENCE_REQUIRED",
            "ambiguity_reviews": [],
            "cross_agent_issues": [],
        },
    })
    repair_item = next(
        item for item in update["pending_items"]
        if item.get("finding_code") == "PROPERTY_REPAIR_JUDGMENT_REQUIRED"
    )
    required_fields = {
        item["field_or_evidence"]
        for item in repair_item["required_information"]
    }

    assert required_fields == {
        "property.repair_classification",
        "property.repair_holdback_status",
        "collateral_assessment_document",
    }


def test_critic_correction_marks_affected_agents(helpers):
    update = helpers["hitl_coordinator_node"]({
        "specialist_status": completed_statuses(),
        "specialist_retry_counts": {},
        "max_specialist_retries": 1,
        "finding_validation_complete": True,
        "final_findings": [],
        "ambiguous_findings": [{"finding_id": "COLLATERAL-AMB-001"}],
        "critic_result": {
            "status": "CORRECTIONS_REQUIRED",
            "ambiguity_reviews": [{
                "finding_id": "COLLATERAL-AMB-001",
                "source_agent": "collateral",
                "outcome": "CORRECTION_REQUIRED",
                "affected_agents": ["collateral"],
                "feedback": "Clarify repair evidence.",
            }],
            "cross_agent_issues": [],
        },
    })
    assert update["next_agent"] == "coordinator"
    assert update["specialist_status"]["collateral"] == "correction_required"
    assert update["finding_validation_complete"] is False


def test_correction_retry_preserves_authoritative_findings_until_revalidation(
    helpers,
):
    accepted = {
        "finding_id": "CREDIT-D001",
        "source_agent": "credit",
        "finding_type": "CONDITION",
    }
    state = {
        "specialist_status": completed_statuses(),
        "specialist_retry_counts": {},
        "max_specialist_retries": 2,
        "finding_validation_complete": True,
        "final_findings": [accepted],
        "ambiguous_findings": [{
            "finding_id": "COLLATERAL-D001",
            "source_agent": "collateral",
            "finding_type": "AMBIGUOUS",
        }],
        "critic_result": {
            "status": "CORRECTIONS_REQUIRED",
            "ambiguity_reviews": [{
                "finding_id": "COLLATERAL-D001",
                "source_agent": "collateral",
                "outcome": "CORRECTION_REQUIRED",
                "affected_agents": ["collateral"],
                "feedback": "Regenerate the narrative from verified evidence.",
            }],
            "cross_agent_issues": [],
        },
    }

    update = helpers["hitl_coordinator_node"](state)
    merged_state = {**state, **update}

    assert merged_state["final_findings"] == [accepted]
    assert merged_state["specialist_status"]["collateral"] == (
        "correction_required"
    )
    assert merged_state["correction_feedback"]["collateral"][0][
        "finding_id"
    ] == "COLLATERAL-D001"
    assert merged_state["finding_validation_complete"] is False


def test_multiple_corrections_are_recorded_before_routing_retries(helpers):
    state = {
        "specialist_status": completed_statuses(),
        "specialist_retry_counts": {},
        "max_specialist_retries": 2,
        "finding_validation_complete": True,
        "final_findings": [],
        "ambiguous_findings": [
            {"finding_id": "INCOME-A001", "source_agent": "income"},
            {"finding_id": "ASSET-A001", "source_agent": "asset"},
        ],
        "critic_result": {
            "status": "CORRECTIONS_REQUIRED",
            "ambiguity_reviews": [
                {
                    "finding_id": "INCOME-A001",
                    "source_agent": "income",
                    "outcome": "CORRECTION_REQUIRED",
                    "affected_agents": ["income"],
                    "feedback": "Correct income evidence.",
                },
                {
                    "finding_id": "ASSET-A001",
                    "source_agent": "asset",
                    "outcome": "CORRECTION_REQUIRED",
                    "affected_agents": ["asset"],
                    "feedback": "Correct asset evidence.",
                },
            ],
            "cross_agent_issues": [],
        },
    }

    update = helpers["hitl_coordinator_node"](state)

    assert update["specialist_status"]["income"] == "correction_required"
    assert update["specialist_status"]["asset"] == "correction_required"
    assert set(update["correction_feedback"]) == {"income", "asset"}
    assert update["next_agent"] == "coordinator"


def test_coordinator_routes_complete_case_to_decision(helpers):
    update = helpers["hitl_coordinator_node"]({
        "specialist_status": completed_statuses(),
        "specialist_retry_counts": {},
        "finding_validation_complete": True,
        "critic_result": {"status": "PASSED"},
        "final_findings": [],
        "ambiguous_findings": [],
    })

    assert update["next_agent"] == "decision"
    assert update["workflow_status"] == "READY_FOR_DECISION"


def test_coordinator_escalates_exhausted_correction(helpers):
    update = helpers["hitl_coordinator_node"]({
        "specialist_status": completed_statuses(),
        "specialist_retry_counts": {
            "credit": 1, "income": 0, "asset": 0, "collateral": 0
        },
        "max_specialist_retries": 1,
        "finding_validation_complete": True,
        "final_findings": [],
        "ambiguous_findings": [{"finding_id": "CREDIT-AMB-001"}],
        "critic_result": {
            "status": "CORRECTIONS_REQUIRED",
            "ambiguity_reviews": [{
                "finding_id": "CREDIT-AMB-001",
                "source_agent": "credit",
                "outcome": "CORRECTION_REQUIRED",
                "affected_agents": ["credit"],
                "feedback": "Correction still required.",
            }],
            "cross_agent_issues": [],
        },
    })

    assert update["next_agent"] == "human_review"
    assert update["human_review_required"] is True


def test_coordinator_router_only_returns_next_agent(helpers):
    assert helpers["route_from_hitl_coordinator"]({
        "next_agent": "information_collection"
    }) == "information_collection"


def test_empty_information_submission_remains_in_collection(helpers):
    update = helpers["validate_information_submission_node"]({
        "submitted_information": {},
        "submitted_document_references": [],
        "sanitized_data": {},
    })

    assert update["information_submission_completed"] is False
    assert update["workflow_status"] == "PENDING_INFORMATION"
    assert update["next_agent"] == "information_collection"
    assert update["information_validation_errors"]
    assert helpers["route_after_information_validation"](update) == (
        "information_collection"
    )


def test_partial_income_packet_is_rejected(helpers):
    update = helpers["validate_information_submission_node"]({
        "submitted_information": {
            "employment": {"monthly_income": 9500}
        },
        "submitted_document_references": ["DOC-INCOME-001"],
        "information_target_agents": ["income"],
        "pending_items": [{
            "required_information": [
                {
                    "field_or_evidence": "employment.monthly_income",
                    "description": "Verified monthly income",
                },
                {
                    "field_or_evidence": "income_documentation",
                    "description": "Supporting income document",
                },
            ]
        }],
        "sanitized_data": {
            "employment": {
                "employer": "Example Services LLC",
                "position": "Operations Manager",
                "years": 2.5,
                "monthly_income": 0,
                "type": "W2",
                "employment_gap": "No",
                "gap_explanation": "",
                "employment_history": [],
                "income_details": {},
            }
        },
    })

    assert update["information_submission_completed"] is False
    assert "Complete employment packet required" in (
        update["information_validation_errors"][0]
    )
    assert helpers["route_after_information_validation"](update) == (
        "information_collection"
    )


def test_valid_income_submission_prepares_targeted_reanalysis(helpers):
    complete_employment = {
        "employer": "Example Services LLC",
        "position": "Operations Manager",
        "years": 2.5,
        "monthly_income": 9500,
        "type": "W2",
        "employment_gap": "No",
        "gap_explanation": "",
        "employment_history": [{
            "employer": "Example Services LLC",
            "position": "Operations Manager",
            "years": 2.5,
            "income": 114000,
        }],
        "income_details": {
            "base_salary": 114000,
            "bonus_2023": 0,
            "bonus_2024": 0,
            "bonus_stable": False,
            "employer_confirmation": "Verified using DOC-INCOME-001.",
        },
    }
    state = {
        "submitted_information": {
            "employment": complete_employment
        },
        "submitted_document_references": ["DOC-INCOME-001"],
        "information_submission_notes": "Verified current income.",
        "information_target_agents": ["income"],
        "pending_items": [{"finding_type": "INFORMATION_GAP"}],
        "sanitized_data": {
            "employment": {
                **complete_employment,
                "monthly_income": 0,
                "employment_history": [{
                    **complete_employment["employment_history"][0],
                    "income": 0,
                }],
                "income_details": {
                    **complete_employment["income_details"],
                    "base_salary": 0,
                    "employer_confirmation": "Not verified",
                },
            }
        },
        "specialist_status": completed_statuses(),
        "specialist_findings": [
            {"source_agent": "credit", "finding_id": "CREDIT-001"},
            {"source_agent": "income", "finding_id": "INCOME-001"},
            {"source_agent": "asset", "finding_id": "ASSET-001"},
        ],
        "correction_feedback": {},
    }

    update = helpers["validate_information_submission_node"](state)

    assert update["information_submission_completed"] is True
    assert update["workflow_status"] == "IN_PROGRESS"
    assert update["next_agent"] == "coordinator"
    assert update["sanitized_data"]["employment"]["monthly_income"] == 9500
    assert update["specialist_status"]["income"] == "pending"
    # Employment income also affects Asset's large-deposit evaluation.
    assert update["specialist_status"]["asset"] == "pending"
    assert update["specialist_status"]["credit"] == "completed"
    assert update["specialist_findings"] == [
        {"source_agent": "credit", "finding_id": "CREDIT-001"}
    ]
    submitted_evidence = update["correction_feedback"]["income"][0][
        "submitted_evidence"
    ]
    assert "pending_items" not in submitted_evidence
    assert submitted_evidence["information_gap_resolved"] is True
    assert submitted_evidence["provided_information"] == {
        "employment": complete_employment
    }
    assert update["critic_result"] is None
    assert helpers["route_after_information_validation"](update) == "coordinator"


def test_ambiguity_evidence_marks_item_resolved_and_reruns_collateral(helpers):
    property_packet = {
        "purchase_price": 350000,
        "appraised_value": 340000,
        "condition": "C4 - Fair",
        "type": "Single Family Home",
        "required_repairs": 8500,
        "repair_details": (
            "Structural engineer assessment received; repairs must be "
            "completed before closing."
        ),
    }
    update = helpers["validate_information_submission_node"]({
        "submitted_information": {"property": property_packet},
        "submitted_document_references": ["DOC-STRUCTURAL-001"],
        "information_submission_notes": "Expert assessment supplied.",
        "information_target_agents": ["collateral"],
        "pending_items": [{
            "finding_id": "COLLATERAL-D001",
            "source_agent": "collateral",
            "finding_type": "AMBIGUOUS",
            "required_information": [{
                "field_or_evidence": "collateral_assessment_document",
                "description": "Structural assessment",
            }],
        }],
        "resolved_ambiguity_ids": [],
        "sanitized_data": {"property": property_packet},
        "specialist_status": completed_statuses(),
        "specialist_findings": [],
        "correction_feedback": {},
    })

    assert update["information_submission_completed"] is True
    assert update["resolved_ambiguity_ids"] == ["COLLATERAL-D001"]
    assert update["specialist_status"]["collateral"] == "pending"
    assert update["workflow_status"] == "IN_PROGRESS"
    assert update["next_agent"] == "coordinator"
    assert helpers["route_after_information_validation"](update) == "coordinator"


def test_resolved_case_2_repairs_become_authoritative_condition(helpers):
    case = json.loads(
        (PROJECT_ROOT / "data" / "mortgage_test_cases.json").read_text(encoding="utf-8")
    )["test_cases"][1]
    case["property"]["condo_project_status"] = "PROJECT_REVIEW_APPROVED"
    case["property"]["repair_classification"] = "MINOR"
    case["property"]["repair_holdback_status"] = (
        "ELIGIBLE_SUBJECT_TO_LENDER_APPROVAL"
    )
    for deposit in case["assets"]["recent_deposits"]:
        deposit["verification_status"] = "VERIFIED"
        deposit["document_reference"] = "DOC-DEPOSIT-VERIFIED"
    update = helpers["deterministic_finding_validator_node"]({
        "sanitized_data": case,
        "specialist_findings": [],
        "rejected_findings": [],
        "resolved_ambiguity_ids": ["COLLATERAL-A001"],
        "submitted_document_references": ["DOC-PROPERTY-002"],
    })
    views = helpers["derive_final_finding_views"](
        update["final_findings"]
    )

    assert update["ambiguous_findings"] == []
    assert len(views["conditions"]) == 2
    assert {item["source_agent"] for item in views["conditions"]} == {
        "credit", "collateral"
    }
    collateral_condition = next(
        item for item in views["conditions"]
        if item["source_agent"] == "collateral"
    )
    assert "repair holdback" in collateral_condition["description"]
    assert helpers["determine_underwriting_decision"](
        views["policy_violations"],
        views["conditions"],
        views["information_gaps"],
    ) == "CONDITIONAL_APPROVAL"


def test_resolved_case_3_repairs_do_not_override_denial(helpers):
    case = json.loads(
        (PROJECT_ROOT / "data" / "mortgage_test_cases.json").read_text(encoding="utf-8")
    )["test_cases"][2]
    case["property"]["repair_classification"] = "MATERIAL"
    case["property"]["repair_holdback_status"] = "NOT_AUTHORIZED"
    update = helpers["deterministic_finding_validator_node"]({
        "sanitized_data": case,
        "specialist_findings": [],
        "rejected_findings": [],
        "resolved_ambiguity_ids": ["COLLATERAL-A001"],
        "submitted_document_references": ["DOC-STRUCTURAL-003"],
    })
    views = helpers["derive_final_finding_views"](
        update["final_findings"]
    )

    assert views["conditions"]
    assert views["policy_violations"]
    collateral_condition = next(
        item for item in views["conditions"]
        if item["source_agent"] == "collateral"
    )
    assert "No repair-holdback alternative is authorized" in (
        collateral_condition["description"]
    )
    assert helpers["determine_underwriting_decision"](
        views["policy_violations"],
        views["conditions"],
        views["information_gaps"],
    ) == "DENIED"


def test_case_2_requires_condo_status_before_decision(helpers):
    result = helpers["evaluate_underwriting_findings"](
        load_test_case("MTG-2025-002")
    )
    views = helpers["derive_final_finding_views"](
        result["validated_findings"]
    )

    assert [item["finding_code"] for item in views["information_gaps"]] == [
        "CONDO_PROJECT_STATUS_REQUIRED"
    ]
    assert views["information_gaps"][0]["finding_id"] == "COLLATERAL-I001"
    assert result["ambiguous_findings"][0]["finding_id"] == "COLLATERAL-A001"


def test_approved_condo_status_clears_information_gap(helpers):
    case = load_test_case("MTG-2025-002")
    case["property"]["condo_project_status"] = "PROJECT_REVIEW_APPROVED"
    result = helpers["evaluate_underwriting_findings"](case)
    views = helpers["derive_final_finding_views"](
        result["validated_findings"]
    )

    assert views["information_gaps"] == []
    assert views["policy_violations"] == []


def test_each_material_deposit_needs_its_own_verification(helpers):
    case = load_test_case("MTG-2025-001")
    case["assets"]["recent_deposits"][1]["document_reference"] = ""
    result = helpers["evaluate_underwriting_findings"](case)
    conditions = helpers["derive_final_finding_views"](
        result["validated_findings"]
    )["conditions"]

    assert [item["finding_code"] for item in conditions] == [
        "LARGE_DEPOSIT_DOCUMENTATION_REQUIRED"
    ]
    assert "2024-11-30" in conditions[0]["evidence"]


def test_approved_dti_exception_is_visible_in_verified_metric(helpers):
    metrics = helpers["build_verified_underwriting_metrics"](
        load_test_case("MTG-2025-006")
    )
    dti = metrics["BACK_END_DTI_PERCENT"]

    assert dti["base_status"] == "FAIL"
    assert dti["exception_status"] == "APPROVED"
    assert dti["effective_status"] == "PASS_WITH_EXCEPTION"
    assert dti["exception_reference"]


def test_governed_memo_preserves_authoritative_sections(helpers):
    views = {
        "policy_violations": [{
            "finding_id": "CREDIT-D001",
            "source_agent": "credit",
            "description": "Credit score below minimum.",
            "evidence": "score=600",
            "policy_reference": "Section 1.1",
        }],
        "conditions": [],
        "risk_flags": [],
    }
    memo_input = helpers["build_memo_input"](
        {"case_id": "CASE-1", "verified_metrics": {}},
        "DENIED",
        0,
        views,
    )
    memo = helpers["render_governed_memo"](
        memo_input,
        "The policy violation determines eligibility; risk score does not.",
    )

    assert "Decision: DENIED" in memo
    assert "Risk Score: 0" in memo
    assert "CREDIT-D001" in memo
    assert helpers["validate_decision_memo"](memo, memo_input) == []


def test_memo_validator_rejects_contradictory_narrative(helpers):
    views = {
        "policy_violations": [],
        "conditions": [{
            "finding_id": "ASSET-D001",
            "source_agent": "asset",
            "description": "Document deposit.",
            "evidence": "deposit=5000",
            "policy_reference": "Section 3.3",
        }],
        "risk_flags": [],
    }
    memo_input = helpers["build_memo_input"](
        {"case_id": "CASE-2", "verified_metrics": {}},
        "CONDITIONAL_APPROVAL",
        0,
        views,
    )
    memo = helpers["render_governed_memo"](
        memo_input, "There are no conditions for closing."
    )

    assert "Memo contradicts nonempty conditions." in (
        helpers["validate_decision_memo"](memo, memo_input)
    )


def test_memo_validator_rejects_repeated_rationale_sections(helpers):
    views = {
        "policy_violations": [],
        "conditions": [],
        "risk_flags": [],
    }
    memo_input = helpers["build_memo_input"](
        {"case_id": "CASE-CLEAN-MEMO", "verified_metrics": {}},
        "APPROVED",
        0,
        views,
    )
    memo = helpers["render_governed_memo"](
        memo_input, "**Eligibility Violations:** None."
    )

    assert "Rationale repeats authoritative memo sections." in (
        helpers["validate_decision_memo"](memo, memo_input)
    )


def test_memo_validator_allows_section_concepts_in_plain_prose(helpers):
    views = {
        "policy_violations": [],
        "conditions": [],
        "risk_flags": [],
    }
    memo_input = helpers["build_memo_input"](
        {"case_id": "CASE-PLAIN-PROSE", "verified_metrics": {}},
        "APPROVED",
        0,
        views,
    )
    memo = helpers["render_governed_memo"](
        memo_input,
        (
            "No eligibility violations or closing conditions remain, and no "
            "compensable risk flags were validated."
        ),
    )

    assert "Rationale repeats authoritative memo sections." not in (
        helpers["validate_decision_memo"](memo, memo_input)
    )


def test_memo_validator_rejects_incorrect_zero_risk_wording(helpers):
    views = {
        "policy_violations": [],
        "conditions": [],
        "risk_flags": [],
    }
    memo_input = helpers["build_memo_input"](
        {"case_id": "CASE-ZERO-RISK", "verified_metrics": {}},
        "APPROVED",
        0,
        views,
    )
    memo = helpers["render_governed_memo"](
        memo_input, "All evaluated risk flags are validated."
    )

    assert (
        "Risk score 0 must mean no compensable risk flags were validated."
        in helpers["validate_decision_memo"](memo, memo_input)
    )


def test_human_decision_is_normalized_before_validation(helpers):
    update = helpers["validate_human_review_node"]({
        "human_decision": "conditional approval",
        "human_notes": "Reviewer supplied a sufficiently detailed justification.",
        "human_conditions": ["Provide final repair certification."],
    })

    assert update["human_decision"] == "CONDITIONAL_APPROVAL"
    assert update["human_review_completed"] is True
    assert update["next_agent"] == "finalization"


def test_safe_checkpoint_view_excludes_original_applicant_data(helpers):
    view = helpers["build_safe_checkpoint_view"]({
        "case_id": "CASE-PII",
        "applicant_data": {"ssn": "123-45-6789", "name": "Private Name"},
        "sanitized_data": {"ssn": "***-**-6789", "name": "[APPLICANT_NAME]"},
        "workflow_status": "IN_PROGRESS",
        "final_reconciled_memo": "Sanitized final memo.",
    }, include_details=True)

    assert "applicant_data" not in view
    assert view["sanitized_data"]["name"] == "[NAME]"
    assert "decision_memo" not in view
    assert "final_reconciled_memo" not in view
    assert view["final_memo"] == "Sanitized final memo."


def test_default_checkpoint_view_is_compact(helpers):
    view = helpers["build_safe_checkpoint_view"]({
        "case_id": "CASE-1",
        "final_findings": [{"finding_id": "R-1"}],
        "risk_flags": [{"finding_id": "R-1"}],
        "decision_memo": "Long memo",
        "sanitized_data": {"loan": {"amount": 100000}},
        "audit_log": [{"event": "ONE"}],
    })

    assert view["finding_counts"]["risk"] == 1
    assert view["audit_event_count"] == 1
    assert view["memo_available"] is True
    assert "final_memo" not in view
    assert "sanitized_data" not in view


def test_specialist_cannot_propose_borderline_risk_for_strong_score(helpers):
    with pytest.raises(ValueError, match="620 through 659"):
        helpers["validate_specialist_proposal_applicability"](
            {"risk_code": "BORDERLINE_CONVENTIONAL_CREDIT_SCORE"},
            {"sanitized_data": load_test_case("MTG-2025-001")},
        )


def test_information_packet_rejects_unrequested_domain(helpers):
    update = helpers["validate_information_submission_node"]({
        "submitted_information": {
            "employment": {"monthly_income": 9500},
            "assets": {"checking": 50000},
        },
        "submitted_document_references": ["DOC-INCOME-001"],
        "information_target_agents": ["income"],
        "sanitized_data": {
            "employment": {"monthly_income": 0},
            "assets": {"checking": 10000},
        },
    })

    assert update["information_submission_completed"] is False
    assert any(
        "not authorized" in error
        for error in update["information_validation_errors"]
    )


def test_case_4_fixture_represents_pending_income_information():
    fixture_path = PROJECT_ROOT / "data" / "mortgage_test_cases.json"
    cases = json.loads(fixture_path.read_text(encoding="utf-8"))["test_cases"]
    case = next(item for item in cases if item["case_id"] == "MTG-2025-004")

    assert case["employment"]["monthly_income"] == 0
    assert case["employment"]["income_details"]["employer_confirmation"]
    liquid_assets = case["assets"]["liquid_assets_total"]
    upfront_funds = (
        case["loan"]["down_payment"] + case["loan"]["closing_costs"]
    )
    post_closing_reserves = liquid_assets - upfront_funds
    assert post_closing_reserves == -2500
    assert case["assets"]["reported_reserves_months"] == 8
    assert "reserves_months" not in case["assets"]
    assert case["expected_decision"] == "PENDING_INFORMATION"


def test_all_fixtures_label_reserve_months_as_reported():
    fixture_path = PROJECT_ROOT / "data" / "mortgage_test_cases.json"
    cases = json.loads(fixture_path.read_text(encoding="utf-8"))["test_cases"]

    for case in cases:
        assert "reported_reserves_months" in case["assets"]
        assert "reserves_months" not in case["assets"]


def test_plain_cell_runner_builds_isolated_runs_for_all_six_cases(helpers):
    fixtures = json.loads(
        (PROJECT_ROOT / "data" / "mortgage_test_cases.json").read_text(encoding="utf-8")
    )["test_cases"]
    sessions = [
        helpers["build_plain_hitl_run"](case, run_id=f"TEST-RUN-{index}")
        for index, case in enumerate(fixtures, start=1)
    ]

    assert len(sessions) == 6
    assert len({session["config"]["configurable"]["thread_id"] for session in sessions}) == 6
    for index, (case, session) in enumerate(zip(fixtures, sessions), start=1):
        assert session["case_id"] == case["case_id"]
        assert session["workflow_run_id"] == f"TEST-RUN-{index}"
        graph_input = session["inputs"]["applicant_data"]
        assert graph_input["name"] == "[NAME]"
        assert graph_input["ssn"] == "[SSN]"
        assert graph_input["email"] == "[EMAIL]"
        assert graph_input["phone"] == "[PHONE]"
        assert graph_input["address"] == "[ADDRESS]"
        assert graph_input["loan"] == case["loan"]
        assert session["inputs"]["applicant_data"] is not case
        assert session["interrupt_payload"] is None


def test_every_json_case_has_a_notebook_summary(helpers):
    fixtures = json.loads(
        (PROJECT_ROOT / "data" / "mortgage_test_cases.json").read_text(encoding="utf-8")
    )["test_cases"]
    summaries = helpers["HITL_CASE_SUMMARIES"]

    assert set(summaries) == {case["case_id"] for case in fixtures}
    for summary in summaries.values():
        assert summary["title"]
        assert summary["purpose"]
        assert summary["expected_path"]
        assert summary["expected_result"]


def test_case_summary_prints_scenario_contract(helpers, capsys):
    helpers["print_hitl_case_summary"](
        load_test_case("MTG-2025-006")
    )
    output = capsys.readouterr().out

    assert "MTG-2025-006" in output
    assert "Purpose:" in output
    assert "Expected path:" in output
    assert "Expected result:" in output
    assert "risk score 65" in output


def test_plain_cell_interrupt_extraction(helpers):
    class FakeInterrupt:
        value = {"interrupt_type": "INFORMATION_COLLECTION"}

    assert helpers["extract_plain_interrupt"]({}) is None
    assert helpers["extract_plain_interrupt"]({
        "__interrupt__": [FakeInterrupt()]
    }) == {"interrupt_type": "INFORMATION_COLLECTION"}


