"""Extracted from Project 3; executable without Jupyter or notebook side effects."""
from __future__ import annotations
import json
import re
import operator
from copy import deepcopy
from datetime import datetime
from typing import TypedDict, Annotated, List, Dict, Any, Optional
from langchain_core.messages import HumanMessage, SystemMessage
from .tools import (calculate_dti_ratio, calculate_ltv_ratio, calculate_reserves,
    calculate_housing_expense_ratio, check_credit_score_policy, check_large_deposits,
    calculate_total_debt_obligations)
from .prompts import (CREDIT_ANALYST_SYSTEM_PROMPT, INCOME_ANALYST_SYSTEM_PROMPT,
    ASSET_ANALYST_SYSTEM_PROMPT, COLLATERAL_ANALYST_SYSTEM_PROMPT,
    build_credit_user_prompt, build_income_user_prompt, build_asset_user_prompt,
    build_collateral_user_prompt)
from .runtime import get_model, get_policy_store, retrieve_relevant_policies
from .evidence import deposit_evidence, unsupported_deposit_claim
from .critic_review import review_reports
class  UnderwritingState(TypedDict):
    """The complete state of a loan application as it moves through the system."""

    # Application Information
    case_id: str
    applicant_data: Dict[str, Any]
    sanitized_data: Dict[str, Any]

    # Agent Analysis Results
    credit_analysis: Optional[str]
    income_analysis: Optional[str]
    asset_analysis: Optional[str]
    collateral_analysis: Optional[str]

    # Coordination & Decision
    critic_review: Optional[str]
    decision_memo: Optional[str]
    final_decision: Optional[str]  # APPROVED, DENIED, CONDITIONAL_APPROVAL
    risk_score: Optional[int]  # 0-100
    risk_flags: List[str]

    # Workflow Control
    next_agent: Optional[str]
    analysis_complete: bool
    human_review_required: bool
    human_review_completed: bool
    human_notes: Optional[str]

    # Compliance
    bias_flags: List[str]
    policy_violations: List[str]

    # Audit Trail
    reasoning_chain: Annotated[List[str], operator.add]  # LangGraph appends node audit entries
    timestamp: str

def sanitize_pii(data: Dict[str, Any]) -> Dict[str, Any]:
    """Remove or redact personally identifiable information.

    Args:
        data: Raw application data

    Returns:
        Sanitized data safe for LLM processing
    """
    # TODO (production): Current fixtures keep direct PII at the top level, so a shallow copy
    # is sufficient for the replacements below. Use copy.deepcopy() or a recursive/schema-based
    # sanitizer before supporting nested PII (for example, co-borrowers or free-text metadata).
    sanitized = data.copy()

    # Redact SSN (keep last 4 digits)
    if 'ssn' in sanitized:
        ssn = sanitized['ssn']
        sanitized['ssn'] = f"***-**-{ssn[-4:]}" if len(ssn) >= 4 else "***-**-XXXX"

    # Replace full names with placeholders
    if 'name' in sanitized:
        sanitized['name'] = "[APPLICANT_NAME]"

    # Redact addresses
    if 'address' in sanitized:
        sanitized['address'] = "[ADDRESS]"

    # Mask phone numbers
    if 'phone' in sanitized:
        phone = sanitized['phone']
        sanitized['phone'] = f"***-***-{phone[-4:]}" if len(phone) >= 4 else "***-***-XXXX"

    if 'email' in sanitized:
        sanitized['email'] = "[EMAIL]"

    return sanitized

def detect_bias_signals(analysis: str, applicant_data: Dict[str, Any]) -> List[str]:
    """Check for potential Fair Lending Act violations.

    Args:
        analysis: Agent's analysis text
        applicant_data: Applicant information

    Returns:
        List of detected bias flags
    """
    flags = []

    # Protected characteristics that shouldn't influence decisions
    protected_terms = [
        'race', 'color', 'religion', 'national origin',
        'sex', 'marital status', 'age', 'gender',
        'disability', 'familial status'
    ]

    # Check if analysis mentions protected characteristics
    analysis_lower = analysis.lower()
    for term in protected_terms:
        #if term in analysis_lower: --wrong match, e.g., "mortgage" contains "age"
        if re.search(rf"\b{re.escape(term)}\b", analysis_lower): # ---  age matches the standalone word age, but not mortgage. ---
            flags.append(f"Analysis mentions protected characteristic: {term}")

    # Check for zip code-based discrimination
    if 'zip' in applicant_data or 'zipcode' in applicant_data:
        if 'neighborhood' in analysis_lower or 'area' in analysis_lower:
            flags.append("Potential geographic bias - review for Fair Lending compliance")

    return flags

VALID_LOAN_PROGRAMS = {
    "CONVENTIONAL", "FHA", "VA", "USDA", "JUMBO"
}

def validate_loan_program(app_data: Dict[str, Any]) -> str:
    """Return the authoritative loan program or reject invalid input."""
    loan_program = app_data.get("loan", {}).get("program")
    if loan_program not in VALID_LOAN_PROGRAMS:
        raise ValueError(
            "loan.program must be one of: "
            + ", ".join(sorted(VALID_LOAN_PROGRAMS))
        )
    return loan_program

def initialize_application(state: UnderwritingState
) -> UnderwritingState:
    """
    Initialize a new application with sanitized data.
    """
    # Sanitize PII
    #sanitized = sanitize_pii(state["applicant_data"])
    validate_loan_program(state["applicant_data"])

    return {
        **state,
        "analysis_complete": False,
        "human_review_required": False,
        "human_review_completed": False,
        "bias_flags": [],
        "policy_violations": [],
        "risk_flags": [],
        "reasoning_chain": [f"Application {state.get('case_id')} initialized"],
        "timestamp": datetime.now().isoformat()
    }

def sanitize_pii_node(state: UnderwritingState) -> UnderwritingState:
    """
    Node wrapper for PII sanitization.
    """
    sanitized = sanitize_pii(state["applicant_data"])
    return {
        **state,
        "sanitized_data": sanitized
    }

from typing import Literal, Union

from pydantic import BaseModel, Field, model_validator

HITL_IMPLEMENTATION_VERSION = "2026-09-09-state-privacy-v14"

RISK_SCORE_CLARIFICATION = (
    "risk_flags contains only validated, policy-supported concerns that "
    "remain within an allowable policy path and do not fail an applicable "
    "rule. risk_score summarizes only those risk_flags. Policy violations, "
    "conditions, information gaps, and agent/system failures are evaluated "
    "separately and excluded from risk_score. Therefore, risk_score=0 means "
    "no such risk flags were validated; it does not prove universal low risk "
    "or policy eligibility. The same issue must not be counted as both a "
    "RISK and a POLICY_VIOLATION."
)

KNOWN_STRUCTURED_OUTPUT_WARNING = (
    r"(?s).*PydanticSerializationUnexpectedValue.*"
    r"field_name='parsed'.*"
)

def invoke_structured_output(runnable, messages):
    """Invoke structured output while hiding only the reproduced warning."""

    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=KNOWN_STRUCTURED_OUTPUT_WARNING,
            category=UserWarning,
            module=r"pydantic\.main",
        )
        return runnable.invoke(messages)

DIRECT_IDENTIFIER_KEYS = {"name", "ssn", "email", "phone", "address"}

DIRECT_IDENTIFIER_PATTERNS = (
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    (re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I), "[EMAIL]"),
    (re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}(?!\d)"), "[PHONE]"),
)

def redact_direct_identifiers(value: Any) -> Any:
    """Recursively redact explicit PII keys and common direct-ID patterns."""

    if isinstance(value, dict):
        return {
            key: (
                f"[{str(key).upper()}]"
                if str(key).lower() in DIRECT_IDENTIFIER_KEYS
                else redact_direct_identifiers(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_direct_identifiers(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_direct_identifiers(item) for item in value)
    if isinstance(value, str):
        redacted = value
        for pattern, replacement in DIRECT_IDENTIFIER_PATTERNS:
            redacted = pattern.sub(replacement, redacted)
        return redacted
    return deepcopy(value)

def find_direct_identifier_paths(value: Any, path: str = "") -> List[str]:
    """Return nested paths whose field names directly identify an applicant."""

    paths = []
    if isinstance(value, dict):
        for key, item in value.items():
            child = f"{path}.{key}" if path else str(key)
            if str(key).lower() in DIRECT_IDENTIFIER_KEYS:
                paths.append(child)
            else:
                paths.extend(find_direct_identifier_paths(item, child))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            paths.extend(find_direct_identifier_paths(item, f"{path}[{index}]"))
    return paths

def sanitize_hitl_input(data: Dict[str, Any]) -> Dict[str, Any]:
    """Create the recursively redacted application passed into the HITL graph."""

    return redact_direct_identifiers(deepcopy(data))

def replace_agent_bias_flags(
    existing: List[str], source_agent: str, detected: List[str]
) -> List[str]:
    """Replace one specialist's bias scan instead of retaining stale flags."""

    prefix = f"{source_agent}: "
    retained = [
        flag for flag in existing
        if not (isinstance(flag, str) and flag.startswith(prefix))
    ]
    current = [f"{prefix}{flag}" for flag in detected]
    return list(dict.fromkeys(retained + current))

def make_audit_event(
    state: Dict[str, Any],
    node: str,
    event: str,
    status: str = "SUCCESS",
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Create a PII-free structured workflow audit event."""

    return {
        "timestamp": datetime.now().isoformat(),
        "case_id": state.get("case_id"),
        "workflow_run_id": state.get("workflow_run_id"),
        "node": node,
        "event": event,
        "status": status,
        "details": redact_direct_identifiers(details or {}),
    }

RISK_RUBRIC = {
    "version": "PROJECT_RISK_RUBRIC_V1",
    "policy_source": "underwriting_policies.pdf",
    "score_scope": RISK_SCORE_CLARIFICATION,
    # The PDF identifies risk signals, but it does not assign numeric
    # weights or points. These scoring values are project-defined.
    "category_weights": {
        "CREDIT": 0.30,
        "CAPACITY": 0.35,
        "LIQUIDITY": 0.20,
        "COLLATERAL": 0.15,
    },
    "severity_scores": {"LOW": 25, "MEDIUM": 50, "HIGH": 100},
    "severity_order": {"LOW": 1, "MEDIUM": 2, "HIGH": 3},
    "aggregation": "HIGHEST_SEVERITY_PER_CATEGORY",
    "rules": {
        "BORDERLINE_CONVENTIONAL_CREDIT_SCORE": {
            "source_agent": "credit",
            "category": "CREDIT",
            "severity": "HIGH",
            "policy_reference": (
                "Section 1.1 Credit Score Requirements; "
                "Section 3.1 Reserve Requirements"
            ),
            "policy_basis": (
                "Scores from 620 through 659 require significant compensating "
                "factors, and borderline credit is identified as a high-risk profile."
            ),
            "evidence_requirements": [
                "loan.program", "credit_score", "reserve_months",
                "dti", "down_payment_percentage",
                "employment_tenure", "housing_payment_history",
            ],
            "evaluation_mode": "DETERMINISTIC",
            "scoring_basis": "PROJECT_DEFINED",
            "exclusive_violation_codes": ["CREDIT_SCORE_BELOW_MINIMUM"],
            "scored": True,
        },
        "MULTIPLE_RECENT_LATES_WITHIN_LIMIT": {
            "source_agent": "credit",
            "category": "CREDIT",
            "severity": "MEDIUM",
            "policy_reference": "Section 1.4 Late Payment History",
            "policy_basis": (
                "Multiple recent late payments indicate higher risk even when "
                "the count remains within the stated maximum."
            ),
            "evidence_requirements": [
                "late_payments_12mo", "late_payment_severity",
                "account_type", "letter_of_explanation",
            ],
            "evaluation_mode": "DETERMINISTIC",
            "scoring_basis": "PROJECT_DEFINED",
            "exclusive_violation_codes": ["RECENT_LATES_ABOVE_MAXIMUM"],
            "scored": True,
        },
        "DECLINING_INCOME_TREND": {
            "source_agent": "income",
            "category": "CAPACITY",
            "severity": "MEDIUM",
            "policy_reference": (
                "Section 2.3 Self-Employment Income; "
                "Section 2.4 Bonus, Overtime, and Commission Income"
            ),
            "policy_basis": (
                "Income must be stable or increasing; a declining trend requires "
                "explanation, use of a lower amount, or exclusion."
            ),
            "evidence_requirements": [
                "two_year_income_history", "year_to_date_income",
                "income_source_type", "decline_explanation",
                "recovery_evidence",
            ],
            "evaluation_mode": "HYBRID_VERIFIED_TEXT_SIGNAL",
            "scoring_basis": "PROJECT_DEFINED",
            "exclusive_violation_codes": [],
            "scored": True,
        },
        "PRIOR_MORTGAGE_CREDIT_EVENT_AFTER_WAITING_PERIOD": {
            "source_agent": "credit",
            "category": "CREDIT",
            "severity": "HIGH",
            "policy_reference": "Section 1.3 Foreclosure and Short Sale History",
            "policy_basis": "Prior mortgage credit events indicate significant mortgage credit risk.",
            "evidence_requirements": [
                "event_type", "completion_date", "loan_program",
                "waiting_period_result", "reestablished_credit",
            ],
            "evaluation_mode": "MANUAL_UNTIL_DATES_ARE_STRUCTURED",
            "scoring_basis": "PROJECT_DEFINED",
            "exclusive_violation_codes": [],
            "scored": True,
        },
        "MULTIPLE_UNEXPLAINED_EMPLOYMENT_GAPS": {
            "source_agent": "income",
            "category": "CAPACITY",
            "severity": "MEDIUM",
            "policy_reference": "Section 2.2 Employment Gaps and Interruptions",
            "policy_basis": (
                "Multiple unexplained gaps or prolonged unemployment require "
                "offsetting factors."
            ),
            "evidence_requirements": [
                "employment_timeline", "gap_durations",
                "gap_explanations", "offsetting_factors",
            ],
            "evaluation_mode": "MANUAL_TEXT_EXTRACTION",
            "scoring_basis": "PROJECT_DEFINED",
            "exclusive_violation_codes": [],
            "scored": True,
        },
        "LIMITED_EMPLOYMENT_HISTORY_EXCEPTION": {
            "source_agent": "income",
            "category": "CAPACITY",
            "severity": "HIGH",
            "policy_reference": (
                "Section 2.1 Employment History Requirements; "
                "Section 3.1 Reserve Requirements"
            ),
            "policy_basis": (
                "Limited employment history is identified as a high-risk "
                "profile when an applicable eligibility exception is used."
            ),
            "evidence_requirements": [
                "employment_history", "current_tenure",
                "career_change_or_education_exception", "reserve_months",
            ],
            "evaluation_mode": "MANUAL_APPLICABILITY_REVIEW",
            "scoring_basis": "PROJECT_DEFINED",
            "exclusive_violation_codes": [],
            "scored": True,
        },
        "NEW_SELF_EMPLOYMENT_UNDER_TWO_YEARS": {
            "source_agent": "income",
            "category": "CAPACITY",
            "severity": "HIGH",
            "policy_reference": (
                "Section 2.3 Self-Employment Income; "
                "Section 3.1 Reserve Requirements"
            ),
            "policy_basis": (
                "Eligible self-employment under two years requires additional "
                "support and is identified as a high-risk profile."
            ),
            "evidence_requirements": [
                "ownership_percentage", "business_start_date",
                "same_line_experience", "tax_return",
                "business_viability", "reserve_months",
            ],
            "evaluation_mode": "MANUAL_APPLICABILITY_REVIEW",
            "scoring_basis": "PROJECT_DEFINED",
            "exclusive_violation_codes": [],
            "scored": True,
        },
        "HIGH_DTI_ALLOWED_EXCEPTION": {
            "source_agent": "income",
            "category": "CAPACITY",
            "severity": "HIGH",
            "policy_reference": (
                "Section 2.6 Debt-to-Income Ratio Requirements; "
                "Section 3.1 Reserve Requirements"
            ),
            "policy_basis": (
                "Higher ratios may be acceptable with compensating factors, "
                "while high DTI is identified as a high-risk profile."
            ),
            "evidence_requirements": [
                "verified_dti", "loan_program", "credit_score",
                "reserve_months", "down_payment_percentage",
                "housing_payment_increase", "exception_approval",
            ],
            "evaluation_mode": "MANUAL_EXCEPTION_APPROVAL",
            "scoring_basis": "PROJECT_DEFINED",
            "exclusive_violation_codes": ["BACK_END_DTI_ABOVE_STANDARD_MAXIMUM"],
            "scored": True,
        },
        "UNUSUAL_DEPOSIT_PATTERN": {
            "source_agent": "asset",
            "category": "LIQUIDITY",
            "severity": "HIGH",
            "policy_reference": "Section 3.3 Large Deposit Requirements",
            "policy_basis": (
                "Unusual deposit patterns may indicate undisclosed debt or fraud."
            ),
            "evidence_requirements": [
                "bank_transactions", "deposit_sources",
                "income_comparison", "supporting_documents",
            ],
            "evaluation_mode": "MATERIAL_AMBIGUITY",
            "scoring_basis": "PROJECT_DEFINED",
            "exclusive_violation_codes": [],
            "scored": True,
        },
        "DECLINING_MARKET_WITH_COMPENSATING_FACTORS": {
            "source_agent": "collateral",
            "category": "COLLATERAL",
            "severity": "HIGH",
            "policy_reference": "Section 4.4 Acceptable Property Types",
            "policy_basis": (
                "Property in a declining market without compensating factors "
                "is ineligible."
            ),
            "evidence_requirements": [
                "appraisal_market_trend", "comparable_sales",
                "compensating_factors",
            ],
            "evaluation_mode": "MATERIAL_AMBIGUITY",
            "scoring_basis": "PROJECT_DEFINED",
            "exclusive_violation_codes": [],
            "scored": True,
        },
    },
}

AgentName = Literal["credit", "income", "asset", "collateral"]

class InformationGap(BaseModel):
    """Specific evidence absent from the current case."""

    field_or_evidence: str
    description: str
    why_required: str

class SpecialistFinding(BaseModel):
    """A risk or policy concern proposed by a specialist."""

    source_agent: AgentName
    finding_type: Literal[
        "RISK", "POLICY_VIOLATION", "CONDITION",
        "INFORMATION_GAP", "AMBIGUOUS"
    ]
    description: str
    evidence: str
    policy_reference: str
    risk_code: Optional[str] = None
    risk_category: Optional[Literal[
        "CREDIT", "CAPACITY", "LIQUIDITY", "COLLATERAL"
    ]] = None
    severity: Optional[Literal["LOW", "MEDIUM", "HIGH"]] = None
    required_information: List[InformationGap] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_type_specific_fields(self):
        if not self.policy_reference.strip():
            raise ValueError(
                "Every finding requires a relevant policy reference."
            )
        if self.finding_type == "RISK":
            rule = RISK_RUBRIC["rules"].get(self.risk_code)
            if rule is None or not rule.get("scored"):
                raise ValueError("RISK requires an approved scored risk_code.")
            if self.risk_category is None or self.severity is None:
                raise ValueError(
                    "RISK requires risk_category and severity."
                )
            if self.risk_category != rule["category"]:
                raise ValueError("RISK category must match RISK_RUBRIC.")
            if self.severity != rule["severity"]:
                raise ValueError("RISK severity must match RISK_RUBRIC.")
        elif (
            self.risk_code is not None
            or self.risk_category is not None
            or self.severity is not None
        ):
            raise ValueError(
                "Only RISK findings may include risk_code, risk_category, or severity."
            )
        if self.finding_type == "INFORMATION_GAP":
            if not self.required_information:
                raise ValueError(
                    "INFORMATION_GAP requires required_information."
                )
        elif self.required_information:
            raise ValueError(
                "Only INFORMATION_GAP may include required_information."
            )
        return self

class RawSpecialistFinding(BaseModel):
    """Closed transport schema; semantic rules run per finding later."""

    source_agent: str
    finding_type: str
    description: str
    evidence: str
    policy_reference: str
    risk_code: Optional[str] = None
    risk_category: Optional[str]
    severity: Optional[str]
    required_information: List[InformationGap]

class StructuredSpecialistResult(BaseModel):
    """One specialist call returns narrative plus advisory raw findings.

    Each finding is validated independently after the model call so one
    malformed advisory proposal cannot discard an otherwise usable report.
    """

    analysis: str
    findings: List[RawSpecialistFinding] = Field(default_factory=list)

class AmbiguityReview(BaseModel):
    """Diagnose an ambiguity without accepting an underwriting finding."""

    finding_id: str
    source_agent: AgentName
    outcome: Literal[
        "CORRECTION_REQUIRED",
        "MATERIAL_EVIDENCE_REQUIRED",
    ]
    issue_type: Literal[
        "MISSING_EVIDENCE_REFERENCE",
        "WRONG_POLICY",
        "POLICY_NOT_APPLICABLE",
        "CROSS_AGENT_CONFLICT",
        "MATERIAL_JUDGMENT_REQUIRED",
    ]
    feedback: str
    affected_agents: List[AgentName] = Field(default_factory=list)

class CrossAgentIssue(BaseModel):
    """One evidence-grounded correction to one specialist report."""

    affected_agents: List[AgentName]
    description: str
    conflicting_values: List[str] = Field(default_factory=list)
    report_excerpt_id: str = Field(description="Copy an ID from the current REPORT EXCERPT CATALOG for the affected specialist")
    required_change: str = Field(min_length=1, description="Specific necessary edit to fix a material error. Confirmations that a report is correct belong only in confirmed_observations.")
    evidence_id: str = Field(description="Copy the evidence_id of the fact supporting this correction from the supplied EVIDENCE CATALOG")
    feedback: str

class StructuredCriticResult(BaseModel):
    """Advisory diagnosis for deterministically unresolved ambiguities."""

    ambiguity_reviews: List[AmbiguityReview] = Field(default_factory=list)
    confirmed_observations: List[str] = Field(default_factory=list, description="Correct or consistent report observations; these never request specialist retries")
    cross_agent_issues: List[CrossAgentIssue] = Field(default_factory=list)
    review_summary: str

class UnderwritingStateWithHumanReview(TypedDict, total=False):
    """Independent HITL state; node functions return partial state updates."""
    require_reviewer_decision: bool

    # Core application and original analysis fields used by this extension.
    # applicant_data is sanitized before entering the recommended HITL runner.
    case_id: str
    applicant_data: Dict[str, Any]
    sanitized_data: Dict[str, Any]
    credit_analysis: Optional[str]
    income_analysis: Optional[str]
    asset_analysis: Optional[str]
    collateral_analysis: Optional[str]
    critic_review: Optional[str]
    decision_memo: Optional[str]
    final_decision: Optional[str]
    risk_score: Optional[int]
    risk_flags: List[Dict[str, Any]]
    policy_violations: List[Dict[str, Any]]
    bias_flags: List[str]
    next_agent: Optional[str]
    analysis_complete: bool
    human_review_required: bool
    human_review_completed: bool
    reasoning_chain: Annotated[List[str], operator.add]
    timestamp: str

    # One business case can have multiple independent workflow runs.
    workflow_run_id: str
    hitl_implementation_version: str
    risk_rubric_version: str

    # Specialists own findings. The Critic returns feedback only.
    specialist_status: Dict[str, str]
    specialist_findings: List[Dict[str, Any]]
    finding_validation_complete: bool
    verified_metrics: Dict[str, Dict[str, Any]]
    rejected_findings: List[Dict[str, Any]]
    ambiguous_findings: List[Dict[str, Any]]
    # Single authoritative collection after deterministic validation.
    final_findings: List[Dict[str, Any]]
    critic_result: Optional[Dict[str, Any]]
    critic_history: Annotated[List[Dict[str, Any]], operator.add]
    conditions: List[Dict[str, Any]]
    pending_items: List[Dict[str, Any]]
    correction_feedback: Dict[str, List[Dict[str, Any]]]
    specialist_retry_counts: Dict[str, int]
    max_specialist_retries: int
    critic_retry_count: int
    max_critic_retries: int
    workflow_status: str
    information_target_agents: List[str]
    submitted_information: Dict[str, Any]
    submitted_document_references: Union[List[str], Dict[str, List[str]]]
    information_submission_notes: Optional[str]
    information_validation_errors: List[str]
    information_submission_completed: bool
    resolved_ambiguity_ids: List[str]

    # Human reviewer response
    human_decision: Optional[str]
    human_notes: Optional[str]
    human_conditions: List[str]
    human_review_validation_errors: List[str]

    # Generated memo validation and fallback status
    memo_status: Literal["PENDING", "VALIDATED", "FALLBACK"]
    memo_validation_errors: List[str]
    memo_attempts: int

    # PII-free machine-readable event history
    audit_log: Annotated[List[Dict[str, Any]], operator.add]

    # Final authoritative result
    authoritative_decision: Optional[str]
    final_reconciled_memo: Optional[str]

def initialize_human_review_application(
    state: UnderwritingStateWithHumanReview
) -> UnderwritingStateWithHumanReview:
    """Initialize an application for the HITL underwriting workflow."""

    validate_loan_program(state["applicant_data"])
    sanitized = sanitize_hitl_input(state["applicant_data"])

    return {
        **state,
        # Do not retain the raw application in the active HITL state.
        "applicant_data": sanitized,
        "sanitized_data": sanitized,

        # Workflow control
        "analysis_complete": False,
        "human_review_required": False,
        "human_review_completed": False,

        # Structured specialist findings and feedback-only Critic state
        "specialist_status": {
            agent: "pending"
            for agent in ("credit", "income", "asset", "collateral")
        },
        "specialist_findings": [],
        "finding_validation_complete": False,
        "verified_metrics": {},
        "rejected_findings": [],
        "ambiguous_findings": [],
        "final_findings": [],
        "critic_result": None,
        "critic_history": [],
        "conditions": [],
        "pending_items": [],
        "correction_feedback": {},
        "specialist_retry_counts": {
            agent: 0 for agent in ("credit", "income", "asset", "collateral")
        },
        "max_specialist_retries": 2,
        "critic_retry_count": 0,
        "max_critic_retries": 1,
        "workflow_status": "IN_PROGRESS",
        "hitl_implementation_version": HITL_IMPLEMENTATION_VERSION,
        "risk_rubric_version": RISK_RUBRIC["version"],
        "information_target_agents": [],
        "submitted_information": {},
        "submitted_document_references": [],
        "information_submission_notes": None,
        "information_validation_errors": [],
        "information_submission_completed": False,
        "resolved_ambiguity_ids": [],

        # Human reviewer response
        "human_decision": None,
        "human_notes": None,
        "human_conditions": [],
        "human_review_validation_errors": [],

        # Memo generation state
        "memo_status": "PENDING",
        "memo_validation_errors": [],
        "memo_attempts": 0,

        # Final authoritative result
        "authoritative_decision": None,
        "final_reconciled_memo": None,

        # Compliance and audit trail
        "bias_flags": [],
        "policy_violations": [],
        "risk_flags": [],
        "reasoning_chain": [
            f"Application {state.get('case_id')} initialized for "
            f"human-review run {state.get('workflow_run_id')} with "
            f"risk rubric {RISK_RUBRIC['version']}"
        ],
        "audit_log": [make_audit_event(
            state, "initialize", "APPLICATION_INITIALIZED"
        )],
        "timestamp": datetime.now().isoformat(),
    }

def validate_specialist_proposal_applicability(
    candidate: Dict[str, Any], state: Dict[str, Any]
) -> None:
    """Reject known advisory risks whose required case facts are absent."""

    risk_code = candidate.get("risk_code")
    app_data = state.get("sanitized_data", {})
    history = app_data.get("credit_history", {})
    employment = app_data.get("employment", {})
    property_data = app_data.get("property", {})
    deposits = app_data.get("assets", {}).get("recent_deposits", [])

    if risk_code == "BORDERLINE_CONVENTIONAL_CREDIT_SCORE":
        score = app_data.get("credit_score")
        if not isinstance(score, (int, float)) or not 620 <= score <= 659:
            raise ValueError("Borderline-credit risk requires a score from 620 through 659.")
    elif risk_code == "MULTIPLE_RECENT_LATES_WITHIN_LIMIT":
        if history.get("late_payments_12mo") != 2:
            raise ValueError("Recent-lates risk requires exactly two lates within the stated maximum.")
    elif risk_code == "NEW_SELF_EMPLOYMENT_UNDER_TWO_YEARS":
        employment_type = str(employment.get("type", "")).lower().replace("_", " ")
        ownership = employment.get("ownership_percentage", 0)
        if "self" not in employment_type and not (
            isinstance(ownership, (int, float)) and ownership >= 25
        ):
            raise ValueError("Self-employment risk requires self-employment evidence.")
    elif risk_code == "DECLINING_MARKET_WITH_COMPENSATING_FACTORS":
        market_trend = str(property_data.get("market_trend", "")).lower()
        if "declin" not in market_trend:
            raise ValueError("Declining-market risk requires explicit declining-market evidence.")
    elif risk_code == "DECLINING_INCOME_TREND":
        income_text = json.dumps(
            employment.get("income_details", {}), default=str
        ).lower()
        if "declin" not in income_text and "decreas" not in income_text:
            raise ValueError("Declining-income risk requires explicit decline evidence.")
    elif risk_code == "UNUSUAL_DEPOSIT_PATTERN":
        deposit_text = json.dumps(deposits, default=str).lower()
        indicators = ("unknown", "cash", "wire", "unexplained")
        if not any(indicator in deposit_text for indicator in indicators):
            raise ValueError("Unusual-deposit risk requires an evidenced unusual pattern.")

def invoke_structured_hitl_specialist(
    state: UnderwritingStateWithHumanReview,
    source_agent: str,
    analysis_field: str,
    system_prompt: str,
    user_prompt: str,
) -> UnderwritingStateWithHumanReview:
    """Make one model call returning narrative and findings."""

    structured_llm = get_model().with_structured_output(
        StructuredSpecialistResult
    )
    agent_risk_rules = {
        code: rule for code, rule in RISK_RUBRIC["rules"].items()
        if rule["source_agent"] == source_agent
    }
    findings_instruction = f"""
In the same response, return the detailed narrative in analysis and a
structured findings list. Classify each finding using these rules:

RISK SCORE SEMANTICS:
{RISK_SCORE_CLARIFICATION}

APPROVED {source_agent.upper()} RISK CODES:
{json.dumps(agent_risk_rules, indent=2)}

Every finding must include the exact relevant heading or section from the
retrieved policy context. For a violation, cite the failed rule. For a
condition, cite the rule creating the outstanding action. For a risk, cite
the related policy guidance; LOW/MEDIUM/HIGH remains a notebook demonstration
classification unless the source explicitly defines severity. For an
information gap, cite the requirement that cannot yet be evaluated. If no
relevant retrieved reference supports the finding, do not return the finding.

RISK means a supported concern that increases uncertainty or repayment
risk but does not fail an applicable policy. An allowable late payment is not automatically a scored risk. Use the exact
count and eligibility criteria in the approved risk rubric; retain any required
explanation-letter condition and describe documented context accurately.
Every RISK must include its supported risk_category and LOW, MEDIUM, or HIGH
severity plus an approved risk_code from RISK_RUBRIC. Copy the category and
severity from that rubric; do not invent or alter them. A proposed risk that
has no approved scored risk_code must remain narrative context and must not be
returned as a scored RISK finding.

POLICY_VIOLATION means the observed value or condition fails a clearly
applicable retrieved requirement. Example: a verified housing ratio of
29.47% against an applicable maximum of 28% is a POLICY_VIOLATION. Include
the observed value or condition, the requirement, and policy reference.

CONDITION means an applicable policy triggers a specific document or action
that can still be satisfied. A large deposit that requires sourcing is a
CONDITION, not a violation merely because the deposit exists. State the
required document or action in the description.

NO FINDING: Do not create a finding merely because a metric was evaluated.
Example: a verified DTI of 42% against an applicable maximum of 43% passes
policy and is not, by itself, a risk or violation.
Strong or passing evidence is not a RISK. Do not create a risk from a high
credit score, policy-compliant metric, or an alleged lack of compensating
factors unless an applicable retrieved policy explicitly requires those
factors and the case evidence shows an adverse indicator.

OPEN-ENDED POTENTIAL CONCERN: If a material concern is supported by a
retrieved policy reference but does not match an approved risk_code and
cannot be resolved deterministically from the supplied evidence, return it
as AMBIGUOUS with no risk_code, risk_category, or severity. State exactly
what is uncertain. AMBIGUOUS is not a risk, violation, or condition and is
never scored; it is routed to the Critic for verification and then, when
needed, to evidence collection or human judgment. Do not use AMBIGUOUS for
a favorable observation or merely because you are unsure.

APPLICABILITY OR EVIDENCE UNCERTAIN: Do not claim a policy violation when the relevant
loan program, occupancy type, property type, or other required applicability
fact is unavailable. Example: a score of 595 with a conventional minimum of
620 and an FHA minimum of 580 is not a confirmed violation when the loan
program is unknown or decisive evidence is missing. If the missing evidence
is required to establish basic eligibility, return an INFORMATION_GAP with
specific required_information and explain the gap in the narrative. If it is not
material to eligibility, describe the limitation in the narrative only.

The examples are classification illustrations only; never copy their values
unless those values are present in this case. Do not invent thresholds,
facts, or loan-program applicability. Return an empty findings list when
there are no supported concerns. Set source_agent to {source_agent}.

COORDINATOR-SUPPLIED CRITIC FEEDBACK FOR THIS RETRY:
{json.dumps(state.get('correction_feedback', {}).get(source_agent, []), indent=2)}
If feedback is present, correct the identified issues using only the supplied
case evidence and retrieved policy. Do not merely repeat the old finding.
For each correction, explicitly address the cited fact in the revised narrative.
If feedback conflicts with the supplied verification status or a validated
condition, explain that conflict and preserve the condition instead of following
unsupported advice. A deposit description such as "Regular salary" identifies
its stated source, not verified documentary evidence. A material deposit with
PENDING verification or no document reference still requires sourcing.

CURRENT VALIDATED FINDINGS FOR YOUR DOMAIN (preserve outstanding conditions;
these reflect the last validation pass and may need reevaluation if facts changed):
{json.dumps([f for f in state.get('final_findings', []) if f.get('source_agent') == source_agent], default=str)}

YOUR PREVIOUS REPORT TO REVISE WHEN FEEDBACK IS PRESENT:
{state.get(analysis_field, '') if state.get('correction_feedback', {}).get(source_agent) else ''}
"""
    try:
        result = invoke_structured_output(structured_llm, [
            SystemMessage(
                content=system_prompt + "\n" + findings_instruction
            ),
            HumanMessage(content=user_prompt),
        ])
    except Exception as error:
        statuses = dict(state.get("specialist_status", {}))
        statuses[source_agent] = "failed"
        return {
            "specialist_status": statuses,
            "correction_feedback": {
                **state.get("correction_feedback", {}),
                source_agent: [{"execution_error": str(error)}],
            },
            "reasoning_chain": [
                f"{source_agent.title()} Analyst: execution failed"
            ],
            "audit_log": [make_audit_event(
                state, source_agent, "ANALYSIS_FAILED", "FAILED",
                {"error_type": type(error).__name__},
            )],
        }

    findings = []
    invalid_findings = []
    for index, raw_finding in enumerate(result.findings, 1):
        candidate = raw_finding.model_dump()
        # The graph node, not the model, is authoritative for provenance.
        candidate["source_agent"] = source_agent
        try:
            validate_specialist_proposal_applicability(candidate, state)
            item = SpecialistFinding.model_validate(candidate).model_dump()
        except Exception as error:
            invalid_findings.append({
                "proposal": candidate,
                "source_agent": source_agent,
                "status": "UNSUPPORTED_ADVISORY_FINDING",
                "reason": str(error),
            })
            continue
        item["finding_id"] = f"{source_agent.upper()}-{index:03d}"
        findings.append(item)

    # A retry atomically replaces this specialist's advisory proposal set and
    # narrative. Other specialists remain intact. Authoritative final_findings
    # are not changed here; the deterministic validator rebuilds them before
    # the Coordinator can route to Decision.
    retained_findings = [
        item for item in state.get("specialist_findings", [])
        if item.get("source_agent") != source_agent
    ]

    return {
        analysis_field: result.analysis,
        "specialist_status": {
            **state.get("specialist_status", {}),
            source_agent: "completed",
        },
        "specialist_findings": retained_findings + findings,
        "rejected_findings": [
            item for item in state.get("rejected_findings", [])
            if item.get("source_agent") != source_agent
        ] + invalid_findings,
        "finding_validation_complete": False,
        "critic_result": None,
        "correction_feedback": {
            **state.get("correction_feedback", {}),
            source_agent: [],
        },
        "bias_flags": replace_agent_bias_flags(
            state.get("bias_flags", []),
            source_agent,
            detect_bias_signals(
                result.analysis, state.get("sanitized_data", {})
            ),
        ),
        "reasoning_chain": [
            f"{source_agent.title()} Analyst: Completed structured analysis"
        ],
        "audit_log": [make_audit_event(
            state, source_agent, "ANALYSIS_COMPLETED",
            details={
                "finding_count": len(findings),
                "rejected_proposal_count": len(invalid_findings),
            },
        )],
    }

def hitl_credit_analyst_node(state):
    app_data = state["sanitized_data"]
    loan_program = validate_loan_program(app_data)
    policies = retrieve_relevant_policies(
        f"{loan_program} credit score requirements bankruptcies "
        "foreclosures late payments collections",
        get_policy_store(),
    )
    credit_score_analysis = check_credit_score_policy.invoke({
        "credit_score": app_data.get("credit_score", 0)
    })
    return invoke_structured_hitl_specialist(
        state,
        "credit",
        "credit_analysis",
        CREDIT_ANALYST_SYSTEM_PROMPT,
        build_credit_user_prompt(
            policies, app_data, credit_score_analysis
        ),
    )

def hitl_income_analyst_node(state):
    app_data = state["sanitized_data"]
    loan_program = validate_loan_program(app_data)
    policies = retrieve_relevant_policies(
        f"{loan_program} employment income verification DTI ratio "
        "housing ratio self-employed",
        get_policy_store(),
    )
    debts = app_data.get("debts", {})
    loan = app_data.get("loan", {})
    proposed_payment = loan.get(
        "monthly_piti", loan.get("estimated_payment", 0)
    )
    monthly_income = app_data.get("employment", {}).get(
        "monthly_income", 0
    )

    # Missing eligibility evidence is a workflow input gap, not an
    # underwriting failure for an LLM to reinterpret. Detect it before
    # ratio calculations and publish a structured INFORMATION_GAP.
    if monthly_income <= 0:
        employment = app_data.get("employment", {})
        confirmation = employment.get(
            "income_details", {}
        ).get("employer_confirmation", "Not provided")
        retained_findings = [
            item for item in state.get("specialist_findings", [])
            if item.get("source_agent") != "income"
        ]
        information_gap = {
            "finding_id": "INCOME-001",
            "source_agent": "income",
            "finding_type": "INFORMATION_GAP",
            "description": (
                "Verified monthly income and supporting income "
                "documentation are required before repayment "
                "capacity and eligibility can be evaluated."
            ),
            "evidence": (
                f"monthly_income={monthly_income}; "
                f"employer_confirmation={confirmation}"
            ),
            "policy_reference": (
                "Section 2 - Income Verification & Stability Policy"
            ),
            "risk_category": None,
            "severity": None,
            "required_information": [{
                "field_or_evidence": "employment.monthly_income",
                "description": "Verified positive monthly income",
                "why_required": (
                    "Required to calculate repayment-capacity ratios "
                    "and determine basic eligibility."
                ),
            }, {
                "field_or_evidence": "income_documentation",
                "description": (
                    "Supporting paystub, W-2, or secure verification "
                    "reference"
                ),
                "why_required": (
                    "Required to verify that reported income is "
                    "supported and usable."
                ),
            }],
        }
        return {
            "income_analysis": (
                "Income analysis is pending because verified monthly "
                "income and supporting documentation were not "
                "provided. DTI and housing ratios were not calculated."
            ),
            "specialist_status": {
                **state.get("specialist_status", {}),
                "income": "completed",
            },
            "specialist_findings": (
                retained_findings + [information_gap]
            ),
            "finding_validation_complete": False,
            "critic_result": None,
            "correction_feedback": {
                **state.get("correction_feedback", {}),
                "income": [],
            },
            "reasoning_chain": [
                "Income Analyst: eligibility information gap recorded"
            ],
            "audit_log": [make_audit_event(
                state, "income", "INFORMATION_GAP_RECORDED",
                details={"finding_id": "INCOME-001"},
            )],
        }
    total_debt = debts.get("total_monthly_debt")
    if total_debt is None:
        total_debt = sum(debts.values())
    dti_result = calculate_dti_ratio.invoke({
        "monthly_debt": total_debt + proposed_payment,
        "monthly_income": monthly_income,
    })
    housing_ratio_result = calculate_housing_expense_ratio.invoke({
        "monthly_payment": proposed_payment,
        "monthly_income": monthly_income,
    })
    debt_breakdown = calculate_total_debt_obligations.invoke({
        "debts": debts, "proposed_payment": proposed_payment
    })
    return invoke_structured_hitl_specialist(
        state,
        "income",
        "income_analysis",
        INCOME_ANALYST_SYSTEM_PROMPT,
        build_income_user_prompt(
            policies, app_data, dti_result,
            housing_ratio_result, debt_breakdown
        ) + "\n\nAUTHORITATIVE VERIFIED METRICS (DO NOT REINTERPRET):\n" +
        json.dumps(
            build_verified_underwriting_metrics(app_data),
            indent=2,
            default=str,
        ) + "\nUse BACK_END_DTI only with its 43% maximum and "
        "HOUSING_EXPENSE_RATIO only with its 28% maximum.",
    )

def hitl_asset_analyst_node(state):
    app_data = state["sanitized_data"]
    loan_program = validate_loan_program(app_data)
    policies = retrieve_relevant_policies(
        f"{loan_program} down payment reserves assets large deposits "
        "gift funds closing costs",
        get_policy_store(),
    )
    assets = app_data.get("assets", {})
    loan = app_data.get("loan", {})
    monthly_income = app_data.get("employment", {}).get(
        "monthly_income", 0
    )
    liquid_assets = assets.get("checking", 0) + assets.get("savings", 0)
    required_upfront_funds = (
        loan.get("down_payment", 0) + loan.get("closing_costs", 0)
    )
    available_reserves = liquid_assets - required_upfront_funds
    monthly_payment = loan.get(
        "monthly_piti", loan.get("estimated_payment", 0)
    )
    if available_reserves < 0:
        reserves_result = (
            "Insufficient funds for down payment and closing costs. "
            f"Shortfall: ${abs(available_reserves):,.2f}. "
            "No post-closing reserves are available."
        )
    else:
        reserves_result = calculate_reserves.invoke({
            "liquid_assets": available_reserves,
            "monthly_payment": monthly_payment,
        })
    deposits_result = check_large_deposits.invoke({
        "deposits": assets.get("recent_deposits", []),
        "monthly_income": monthly_income,
    })
    return invoke_structured_hitl_specialist(
        state,
        "asset",
        "asset_analysis",
        ASSET_ANALYST_SYSTEM_PROMPT,
        build_asset_user_prompt(
            policies, app_data, reserves_result, deposits_result
        ),
    )

def hitl_collateral_analyst_node(state):
    app_data = state["sanitized_data"]
    loan_program = validate_loan_program(app_data)
    policies = retrieve_relevant_policies(
        f"{loan_program} appraisal property condition LTV collateral "
        "repairs", get_policy_store()
    )
    loan = app_data.get("loan", {})
    property_data = app_data.get("property", {})
    ltv_result = calculate_ltv_ratio.invoke({
        "loan_amount": loan.get("amount", 0),
        "property_value": property_data.get("appraised_value", 0),
    })
    return invoke_structured_hitl_specialist(
        state,
        "collateral",
        "collateral_analysis",
        COLLATERAL_ANALYST_SYSTEM_PROMPT,
        build_collateral_user_prompt(policies, app_data, ltv_result),
    )

def structured_hitl_critic_node(
    state: UnderwritingStateWithHumanReview
) -> UnderwritingStateWithHumanReview:
    """Review every specialist report and diagnose unresolved ambiguities."""

    ambiguities = list(state.get("ambiguous_findings", []))
    loan_program = validate_loan_program(state["sanitized_data"])
    ambiguity_agents = sorted({
        item.get("source_agent", "underwriting")
        for item in ambiguities
    })
    ambiguity_topics = " ".join(
        item.get("description", "") for item in ambiguities
    )
    try:
        policies = retrieve_relevant_policies(
            f"{loan_program} credit income verification assets deposits collateral "
            f"{' '.join(ambiguity_agents)} {ambiguity_topics}",
            get_policy_store(),
        )
        result = review_reports(state, policies, get_model(), invoke_structured_output,
                                CrossAgentIssue, StructuredCriticResult)
    except Exception as error:
        critic_result = {
            "status": "FAILED",
            "ambiguity_reviews": [],
            "cross_agent_issues": [],
            "review_summary": "Critic execution failed before a valid structured review was available.",
            "error_type": type(error).__name__,
            "validation_errors": ["The provider call or structured response parsing failed. Check the error category; this is not a lending decision."],
            "error": str(error),
        }
        return {
            "critic_result": critic_result,
            "critic_history": [critic_result],
            "reasoning_chain": ["Critic: execution failed"],
            "audit_log": [make_audit_event(
                state, "critic", "REVIEW_FAILED", "FAILED",
                {"error_type": type(error).__name__},
            )],
        }

    critic_result = result
    contract_errors = critic_result['validation_errors']
    evidence = deposit_evidence(
        state['sanitized_data'].get('assets', {}).get('recent_deposits', []),
        state['sanitized_data'].get('employment', {}).get('monthly_income', 0),
    )
    asset_conflict = unsupported_deposit_claim(state.get('asset_analysis') or '', evidence)
    summary_conflict = unsupported_deposit_claim(critic_result['review_summary'], evidence)
    if asset_conflict:
        critic_result['cross_agent_issues'].append({
            'affected_agents': ['asset'],
            'description': 'Asset narrative requests deposit sourcing despite supplied verification and references for all material deposits.',
            'conflicting_values': ['Outstanding deposit sourcing conditions: 0'],
            'feedback': 'Correct the asset narrative using the supplied VERIFIED statuses and document references. Do not describe deposit sourcing as outstanding unless you identify a distinct supported missing requirement.',
        })
    reviews = critic_result["ambiguity_reviews"]
    ambiguity_by_id = {item["finding_id"]: item for item in ambiguities}
    returned_ids = [item["finding_id"] for item in reviews]
    valid_contract = (
        len(returned_ids) == len(set(returned_ids))
        and set(returned_ids) == set(ambiguity_by_id)
        and all(
            ambiguity_by_id[item["finding_id"]]["source_agent"]
            == item["source_agent"]
            for item in reviews
        )
    )
    valid_contract = valid_contract and bool(critic_result.get("review_summary", "").strip()) and all(
        issue.get("affected_agents") and issue.get("description", "").strip()
        and issue.get("feedback", "").strip()
        for issue in critic_result.get("cross_agent_issues", [])
    )
    if contract_errors:
        valid_contract = False
    if summary_conflict and not asset_conflict:
        valid_contract = False
    if not valid_contract:
        critic_result["status"] = "FAILED"
        critic_result["review_summary"] = (
            "Critic response failed evidence validation. Unsupported correction requests cannot trigger specialist retries; see validation_errors."
        )
    elif critic_result.get("unresolved_review_items") or any(
        item["outcome"] == "MATERIAL_EVIDENCE_REQUIRED" for item in reviews
    ):
        critic_result["status"] = "MATERIAL_EVIDENCE_REQUIRED"
    elif reviews or critic_result.get("cross_agent_issues"):
        critic_result["status"] = "CORRECTIONS_REQUIRED"
    else:
        critic_result["status"] = "PASSED"

    return {
        "critic_result": critic_result,
        "critic_history": [critic_result],
        "reasoning_chain": ["Critic: response failed validation" if critic_result["status"] == "FAILED"
                            else "Critic: completed review of all specialist analyses"],
        "audit_log": [make_audit_event(
            state, "critic",
            "REVIEW_FAILED" if critic_result["status"] == "FAILED" else "REVIEW_COMPLETED",
            "FAILED" if critic_result["status"] == "FAILED" else "SUCCESS",
            details={
                "status": critic_result.get("status"),
                "ambiguity_count": len(ambiguities),
            },
        )],
    }

def build_verified_underwriting_metrics(
    app_data: Dict[str, Any]
) -> Dict[str, Dict[str, Any]]:
    """Build named, deterministic metrics for analysis and memo grounding."""

    program = validate_loan_program(app_data)
    if program != "CONVENTIONAL":
        raise ValueError(
            "The notebook metric rubric currently supports CONVENTIONAL loans only."
        )

    employment = app_data.get("employment", {})
    debts = app_data.get("debts", {})
    loan = app_data.get("loan", {})
    assets = app_data.get("assets", {})
    property_data = app_data.get("property", {})

    income = employment.get("monthly_income", 0)
    current_debt = debts.get("total_monthly_debt")
    if current_debt is None:
        current_debt = sum(
            value for key, value in debts.items()
            if key != "total_monthly_debt" and isinstance(value, (int, float))
        )
    piti = loan.get("monthly_piti", loan.get("estimated_payment", 0))
    liquid_assets = assets.get("checking", 0) + assets.get("savings", 0)
    required_funds = loan.get("down_payment", 0) + loan.get("closing_costs", 0)
    remaining_assets = liquid_assets - required_funds
    appraised_value = property_data.get("appraised_value", 0)
    exception_data = app_data.get("policy_exceptions", {})
    approved_exception_codes = set(
        exception_data.get("approved_exception_codes", [])
    )
    exception_reference = str(
        exception_data.get("approval_reference", "")
    ).strip()

    def metric(value, threshold, comparison):
        if value is None:
            return {
                "value": None, "threshold": threshold,
                "comparison": comparison, "status": "UNAVAILABLE",
            }
        passes = value <= threshold if comparison == "MAXIMUM" else value >= threshold
        return {
            "value": round(value, 2),
            "threshold": threshold,
            "comparison": comparison,
            "status": "PASS" if passes else "FAIL",
        }

    back_end_dti = ((current_debt + piti) / income) * 100 if income > 0 else None
    housing_ratio = (piti / income) * 100 if income > 0 else None
    reserve_months = remaining_assets / piti if piti > 0 and remaining_assets >= 0 else None
    ltv = (loan.get("amount", 0) / appraised_value) * 100 if appraised_value > 0 else None

    dti_metric = metric(back_end_dti, 43, "MAXIMUM")
    if (
        back_end_dti is not None
        and 43 < back_end_dti <= 50
        and "HIGH_DTI_COMPENSATING_FACTORS" in approved_exception_codes
        and exception_reference
    ):
        dti_metric.update({
            "base_status": dti_metric["status"],
            "exception_status": "APPROVED",
            "effective_status": "PASS_WITH_EXCEPTION",
            "exception_reference": exception_reference,
        })

    return {
        "BACK_END_DTI_PERCENT": dti_metric,
        "HOUSING_EXPENSE_RATIO_PERCENT": metric(housing_ratio, 28, "MAXIMUM"),
        "CONVENTIONAL_LTV_PERCENT": metric(ltv, 95, "MAXIMUM"),
        "POST_CLOSING_RESERVE_MONTHS": metric(reserve_months, 2, "MINIMUM"),
        "LIQUID_ASSET_COVERAGE": {
            "available_liquid_assets": liquid_assets,
            "required_upfront_funds": required_funds,
            "remaining_after_closing": remaining_assets,
            "status": "PASS" if remaining_assets >= 0 else "FAIL",
        },
    }

def evaluate_underwriting_findings(
    app_data: Dict[str, Any]
) -> Dict[str, List[Dict[str, Any]]]:
    """Apply the notebook's explicit conventional-loan rules deterministically.

    LLM specialist findings are proposals only. This function produces the
    authoritative validated findings used for routing and decision-making.
    Qualitative matters that cannot be decided from structured fields are
    returned separately as ambiguities for advisory Critic diagnosis.

    RISK findings are emitted only for triggers explicitly represented in the
    versioned RISK_RUBRIC. Passing or near-threshold values do not become risks
    unless the policy identifies the concern. Numeric severity and weighting
    remain project-defined and are never chosen dynamically by an LLM.
    """

    program = validate_loan_program(app_data)
    if program != "CONVENTIONAL":
        raise ValueError(
            "The deterministic notebook evaluator currently supports "
            "CONVENTIONAL loans only."
        )

    exception_data = app_data.get("policy_exceptions", {})
    approved_exceptions = set(
        exception_data.get("approved_exception_codes", [])
    )
    exception_reference = str(
        exception_data.get("approval_reference", "")
    ).strip()

    def has_verified_exception(exception_code: str) -> bool:
        """Require both an approved code and auditable reference."""

        return (
            exception_code in approved_exceptions
            and bool(exception_reference)
        )

    validated = []
    ambiguous = []
    counters = {
        "credit": 0, "income": 0, "asset": 0, "collateral": 0
    }
    # RISK findings get their own per-agent ID sequence so that adding a
    # near-threshold RISK check never shifts the finding_id of an existing
    # POLICY_VIOLATION/CONDITION/INFORMATION_GAP/AMBIGUOUS finding for the
    # same agent (some of those IDs are referenced elsewhere, e.g. a
    # resolved-ambiguity ID submitted by a reviewer).
    risk_counters = {
        "credit": 0, "income": 0, "asset": 0, "collateral": 0
    }
    ambiguity_counters = {
        "credit": 0, "income": 0, "asset": 0, "collateral": 0
    }
    information_counters = {
        "credit": 0, "income": 0, "asset": 0, "collateral": 0
    }

    def add(
        target: List[Dict[str, Any]],
        agent: str,
        finding_type: str,
        description: str,
        evidence: str,
        policy_reference: str,
        required_information=None,
        risk_category=None,
        severity=None,
        finding_code=None,
        risk_code=None,
    ):
        if finding_type == "RISK":
            risk_counters[agent] += 1
            finding_id = f"{agent.upper()}-R{risk_counters[agent]:03d}"
        elif finding_type == "AMBIGUOUS":
            ambiguity_counters[agent] += 1
            finding_id = f"{agent.upper()}-A{ambiguity_counters[agent]:03d}"
        elif finding_type == "INFORMATION_GAP":
            information_counters[agent] += 1
            finding_id = f"{agent.upper()}-I{information_counters[agent]:03d}"
        else:
            counters[agent] += 1
            finding_id = f"{agent.upper()}-D{counters[agent]:03d}"
        target.append({
            "finding_id": finding_id,
            "source_agent": agent,
            "finding_type": finding_type,
            "description": description,
            "evidence": evidence,
            "policy_reference": policy_reference,
            "finding_code": finding_code,
            "risk_code": risk_code,
            "risk_category": risk_category,
            "severity": severity,
            "required_information": required_information or [],
        })

    def add_risk(
        agent: str, risk_code: str, evidence: str,
        policy_reference: Optional[str] = None,
    ):
        rule = RISK_RUBRIC["rules"].get(risk_code)
        if rule is None or not rule.get("scored"):
            raise ValueError(f"Unsupported scored risk_code: {risk_code}")
        add(
            validated, agent, "RISK", rule["policy_basis"], evidence,
            policy_reference or rule["policy_reference"],
            risk_category=rule["category"],
            severity=rule["severity"], finding_code=risk_code,
            risk_code=risk_code,
        )

    credit_score = app_data.get("credit_score")
    history = app_data.get("credit_history", {})
    if isinstance(credit_score, (int, float)) and credit_score < 620:
        add(
            validated, "credit", "POLICY_VIOLATION",
            "Credit score is below the conventional minimum.",
            f"credit_score={credit_score}; minimum=620",
            "Section 1.1 Credit Score Requirements",
            finding_code="CREDIT_SCORE_BELOW_MINIMUM",
        )
    elif isinstance(credit_score, (int, float)) and credit_score <= 659:
        add_risk(
            "credit", "BORDERLINE_CONVENTIONAL_CREDIT_SCORE",
            f"credit_score={credit_score}; policy_band=620-659",
        )
        if not has_verified_exception(
            "BORDERLINE_CREDIT_COMPENSATING_FACTORS"
        ):
            add(
                validated, "credit", "CONDITION",
                ("Document and approve the significant compensating factors "
                 "required for a conventional score from 620 through 659."),
                f"credit_score={credit_score}; policy_band=620-659",
                "Section 1.1 Credit Score Requirements",
                finding_code="BORDERLINE_CREDIT_COMPENSATING_FACTORS_REQUIRED",
            )

    late_payments = history.get("late_payments_12mo", 0)
    if isinstance(late_payments, (int, float)) and late_payments > 2:
        add(
            validated, "credit", "POLICY_VIOLATION",
            "Recent late payments exceed the stated acceptable maximum.",
            f"late_payments_12mo={late_payments}; maximum=2",
            "Section 1.4 Late Payment History",
            finding_code="RECENT_LATES_ABOVE_MAXIMUM",
        )
    elif isinstance(late_payments, (int, float)) and late_payments == 2:
        add_risk(
            "credit", "MULTIPLE_RECENT_LATES_WITHIN_LIMIT",
            f"late_payments_12mo={late_payments}; maximum=2",
        )
        add(
            validated, "credit", "CONDITION",
            "Provide the required letter of explanation for recent late payments.",
            f"late_payments_12mo={late_payments}",
            "Section 1.4 Late Payment History",
            finding_code="RECENT_LATE_EXPLANATION_REQUIRED",
        )
    elif isinstance(late_payments, (int, float)) and late_payments == 1:
        add(
            validated, "credit", "CONDITION",
            "Provide the required letter of explanation for the recent late payment.",
            "late_payments_12mo=1",
            "Section 1.4 Late Payment History",
            finding_code="RECENT_LATE_EXPLANATION_REQUIRED",
        )

    for collection in history.get("collections", []):
        if (
            isinstance(collection, dict)
            and collection.get("type") != "medical"
            and collection.get("amount", 0) > 1000
        ):
            add(
                validated, "credit", "CONDITION",
                "Non-medical collection must be paid or included in DTI.",
                (
                    f"collection_type={collection.get('type')}; "
                    f"amount={collection.get('amount')}"
                ),
                "Section 1.5 Collections and Charge-Offs",
                finding_code="NON_MEDICAL_COLLECTION_ACTION_REQUIRED",
            )

    bankruptcy_count = history.get("bankruptcies", 0)
    bankruptcy_details = history.get("bankruptcy_details", [])
    if isinstance(bankruptcy_count, (int, float)) and bankruptcy_count > 0:
        if not bankruptcy_details:
            add(
                validated, "credit", "INFORMATION_GAP",
                ("Bankruptcy chapter, disposition, event timing, and "
                 "supporting documentation are required."),
                f"bankruptcies={bankruptcy_count}; bankruptcy_details=missing",
                "Section 1.2 Bankruptcy Discharge Requirements",
                finding_code="BANKRUPTCY_DETAILS_REQUIRED",
                required_information=[{
                    "field_or_evidence": "credit_history.bankruptcy_details",
                    "description": ("Bankruptcy chapter, disposition, "
                                    "event date, and document reference"),
                    "why_required": ("Required to evaluate the applicable "
                                     "waiting period."),
                }],
            )
        else:
            for bankruptcy in bankruptcy_details:
                if not isinstance(bankruptcy, dict):
                    continue
                chapter = str(bankruptcy.get("chapter", "")).upper()
                disposition = str(
                    bankruptcy.get("disposition", "")
                ).upper()
                months = bankruptcy.get("months_since_discharge")
                document_reference = str(
                    bankruptcy.get("document_reference", "")
                ).strip()
                if chapter == "CHAPTER_13" and disposition == "DISCHARGED":
                    if not isinstance(months, (int, float)):
                        add(
                            validated, "credit", "INFORMATION_GAP",
                            "Chapter 13 discharge timing is required.",
                            "chapter=CHAPTER_13; disposition=DISCHARGED; timing=missing",
                            "Section 1.2 Bankruptcy Discharge Requirements",
                            finding_code="BANKRUPTCY_DISCHARGE_TIMING_REQUIRED",
                            required_information=[{
                                "field_or_evidence": "months_since_discharge",
                                "description": "Verified Chapter 13 discharge date",
                                "why_required": "Required to test the two-year waiting period.",
                            }],
                        )
                    elif months < 24:
                        add(
                            validated, "credit", "POLICY_VIOLATION",
                            ("Chapter 13 discharge does not satisfy the "
                             "conventional two-year waiting period."),
                            (f"chapter=CHAPTER_13; disposition=DISCHARGED; "
                             f"months_since_discharge={months}; minimum=24; "
                             f"document_reference={document_reference or 'missing'}"),
                            "Section 1.2 Bankruptcy Discharge Requirements",
                            finding_code="CHAPTER_13_WAITING_PERIOD_NOT_MET",
                        )

    employment = app_data.get("employment", {})
    monthly_income = employment.get("monthly_income", 0)
    if not isinstance(monthly_income, (int, float)) or monthly_income <= 0:
        add(
            validated, "income", "INFORMATION_GAP",
            (
                "Verified positive monthly income and supporting "
                "documentation are required before eligibility can be "
                "evaluated."
            ),
            f"employment.monthly_income={monthly_income}",
            "Section 2 - Income Verification & Stability Policy",
            finding_code="VERIFIED_INCOME_REQUIRED",
            required_information=[
                {
                    "field_or_evidence": "employment.monthly_income",
                    "description": "Verified positive monthly income",
                    "why_required": (
                        "Required for repayment-capacity calculations."
                    ),
                },
                {
                    "field_or_evidence": "income_documentation",
                    "description": "Supporting income document reference",
                    "why_required": "Required to verify qualifying income.",
                },
            ],
        )
    else:
        debts = app_data.get("debts", {})
        current_debt = debts.get("total_monthly_debt")
        if current_debt is None:
            current_debt = sum(
                value for key, value in debts.items()
                if key != "total_monthly_debt"
                and isinstance(value, (int, float))
            )
        loan = app_data.get("loan", {})
        piti = loan.get(
            "monthly_piti", loan.get("estimated_payment", 0)
        )
        dti = ((current_debt + piti) / monthly_income) * 100
        housing_ratio = (piti / monthly_income) * 100
        if dti > 43:
            if (
                dti <= 50
                and has_verified_exception(
                    "HIGH_DTI_COMPENSATING_FACTORS"
                )
            ):
                add_risk(
                    "income", "HIGH_DTI_ALLOWED_EXCEPTION",
                    (
                        f"dti={dti:.2f}%; standard_maximum=43%; "
                        f"approved_exception={exception_reference}"
                    ),
                )
            else:
                add(
                    validated, "income", "POLICY_VIOLATION",
                    "Back-end DTI exceeds the conventional maximum.",
                    f"dti={dti:.2f}%; maximum=43%",
                    "Section 2.6 Debt-to-Income Ratio Requirements",
                    finding_code="BACK_END_DTI_ABOVE_STANDARD_MAXIMUM",
                )
        if housing_ratio > 28:
            add(
                validated, "income", "POLICY_VIOLATION",
                "Housing expense ratio exceeds the maximum.",
                f"housing_ratio={housing_ratio:.2f}%; maximum=28%",
                "Section 2.6 Debt-to-Income Ratio Requirements",
                finding_code="HOUSING_RATIO_ABOVE_MAXIMUM",
            )

        income_details = employment.get("income_details", {})
        income_evidence_text = json.dumps(
            income_details, default=str
        ).lower()
        decline_markers = (
            "declining income", "income declining",
            "income declined", "income decreased",
        )
        decline_negations = (
            "not declining", "no income decline",
            "income is stable", "stable or increasing",
        )
        has_declining_income_signal = (
            any(marker in income_evidence_text for marker in decline_markers)
            and not any(
                marker in income_evidence_text
                for marker in decline_negations
            )
        )
        if has_declining_income_signal:
            income_type = str(employment.get("type", "Unknown"))
            evidence_parts = [f"income_source_type={income_type}"]
            evidence_labels = {
                "prior_year_income": "prior_year_income",
                "most_recent_year_income": "most_recent_year_income",
                "income_trend": "income_trend",
                "decline_explanation": "decline_explanation",
                "qualifying_income_treatment": "qualifying_income_treatment",
                "employer_confirmation": "verification",
            }
            for field, label in evidence_labels.items():
                value = income_details.get(field)
                if value not in (None, ""):
                    evidence_parts.append(f"{label}={value}")
            is_self_employed = "self" in income_type.lower()
            decline_policy_reference = (
                "Section 2.3 Self-Employment Income"
                if is_self_employed
                else "Section 2.4 Bonus, Overtime, and Commission Income"
            )
            add_risk(
                "income", "DECLINING_INCOME_TREND",
                "; ".join(evidence_parts),
                policy_reference=decline_policy_reference,
            )

    assets = app_data.get("assets", {})
    loan = app_data.get("loan", {})
    liquid_assets = (
        assets.get("checking", 0) + assets.get("savings", 0)
    )
    upfront = (
        loan.get("down_payment", 0) + loan.get("closing_costs", 0)
    )
    remaining_assets = liquid_assets - upfront
    if remaining_assets < 0:
        add(
            validated, "asset", "POLICY_VIOLATION",
            "Verified liquid assets do not cover required closing funds.",
            (
                f"liquid_assets={liquid_assets}; required_funds={upfront}; "
                f"shortfall={abs(remaining_assets)}"
            ),
            "Section 3.2 Down Payment Source Requirements",
            finding_code="LIQUID_ASSETS_BELOW_REQUIRED_FUNDS",
        )

    piti = loan.get("monthly_piti", loan.get("estimated_payment", 0))
    if piti > 0 and remaining_assets >= 0:
        reserve_months = remaining_assets / piti
        if reserve_months < 2:
            add(
                validated, "asset", "POLICY_VIOLATION",
                "Post-closing reserves are below the conventional minimum.",
                f"reserve_months={reserve_months:.2f}; minimum=2",
                "Section 3.1 Reserve Requirements",
                finding_code="POST_CLOSING_RESERVES_BELOW_MINIMUM",
            )

    deposits = assets.get("recent_deposits", [])
    deposit_checks = deposit_evidence(deposits, monthly_income)
    unverified_deposits = deposit_checks["outstanding"]
    if unverified_deposits:
        add(
            validated, "asset", "CONDITION",
            "Large or aggregate deposits require sourcing documentation.",
            ("unverified_deposits=" + json.dumps([{
                "date": item.get("date"),
                "amount": item.get("amount"),
            } for item in unverified_deposits], default=str)),
            "Section 3.3 Large Deposit Requirements",
            finding_code="LARGE_DEPOSIT_DOCUMENTATION_REQUIRED",
        )

    property_data = app_data.get("property", {})
    appraised_value = property_data.get("appraised_value", 0)
    loan_amount = loan.get("amount", 0)
    if appraised_value > 0:
        ltv = (loan_amount / appraised_value) * 100
        if ltv > 95:
            add(
                validated, "collateral", "POLICY_VIOLATION",
                "LTV exceeds the conventional standard maximum.",
                f"ltv={ltv:.2f}%; maximum=95%",
                "Section 4.3 Loan-to-Value Ratio Limits",
                finding_code="LTV_ABOVE_CONVENTIONAL_STANDARD_MAXIMUM",
            )

    property_type = str(property_data.get("type", "")).lower()
    if "condo" in property_type:
        condo_status = str(
            property_data.get("condo_project_status", "")
        ).strip().upper()
        if not condo_status:
            add(
                validated, "collateral", "INFORMATION_GAP",
                "Condominium project approval or project-review status is required.",
                "property.type=Condominium; condo_project_status=missing",
                ("Section 4.4 Acceptable Property Types; "
                 "Section 4.6 Condominium Project Requirements"),
                finding_code="CONDO_PROJECT_STATUS_REQUIRED",
                required_information=[{
                    "field_or_evidence": "property.condo_project_status",
                    "description": "Verified condominium project approval status",
                    "why_required": "Required to establish collateral eligibility.",
                }, {
                    "field_or_evidence": "condo_project_document",
                    "description": "Secure condominium approval or project-review reference",
                    "why_required": "Required to support the submitted project status.",
                }],
            )
        elif condo_status in {"PENDING", "PROJECT_REVIEW_REQUIRED"}:
            add(
                validated, "collateral", "CONDITION",
                "Complete condominium project review before closing.",
                f"condo_project_status={condo_status}",
                "Section 4.6 Condominium Project Requirements",
                finding_code="CONDO_PROJECT_REVIEW_REQUIRED",
            )
        elif condo_status not in {
            "APPROVED", "FNMA_APPROVED", "FHA_APPROVED",
            "PROJECT_REVIEW_APPROVED",
        }:
            add(
                validated, "collateral", "POLICY_VIOLATION",
                "Condominium project is not eligible under the supplied status.",
                f"condo_project_status={condo_status}",
                "Section 4.6 Condominium Project Requirements",
                finding_code="CONDO_PROJECT_INELIGIBLE",
            )

    repairs = property_data.get("required_repairs", 0)
    if isinstance(repairs, (int, float)) and repairs > 0:
        add(
            ambiguous, "collateral", "AMBIGUOUS",
            (
                "Property repairs require judgment about safety, "
                "soundness, structural impact, and permitted holdback."
            ),
            (
                f"required_repairs={repairs}; "
                f"details={property_data.get('repair_details', '')}"
            ),
            "Section 4.2 Property Condition Standards",
            finding_code="PROPERTY_REPAIR_JUDGMENT_REQUIRED",
        )

    return {
        "validated_findings": validated,
        "ambiguous_findings": ambiguous,
    }

def deterministic_finding_validator_node(
    state: UnderwritingStateWithHumanReview
) -> UnderwritingStateWithHumanReview:
    """Publish deterministic findings and isolate qualitative ambiguity."""

    metrics = build_verified_underwriting_metrics(
        state["sanitized_data"]
    )
    evaluation = evaluate_underwriting_findings(
        state["sanitized_data"]
    )
    proposals = list(state.get("specialist_findings", []))
    malformed = [
        item for item in state.get("rejected_findings", [])
        if item.get("status") in {
            "MALFORMED_ADVISORY_FINDING",
            "UNSUPPORTED_ADVISORY_FINDING",
        }
    ]
    advisory_ambiguities = []
    ambiguity_counters = {
        "credit": 0, "income": 0, "asset": 0, "collateral": 0
    }
    for proposal in proposals:
        if proposal.get("finding_type") != "AMBIGUOUS":
            continue
        agent = proposal.get("source_agent")
        ambiguity_counters[agent] += 1
        ambiguity = deepcopy(proposal)
        ambiguity["finding_id"] = (
            f"{agent.upper()}-A{ambiguity_counters[agent]:03d}"
        )
        advisory_ambiguities.append(ambiguity)

    rejected = malformed + [
        {
            "proposal": proposal,
            "source_agent": proposal.get("source_agent"),
            "status": "NOT_AUTHORITATIVE",
            "reason": (
                "LLM specialist findings are advisory proposals; only "
                "deterministic policy evaluations may enter final findings."
            ),
        }
        for proposal in proposals
        if proposal.get("finding_type") != "AMBIGUOUS"
    ]
    validated = list(evaluation["validated_findings"])
    resolved_ids = set(state.get("resolved_ambiguity_ids", []))
    all_ambiguities = (
        list(evaluation["ambiguous_findings"]) + advisory_ambiguities
    )
    unresolved_ambiguities = [
        item for item in all_ambiguities
        if item.get("finding_id") not in resolved_ids
    ]

    # A supplied expert document resolves the qualitative ambiguity but does
    # not erase an outstanding repair obligation. Promote a resolved property
    # repair ambiguity into a deterministic, auditable closing condition.
    document_references = state.get("submitted_document_references", [])
    for item in evaluation["ambiguous_findings"]:
        if (
            item.get("finding_id") in resolved_ids
            and item.get("source_agent") == "collateral"
            and document_references
        ):
            property_data = state["sanitized_data"].get("property", {})
            repairs = property_data.get("required_repairs", 0)
            appraisal = property_data.get("appraised_value", 0)
            repair_classification = str(
                property_data.get("repair_classification", "")
            ).strip().upper()
            holdback_status = str(
                property_data.get("repair_holdback_status", "")
            ).strip().upper()
            holdback_limit = min(
                5000, appraisal * 0.03
            ) if isinstance(appraisal, (int, float)) and appraisal > 0 else 0
            holdback_is_available = (
                repair_classification == "MINOR"
                and isinstance(repairs, (int, float))
                and repairs <= holdback_limit
                and holdback_status in {
                    "APPROVED",
                    "ELIGIBLE_SUBJECT_TO_LENDER_APPROVAL",
                }
            )
            repair_requirement = (
                "Complete the documented minor property repairs before "
                "closing or establish a lender-approved repair holdback, "
                "followed by completion verification."
                if holdback_is_available
                else ("Complete all documented property repairs before "
                      "closing and provide final completion verification. "
                      "No repair-holdback alternative is authorized.")
            )
            validated.append({
                "finding_id": item["finding_id"],
                "source_agent": "collateral",
                "finding_type": "CONDITION",
                "description": repair_requirement,
                "evidence": (
                    f"required_repairs={repairs}; "
                    f"repair_classification={repair_classification or 'missing'}; "
                    f"holdback_limit={holdback_limit}; "
                    f"repair_holdback_status={holdback_status or 'missing'}; "
                    f"assessment_references={document_references}"
                ),
                "policy_reference": item["policy_reference"],
                "finding_code": "PROPERTY_REPAIR_COMPLETION_REQUIRED",
                "risk_code": None,
                "risk_category": None,
                "severity": None,
                "required_information": [],
            })
    validate_finding_classification_consistency(validated)
    return {
        "finding_validation_complete": True,
        "verified_metrics": metrics,
        "final_findings": validated,
        "rejected_findings": rejected,
        "ambiguous_findings": unresolved_ambiguities,
        "critic_result": None,
        "reasoning_chain": [
            "Finding Validator: deterministic policy evaluation completed"
        ],
        "audit_log": [make_audit_event(
            state, "finding_validator", "FINDINGS_VALIDATED",
            details={
                "validated_count": len(validated),
                "ambiguous_count": len(unresolved_ambiguities),
                "rejected_count": len(rejected),
            },
        )],
    }

def derive_final_finding_views(findings: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Create decision inputs from authoritative validated findings."""

    return {
        "risk_flags": [
            item for item in findings if item["finding_type"] == "RISK"
        ],
        "policy_violations": [
            item for item in findings
            if item["finding_type"] == "POLICY_VIOLATION"
        ],
        "conditions": [
            item for item in findings if item["finding_type"] == "CONDITION"
        ],
        "information_gaps": [
            item for item in findings
            if item["finding_type"] == "INFORMATION_GAP"
        ],
    }

CATEGORY_WEIGHTS = RISK_RUBRIC["category_weights"]

SEVERITY_SCORES = RISK_RUBRIC["severity_scores"]

SEVERITY_ORDER = RISK_RUBRIC["severity_order"]

def validate_finding_classification_consistency(
    findings: List[Dict[str, Any]]
) -> None:
    """Reject ungoverned risks and risk/violation double counting."""

    finding_ids = [item.get("finding_id") for item in findings]
    populated_ids = [item for item in finding_ids if item]
    if len(populated_ids) != len(set(populated_ids)):
        raise ValueError("Duplicate finding_id in final findings.")

    violation_codes = {
        item.get("finding_code") for item in findings
        if item.get("finding_type") == "POLICY_VIOLATION"
    }
    for item in findings:
        finding_type = item.get("finding_type")
        risk_code = item.get("risk_code")
        if finding_type != "RISK":
            if risk_code is not None:
                raise ValueError("Only RISK findings may contain risk_code.")
            continue

        rule = RISK_RUBRIC["rules"].get(risk_code)
        if rule is None or not rule.get("scored"):
            raise ValueError(f"Unsupported scored risk_code: {risk_code}")
        if item.get("risk_category") != rule["category"]:
            raise ValueError(f"Risk category does not match rubric: {risk_code}")
        if item.get("severity") != rule["severity"]:
            raise ValueError(f"Risk severity does not match rubric: {risk_code}")
        overlap = set(rule.get("exclusive_violation_codes", [])) & violation_codes
        if overlap:
            raise ValueError(
                f"Finding cannot be both RISK and POLICY_VIOLATION: {risk_code}"
            )

def calculate_risk_score(risk_flags: List[Dict[str, Any]]) -> int:
    """Calculate rubric-governed risk using one severity per category."""

    validate_finding_classification_consistency(risk_flags)
    highest = {category: None for category in CATEGORY_WEIGHTS}
    for finding in risk_flags:
        category = finding.get("risk_category")
        severity = finding.get("severity")
        if category not in CATEGORY_WEIGHTS:
            raise ValueError(f"Unsupported risk category: {category}")
        if severity not in SEVERITY_SCORES:
            raise ValueError(f"Unsupported risk severity: {severity}")
        current = highest[category]
        if current is None or SEVERITY_ORDER[severity] > SEVERITY_ORDER[current]:
            highest[category] = severity

    score = sum(
        SEVERITY_SCORES[severity] * CATEGORY_WEIGHTS[category]
        for category, severity in highest.items()
        if severity is not None
    )
    return round(score)

def determine_underwriting_decision(
    policy_violations: List[Dict[str, Any]],
    conditions: List[Dict[str, Any]],
    information_gaps: List[Dict[str, Any]],
) -> str:
    """Apply the agreed category-based deterministic decision rule."""

    if information_gaps:
        raise ValueError("Cannot decide while eligibility information is missing.")
    if policy_violations:
        return "DENIED"
    if conditions:
        return "CONDITIONAL_APPROVAL"
    return "APPROVED"

def determine_human_review_required(
    risk_score: int,
    risk_flags: List[Dict[str, Any]],
    bias_flags: List[Any],
    decision: str,
) -> bool:
    """Escalate material risk without using risk score for eligibility."""

    has_high_risk = any(
        item.get("severity") == "HIGH" for item in risk_flags
    )
    return (
        risk_score >= 65
        or has_high_risk
        or bool(bias_flags)
        or decision == "DENIED"
    )

SPECIALIST_ORDER = ("credit", "income", "asset", "collateral")

def hitl_coordinator_node(
    state: UnderwritingStateWithHumanReview
) -> UnderwritingStateWithHumanReview:
    """Route specialists, deterministic validation, ambiguity QA, and decision."""

    statuses = dict(state.get("specialist_status", {}))
    retries = dict(state.get("specialist_retry_counts", {}))
    max_retries = state.get("max_specialist_retries", 1)

    for agent in SPECIALIST_ORDER:
        status = statuses.get(agent, "pending")
        if status == "failed":
            if retries.get(agent, 0) >= max_retries:
                return {
                    "next_agent": "human_review",
                    "human_review_required": True,
                    "workflow_status": "PENDING_HUMAN_REVIEW",
                    "pending_items": [{"type": "SPECIALIST_FAILURE", "source_agent": agent}],
                    "reasoning_chain": [
                        f"Coordinator: {agent} failure exhausted retry limit; "
                        "routed to human decision review"
                    ],
                }
            retries[agent] = retries.get(agent, 0) + 1
            status = "pending"
            statuses[agent] = status
        if status not in {"pending", "correction_required"}:
            continue
        if status == "correction_required":
            if retries.get(agent, 0) >= max_retries:
                return {
                    "next_agent": "human_review",
                    "human_review_required": True,
                    "workflow_status": "PENDING_HUMAN_REVIEW",
                    "pending_items": [{
                        "type": "CORRECTION_RETRY_EXHAUSTED",
                        "source_agent": agent,
                    }],
                    "reasoning_chain": [
                        f"Coordinator: {agent} correction exhausted retry "
                        "limit; routed to human decision review"
                    ],
                }
            retries[agent] = retries.get(agent, 0) + 1
        statuses[agent] = "running"
        return {
            "next_agent": agent,
            "specialist_status": statuses,
            "specialist_retry_counts": retries,
            "workflow_status": "IN_PROGRESS",
            "reasoning_chain": [f"Coordinator: routed to {agent}"],
        }

    if not all(statuses.get(agent) == "completed" for agent in SPECIALIST_ORDER):
        return {
            "next_agent": "human_review",
            "human_review_required": True,
            "workflow_status": "PENDING_HUMAN_REVIEW",
            "pending_items": [{
                "type": "INVALID_SPECIALIST_STATE",
                "description": str(statuses),
            }],
            "reasoning_chain": [
                "Coordinator: invalid specialist lifecycle state; "
                "routed to human decision review"
            ],
        }

    if not state.get("finding_validation_complete", False):
        return {
            "next_agent": "finding_validator",
            "reasoning_chain": ["Coordinator: routed to deterministic finding validation"],
        }

    validated = list(state.get("final_findings", []))
    views = derive_final_finding_views(validated)
    ambiguities = list(state.get("ambiguous_findings", []))
    critic = state.get("critic_result")
    if critic is None:
        return {
            "next_agent": "critic",
            "final_findings": validated,
            **views,
            "reasoning_chain": ["Coordinator: routed all specialist analyses to mandatory Critic review"],
        }
    if views["information_gaps"] or (ambiguities and (
        critic.get("status") == "MATERIAL_EVIDENCE_REQUIRED" or all(
            a.get("finding_code") == "PROPERTY_REPAIR_JUDGMENT_REQUIRED" for a in ambiguities
        )
    )):
        # This is a pre-decision evidence/clarification request, not an
        # invitation for the reviewer to approve or deny the loan.
        clarification_items = [deepcopy(item) for item in views["information_gaps"]]
        target_agents = {
            item["source_agent"] for item in views["information_gaps"]
        }
        for ambiguity in ambiguities:
            item = deepcopy(ambiguity)
            source_agent = item.get("source_agent", "collateral")
            target_agents.add(source_agent)
            if item.get("finding_code") == "PROPERTY_REPAIR_JUDGMENT_REQUIRED":
                item["required_information"] = [{
                    "field_or_evidence": "property.repair_classification",
                    "description": "Expert classification as MINOR or MATERIAL",
                    "why_required": ("Required to determine whether the "
                                     "policy permits a repair holdback."),
                }, {
                    "field_or_evidence": "property.repair_holdback_status",
                    "description": ("APPROVED, ELIGIBLE_SUBJECT_TO_LENDER_APPROVAL, "
                                    "or NOT_AUTHORIZED"),
                    "why_required": ("Required to prevent a holdback from being "
                                     "offered without supporting approval."),
                }, {
                    "field_or_evidence": "collateral_assessment_document",
                    "description": "Secure expert property-assessment reference",
                    "why_required": ("Required to support the submitted repair "
                                     "classification and holdback status."),
                }]
            else:
                item["required_information"] = [{
                    "field_or_evidence": f"{source_agent}_assessment_document",
                    "description": (
                        "Secure reference to the expert assessment or other "
                        "evidence needed to resolve this ambiguity"
                    ),
                    "why_required": (
                        "The Decision Agent cannot run until this material "
                        "pre-decision ambiguity is resolved."
                    ),
                }]
            clarification_items.append(item)
        return {
            "next_agent": "information_collection",
            "human_review_required": False,
            "workflow_status": "PENDING_INFORMATION",
            "pending_items": clarification_items,
            "information_target_agents": sorted(target_agents),
            "final_findings": validated,
            **views,
            "reasoning_chain": [
                "Coordinator: validated policy findings require additional "
                "information before decision"
            ],
        }
    if critic.get("status") not in {"PASSED", "MATERIAL_EVIDENCE_REQUIRED", "CORRECTIONS_REQUIRED"}:
        critic_retries = state.get("critic_retry_count", 0)
        if critic_retries < state.get("max_critic_retries", 1):
            return {
                "next_agent": "critic",
                "critic_retry_count": critic_retries + 1,
                "workflow_status": "IN_PROGRESS",
                "reasoning_chain": ["Coordinator: retrying failed Critic"],
            }
        return {
            "next_agent": "human_review",
            "human_review_required": True,
            "workflow_status": "PENDING_HUMAN_REVIEW",
            "pending_items": [{"type": "CRITIC_FAILURE"}],
            "final_findings": validated,
            **views,
            "reasoning_chain": [
                "Coordinator: Critic failure exhausted retry limit; "
                "routed to human decision review"
            ],
        }
    if critic.get("status") == "MATERIAL_EVIDENCE_REQUIRED" and critic.get("unresolved_review_items"):
        return {
            "next_agent": "human_review", "human_review_required": True,
            "workflow_status": "PENDING_HUMAN_REVIEW",
            "pending_items": [{"type": "CRITIC_EVIDENCE_REQUIRED", **item}
                              for item in critic["unresolved_review_items"]],
            "final_findings": validated, **views,
            "reasoning_chain": ["Coordinator: unresolved review evidence requires human attention before any AI recommendation"],
        }
    if critic.get("status") == "CORRECTIONS_REQUIRED":
        reviews = critic.get("ambiguity_reviews", [])
        affected = set()
        feedback = dict(state.get("correction_feedback", {}))
        for review in reviews:
            agents = review.get("affected_agents") or [review["source_agent"]]
            for agent in agents:
                affected.add(agent)
                feedback.setdefault(agent, []).append(review)
        for issue in critic.get("cross_agent_issues", []):
            for agent in issue.get("affected_agents", []):
                affected.add(agent)
                feedback.setdefault(agent, []).append({"cross_agent_issue": issue})
        exhausted = [agent for agent in affected if retries.get(agent, 0) >= max_retries]
        if exhausted:
            return {
                "next_agent": "human_review",
                "human_review_required": True,
                "workflow_status": "PENDING_HUMAN_REVIEW",
                "pending_items": [{
                    "type": "CORRECTION_RETRY_EXHAUSTED",
                    "description": ", ".join(sorted(exhausted)),
                }],
                "reasoning_chain": [
                    "Coordinator: correction retries exhausted for "
                    + ", ".join(sorted(exhausted))
                ],
            }
        for agent in affected:
            statuses[agent] = "correction_required"
        return {
            "next_agent": "coordinator",
            "specialist_status": statuses,
            "correction_feedback": feedback,
            "critic_result": None,
            "finding_validation_complete": False,
            "reasoning_chain": [
                "Coordinator: recorded Critic correction feedback for "
                + ", ".join(sorted(affected))
            ],
        }

    if views["information_gaps"]:
        target_agents = sorted({
            item["source_agent"] for item in views["information_gaps"]
        })
        return {
            "next_agent": "information_collection",
            "workflow_status": "PENDING_INFORMATION",
            "pending_items": views["information_gaps"],
            "information_target_agents": target_agents,
            "final_findings": validated,
            **views,
        }

    return {
        "next_agent": "decision",
        "workflow_status": "READY_FOR_DECISION",
        "final_findings": validated,
        "pending_items": [],
        **views,
        "reasoning_chain": ["Coordinator: validated findings ready for decision"],
    }

def route_from_hitl_coordinator(
    state: UnderwritingStateWithHumanReview
) -> str:
    """Translate the Coordinator's selected next_agent into a graph route."""

    return state.get("next_agent") or "human_review"

def build_memo_input(
    state: UnderwritingStateWithHumanReview,
    decision: str,
    risk_score: int,
    views: Dict[str, List[Dict[str, Any]]],
    human_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a local, authoritative payload for memo generation."""

    return {
        "case_id": state.get("case_id"),
        "workflow_run_id": state.get("workflow_run_id"),
        "decision": decision,
        "risk_score": risk_score,
        "risk_score_description": RISK_SCORE_CLARIFICATION,
        "risk_rubric_version": state.get(
            "risk_rubric_version", RISK_RUBRIC["version"]
        ),
        "policy_violations": deepcopy(views["policy_violations"]),
        "conditions": deepcopy(views["conditions"]),
        "risk_flags": deepcopy(views["risk_flags"]),
        "verified_metrics": deepcopy(state.get("verified_metrics", {})),
        "deposit_evidence": deposit_evidence(
            state.get('sanitized_data', {}).get('assets', {}).get('recent_deposits', []),
            state.get('sanitized_data', {}).get('employment', {}).get('monthly_income', 0),
        ),
        "human_context": deepcopy(human_context or {}),
        "awaiting_human_review": bool(state.get("human_review_required") and not human_context),
    }

def _format_memo_findings(findings: List[Dict[str, Any]]) -> str:
    if not findings:
        return "None."
    lines = []
    for finding in findings:
        lines.append(
            f"- [{finding.get('finding_id', 'UNIDENTIFIED')}] "
            f"({finding.get('source_agent', 'unknown')}) "
            f"{finding.get('description', '')} "
            f"Evidence: {finding.get('evidence', 'Not supplied')}. "
            f"Policy: {finding.get('policy_reference', 'Not supplied')}."
        )
    return "\n".join(lines)

def render_governed_memo(memo_input: Dict[str, Any], narrative: str) -> str:
    """Render authoritative sections in Python; the LLM supplies prose only."""

    human_context = memo_input.get("human_context", {})
    human_section = ""
    decision_label = "AI recommendation (awaiting human review)" if memo_input.get("awaiting_human_review") else "Decision"
    if human_context:
        conditions = human_context.get('conditions') or []
        condition_text = "\n" + "\n".join(f"- {item}" for item in conditions) if conditions else "None."

        human_section = (
            "\n\n## Human Review\n"
            f"AI recommendation: {human_context.get('ai_recommendation')}\n"
            f"Authoritative human decision: {memo_input['decision']}\n"
            f"Reviewer notes: {human_context.get('notes', '')}\n"
            f"Human conditions: {condition_text}"
        )
    return (
        "# Underwriting Credit Memo\n\n"
        f"Case ID: {memo_input.get('case_id')}\n"
        f"{decision_label}: {memo_input['decision']}\n"
        f"Risk Score: {memo_input['risk_score']}\n"
        f"Risk Rubric: {memo_input['risk_rubric_version']}"
        f"{human_section}\n\n"
        "## Rationale\n"
        f"{narrative.strip()}\n\n"
        "## Policy Violations\n"
        f"{_format_memo_findings(memo_input['policy_violations']) if memo_input['policy_violations'] else 'No policy violations were validated by the implemented rules using the supplied evidence.'}\n\n"
        "## Conditions\n"
        f"{_format_memo_findings(memo_input['conditions']) if memo_input['conditions'] else 'No outstanding conditions were validated from the supplied evidence.'}\n\n"
        "## Risk Flags\n"
        f"{_format_memo_findings(memo_input['risk_flags']) if memo_input['risk_flags'] else 'No compensable risk flags matched the approved scoring rubric. A score of 0 does not mean the application is risk-free.'}\n\n"
        "## Risk Score Interpretation\n"
        f"{memo_input['risk_score_description']}\n\n"
        "## Verified Metrics\n"
        f"```json\n{json.dumps(memo_input['verified_metrics'], indent=2, default=str)}\n```"
    )

def validate_decision_memo(
    memo: str, memo_input: Dict[str, Any]
) -> List[str]:
    """Reject narrative contradictions against authoritative state."""

    errors = []
    lower = memo.lower()
    rationale = (
        memo.split("## Rationale", 1)[1].rsplit("\n\n## Policy Violations\n", 1)[0]
        if "## Rationale" in memo else ""
    )
    rationale_lower = rationale.lower()
    decision_label = "AI recommendation (awaiting human review)" if memo_input.get("awaiting_human_review") else "Decision"
    if f"{decision_label}: {memo_input['decision']}" not in memo:
        errors.append("Authoritative decision is missing or changed.")
    if f"Risk Score: {memo_input['risk_score']}" not in memo:
        errors.append("Authoritative risk score is missing or changed.")
    for group in ("policy_violations", "conditions", "risk_flags"):
        for finding in memo_input[group]:
            finding_id = finding.get("finding_id")
            if finding_id and finding_id not in memo:
                errors.append(f"Memo omitted authoritative finding {finding_id}.")
    contradiction_phrases = {
        "policy_violations": ("no policy violations", "no violations"),
        "conditions": ("no conditions", "no outstanding conditions"),
        "risk_flags": ("no risk flags", "no validated risks"),
    }
    for group, phrases in contradiction_phrases.items():
        if memo_input[group] and any(phrase in lower for phrase in phrases):
            errors.append(f"Memo contradicts nonempty {group}.")
    if memo_input["decision"] == "DENIED" and memo_input["policy_violations"]:
        if re.search(r"risk score.{0,50}(caused|led to|resulted in).{0,30}den", lower):
            errors.append("Memo incorrectly attributes policy denial to risk score.")
    repeated_label_pattern = (
        r"(?im)^\s*(?:[-*]\s*)?(?:\*\*|__)?"
        r"(?:rationale for underwriting|eligibility violations|"
        r"closing conditions|compensable risk flags)"
        r"(?:\s*:\s*(?:\*\*|__)?|(?:\*\*|__)\s*:)"
    )
    if (
        re.search(r"(?m)^\s{0,3}#{1,6}\s", rationale)
        or re.search(repeated_label_pattern, rationale)
    ):
        errors.append("Rationale repeats authoritative memo sections.")
    if (
        memo_input["risk_score"] == 0
        and not memo_input["risk_flags"]
        and (
            "all evaluated risk flags are validated" in rationale_lower
            or "all risk flags are validated" in rationale_lower
        )
    ):
        errors.append(
            "Risk score 0 must mean no compensable risk flags were validated."
        )
    if re.search(r"\b(well|comfortably) within\b|\b(significantly|far) below\b", rationale_lower):
        errors.append('Use exact metric values and thresholds instead of vague safety-margin claims.')
    if re.search(r"verified as material|confirm(?:s|ing) (?:the applicant.s )?financial stability", rationale_lower):
        errors.append('Separate deposit materiality from supplied verification; neither alone establishes financial stability.')
    if unsupported_deposit_claim(rationale, memo_input.get('deposit_evidence', {'material': [], 'outstanding': []})):
        errors.append('Memo invents outstanding deposit sourcing despite supplied verification and references.')
    return errors

def generate_governed_memo(
    memo_input: Dict[str, Any], max_attempts: int = 2
) -> Dict[str, Any]:
    """Generate explanation, validate it, retry once, then use a safe fallback."""

    errors = []
    for attempt in range(1, max_attempts + 1):
        prompt = (
            "Write only one to three concise plain-text paragraphs explaining "
            "the authoritative underwriting result. Do not add headings, labels, "
            "bullet lists, or repeat the structured sections verbatim. "
            "Use exact metric values and thresholds (for example, DTI 42.4% against a 43% maximum). "
            "Do not say well within, comfortably within, significantly below, or far below. "
            "Deposit materiality and sourcing verification are different checks. When supported, "
            "say: All material deposits have supplied verification statuses and document references. "
            "Do not claim independent verification or infer financial stability from deposits alone. "
            "If awaiting_human_review is true, describe an AI recommendation pending human review, "
            "not a completed approval or final decision. "
            "Treat the JSON as immutable. Do not add, remove, relabel, or "
            "contradict findings. Explain eligibility violations, closing "
            "conditions, and compensable risk flags naturally in prose; never "
            "use those phrases as headings or labels. Never say the risk score "
            "caused a denial. If an approved exception exists in a metric, "
            "describe its effective status. When risk_score is 0 and risk_flags "
            "is empty, say that no compensable risk flags were validated; never "
            "say that all risk flags were validated. Previous validation errors, if any, "
            f"must be corrected: {errors}.\n\nAUTHORITATIVE_MEMO_INPUT:\n"
            + json.dumps(memo_input, indent=2, default=str)
        )
        try:
            response = get_model().invoke([
                SystemMessage(content=(
                    "You explain an already determined underwriting result. "
                    "You have no authority to change facts or decisions."
                )),
                HumanMessage(content=prompt),
            ])
            narrative = (response.content or "").strip()
            if not narrative:
                raise ValueError("Memo rationale was empty.")
            memo = render_governed_memo(memo_input, narrative)
            errors = validate_decision_memo(memo, memo_input)
            if not errors:
                return {"memo": memo, "status": "VALIDATED", "errors": [], "attempts": attempt}
        except Exception as error:
            errors = [f"Memo generation failed: {error}"]
    fallback = (
        "The recommendation or decision and the listed findings were produced by the "
        "governed workflow. Automated narrative generation did not pass "
        "consistency validation; no additional interpretation is asserted."
    )
    memo = render_governed_memo(memo_input, fallback)
    return {"memo": memo, "status": "FALLBACK", "errors": errors, "attempts": max_attempts}

def hitl_decision_agent_node(
    state: UnderwritingStateWithHumanReview
) -> UnderwritingStateWithHumanReview:
    """Calculate the authoritative score/decision; use the LLM for memo only."""

    if (state.get("critic_result") or {}).get("status") != "PASSED":
        raise ValueError("Decision Agent requires a completed, passing Critic review.")
    if not state.get("finding_validation_complete", False):
        raise ValueError("Decision Agent requires deterministic finding validation.")
    if state.get("ambiguous_findings"):
        raise ValueError("Decision Agent cannot run with unresolved ambiguities.")
    statuses = state.get("specialist_status", {})
    if not all(statuses.get(agent) == "completed" for agent in SPECIALIST_ORDER):
        raise ValueError("Decision Agent requires all specialists to be completed.")
    final_findings = state.get("final_findings", [])
    validate_finding_classification_consistency(final_findings)
    views = derive_final_finding_views(final_findings)
    decision = determine_underwriting_decision(
        views["policy_violations"], views["conditions"], views["information_gaps"]
    )
    risk_score = calculate_risk_score(views["risk_flags"])
    human_review_required = state.get("require_reviewer_decision", False) or determine_human_review_required(
        risk_score, views["risk_flags"], state.get("bias_flags", []), decision
    )
    memo_input = build_memo_input({**state, "human_review_required": human_review_required}, decision, risk_score, views)
    memo_result = generate_governed_memo(memo_input)
    return {
        **views,
        "final_findings": final_findings,
        "risk_score": risk_score,
        "final_decision": decision,
        "decision_memo": memo_result["memo"],
        "memo_status": memo_result["status"],
        "memo_validation_errors": memo_result["errors"],
        "memo_attempts": memo_result["attempts"],
        "human_review_required": human_review_required,
        "analysis_complete": True,
        "next_agent": "human_review" if human_review_required else "finalization",
        "workflow_status": (
            "PENDING_HUMAN_REVIEW"
            if human_review_required else "READY_FOR_FINALIZATION"
        ),
        "reasoning_chain": [
            f"Decision Agent: {decision}; deterministic risk score {risk_score}; "
            f"rubric {state.get('risk_rubric_version', RISK_RUBRIC['version'])}"
        ],
        "audit_log": [make_audit_event(
            state, "decision", "DECISION_AND_MEMO_COMPLETED",
            details={
                "decision": decision, "risk_score": risk_score,
                "memo_status": memo_result["status"],
            },
        )],
    }

from langgraph.types import interrupt, Command

AGENT_TO_INFORMATION_SECTIONS = {
    "credit": {"credit_score", "credit_history"},
    "income": {"employment", "debts", "loan"},
    "asset": {"assets", "loan"},
    "collateral": {"property", "loan"},
}

AGENT_PRIMARY_INFORMATION_SECTION = {
    "credit": "credit_history",
    "income": "employment",
    "asset": "assets",
    "collateral": "property",
}

INFORMATION_SECTION_DEPENDENCIES = {
    "credit_score": {"credit"},
    "credit_history": {"credit"},
    "employment": {"income", "asset"},
    "debts": {"income"},
    "assets": {"asset"},
    "property": {"collateral"},
    "loan": {"income", "asset", "collateral"},
}

DOCUMENT_REQUIREMENT_TOKENS = (
    "document", "paystub", "w-2", "statement", "reference"
)

def derive_requested_information_sections(
    state: UnderwritingStateWithHumanReview,
) -> set:
    """Derive editable sections from requested fields using one shared map."""

    targets = state.get("information_target_agents", [])
    authorized = {
        section for agent in targets
        for section in AGENT_TO_INFORMATION_SECTIONS.get(agent, set())
    }
    requested = set()
    for finding in state.get("pending_items", []):
        agent = finding.get("source_agent")
        finding_sections = set()
        for requirement in finding.get("required_information", []):
            field = str(requirement.get("field_or_evidence", ""))
            section = field.split(".", 1)[0]
            if section in authorized:
                finding_sections.add(section)
        if not finding_sections:
            primary = AGENT_PRIMARY_INFORMATION_SECTION.get(agent)
            if primary in authorized:
                finding_sections.add(primary)
        requested.update(finding_sections)
    if not requested:
        requested.update(
            AGENT_PRIMARY_INFORMATION_SECTION[agent]
            for agent in targets
            if agent in AGENT_PRIMARY_INFORMATION_SECTION
        )
    return requested

def normalize_document_references(
    references: Any, pending_items: List[Dict[str, Any]]
) -> tuple:
    """Validate opaque references and associate multi-finding evidence by ID."""

    document_finding_ids = []
    for finding in pending_items:
        if any(
            any(
                token in str(req.get("field_or_evidence", "")).lower()
                for token in DOCUMENT_REQUIREMENT_TOKENS
            )
            for req in finding.get("required_information", [])
        ):
            finding_id = finding.get("finding_id")
            if finding_id:
                document_finding_ids.append(finding_id)

    def valid(reference):
        return (
            isinstance(reference, str)
            and bool(re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._:/-]{2,199}", reference
            ))
            and "://" not in reference
        )

    errors = []
    reference_map = {}
    if isinstance(references, dict):
        unknown = sorted(set(references) - set(document_finding_ids))
        if unknown:
            errors.append(
                f"Document references use unknown finding IDs: {unknown}"
            )
        for finding_id, items in references.items():
            if (
                not isinstance(items, list)
                or not items
                or not all(valid(item) for item in items)
            ):
                errors.append(
                    f"Document references for {finding_id} must be "
                    "nonempty opaque IDs."
                )
            else:
                reference_map[finding_id] = list(dict.fromkeys(items))
    elif isinstance(references, list):
        if not all(valid(item) for item in references):
            errors.append("Document references must be nonempty opaque IDs.")
        elif len(document_finding_ids) > 1 and references:
            errors.append(
                "Multiple findings require documents; submit a mapping from "
                "finding_id to reference IDs."
            )
        elif references:
            key = (
                document_finding_ids[0]
                if document_finding_ids else "_general"
            )
            reference_map[key] = list(dict.fromkeys(references))
    else:
        errors.append(
            "Document references must be a list of opaque IDs or a "
            "finding-ID mapping."
        )

    flattened = [
        reference for items in reference_map.values() for reference in items
    ]
    return flattened, reference_map, errors

def information_collection_node(
    state: UnderwritingStateWithHumanReview
) -> UnderwritingStateWithHumanReview:
    """Pause for evidence submission without requesting a loan decision."""

    targets = state.get("information_target_agents", [])
    requested_sections = derive_requested_information_sections(state)
    sanitized = state.get("sanitized_data", {})
    packet_template = {
        section: deepcopy(
            sanitized.get(section, {} if section != "credit_score" else None)
        )
        for section in sorted(requested_sections)
    }
    # Make every requested dotted field visible in the prefilled packet,
    # including fields that were absent from the original application.
    for finding in state.get("pending_items", []):
        for requirement in finding.get("required_information", []):
            field = requirement.get("field_or_evidence", "")
            if "." not in field:
                continue
            section, nested_field = field.split(".", 1)
            if isinstance(packet_template.get(section), dict):
                packet_template[section].setdefault(nested_field, None)

    response = interrupt({
        "interrupt_type": "INFORMATION_COLLECTION",
        "case_id": state["case_id"],
        "workflow_run_id": state.get("workflow_run_id"),
        "hitl_implementation_version": state.get(
            "hitl_implementation_version", HITL_IMPLEMENTATION_VERSION
        ),
        "pending_items": state.get("pending_items", []),
        "information_target_agents": targets,
        "packet_template": packet_template,
        "submission_instructions": (
            "Edit and submit the complete prefilled domain packet. "
            "Do not remove existing fields and do not add unrelated "
            "application sections."
        ),
        "critic_result": state.get("critic_result"),
        "critic_history": state.get("critic_history", []),
        "specialist_findings": state.get("specialist_findings", []),
        "validation_errors": state.get("information_validation_errors", []),
        "required_response": {
            "provided_information": (
                "Complete affected-domain packet; partial nested updates "
                "are rejected"
            ),
            "document_references": (
                "Use a list of opaque reference IDs for one finding; "
                "use a finding_id-to-reference-list mapping when multiple "
                "findings require documents"
            ),
            "notes": "Optional submission explanation",
        },
    })
    return {
        "submitted_information": redact_direct_identifiers(
            response.get("provided_information", {})
        ),
        "submitted_document_references": response.get("document_references", []),
        "information_submission_notes": redact_direct_identifiers(
            response.get("notes", "")
        ),
        "information_submission_completed": False,
        "workflow_status": "INFORMATION_SUBMITTED",
        "next_agent": "validate_information",
        "reasoning_chain": ["Information Collection: submission received"],
        "audit_log": [make_audit_event(
            state, "information_collection", "INFORMATION_RECEIVED",
            details={"target_agents": targets},
        )],
    }

def merge_supplemental_information(
    base: Dict[str, Any], supplemental: Dict[str, Any]
) -> Dict[str, Any]:
    """Atomically replace complete submitted domain sections in a copy."""

    protected_paths = find_direct_identifier_paths(supplemental)
    if protected_paths:
        raise ValueError(
            "PII fields cannot be submitted through this form: "
            f"{protected_paths}"
        )
    merged = deepcopy(base)
    for section, packet in supplemental.items():
        merged[section] = redact_direct_identifiers(packet)
    return merged

def validate_information_submission_node(
    state: UnderwritingStateWithHumanReview
) -> UnderwritingStateWithHumanReview:
    """Validate complete domain packets, then prepare affected specialists."""

    provided = state.get("submitted_information", {})
    references = state.get("submitted_document_references", [])
    current = state.get("sanitized_data", {})
    targets = state.get("information_target_agents", [])
    errors = []

    if not isinstance(provided, dict):
        errors.append("Provided information must be a JSON object.")
        provided = {}
    normalized_references, reference_map, reference_errors = (
        normalize_document_references(
            references, state.get("pending_items", [])
        )
    )
    errors.extend(reference_errors)
    if not errors and not provided and not normalized_references:
        errors.append("Provide requested information or a document reference.")

    # Collection and validation use the same ownership map. Requiring the
    # complete current shape prevents partial replacement from retaining stale
    # nested values such as base_salary=0.
    authorized_sections = {
        section for agent in targets
        for section in AGENT_TO_INFORMATION_SECTIONS.get(agent, set())
    }
    submitted_sections = set(provided)
    unauthorized = sorted(submitted_sections - authorized_sections)
    if unauthorized:
        errors.append(
            "Sections not authorized for this information request: "
            f"{unauthorized}"
        )

    # Require every section derived from the actual pending requirements,
    # not every section the target agent could theoretically consume.
    required_sections = derive_requested_information_sections(state)
    for section in sorted(required_sections):
        if section not in provided:
            errors.append(
                f"Complete {section} packet is required for this request."
            )
            continue
        existing_packet = current.get(section)
        submitted_packet = provided.get(section)
        if isinstance(existing_packet, dict):
            if not isinstance(submitted_packet, dict):
                errors.append(f"{section} must be a JSON object.")
                continue
            missing = sorted(set(existing_packet) - set(submitted_packet))
            if missing:
                errors.append(
                    f"Complete {section} packet required. Missing fields: {missing}"
                )

    supported_sections = set(INFORMATION_SECTION_DEPENDENCIES)
    unknown = sorted(submitted_sections - supported_sections)
    if unknown:
        errors.append(f"Unsupported information sections: {unknown}")

    updated_sanitized = current
    if not errors and provided:
        try:
            updated_sanitized = merge_supplemental_information(current, provided)
        except ValueError as error:
            errors.append(str(error))

    # Validate each specifically requested fact after building the candidate
    # state. Document requirements are satisfied only by secure references.
    if not errors:
        for finding in state.get("pending_items", []):
            for requirement in finding.get("required_information", []):
                field = requirement.get("field_or_evidence", "")
                field_lower = field.lower()
                is_document_requirement = any(
                    token in field_lower
                    for token in DOCUMENT_REQUIREMENT_TOKENS
                )
                if is_document_requirement:
                    finding_id = finding.get("finding_id")
                    finding_references = (
                        reference_map.get(finding_id, [])
                        or reference_map.get("_general", [])
                    )
                    if not finding_references:
                        errors.append(
                            f"Missing document reference for "
                            f"{finding_id or field}: {field}"
                        )
                    continue
                if "." in field:
                    value = updated_sanitized
                    for part in field.split("."):
                        value = value.get(part) if isinstance(value, dict) else None
                    if value is None or value == "" or value == 0:
                        errors.append(f"Missing usable value for: {field}")

    if errors:
        return {
            "information_validation_errors": errors,
            "information_submission_completed": False,
            "workflow_status": "PENDING_INFORMATION",
            "next_agent": "information_collection",
            "reasoning_chain": ["Information Validation: failed"],
            "audit_log": [make_audit_event(
                state, "validate_information", "INFORMATION_REJECTED",
                status="FAILED", details={"errors": errors},
            )],
        }

    affected_agents = set(targets)
    for section in submitted_sections:
        affected_agents.update(
            INFORMATION_SECTION_DEPENDENCIES.get(section, set())
        )
    targets = sorted(affected_agents)
    resolved_ambiguity_ids = list(state.get("resolved_ambiguity_ids", []))
    resolved_ambiguity_ids.extend(
        item.get("finding_id")
        for item in state.get("pending_items", [])
        if item.get("finding_type") == "AMBIGUOUS"
        and item.get("finding_id")
    )
    resolved_ambiguity_ids = sorted(set(resolved_ambiguity_ids))

    evidence_packet = {
        "provided_information": provided,
        "document_references": normalized_references,
        "document_reference_map": reference_map,
        "submission_notes": redact_direct_identifiers(
            state.get("information_submission_notes", "")
        ),
        "information_gap_resolved": True,
    }
    feedback = dict(state.get("correction_feedback", {}))
    statuses = dict(state.get("specialist_status", {}))
    for agent in targets:
        feedback[agent] = [{"submitted_evidence": evidence_packet}]
        statuses[agent] = "pending"

    return {
        "information_validation_errors": [],
        "information_submission_completed": True,
        "submitted_document_references": normalized_references,
        "resolved_ambiguity_ids": resolved_ambiguity_ids,
        "workflow_status": "IN_PROGRESS",
        "next_agent": "coordinator",
        "pending_items": [],
        "sanitized_data": updated_sanitized,
        "correction_feedback": feedback,
        "specialist_status": statuses,
        "specialist_findings": [
            item for item in state.get("specialist_findings", [])
            if item.get("source_agent") not in targets
        ],
        "critic_result": None,
        "finding_validation_complete": False,
        "final_findings": [],
        "ambiguous_findings": [],
        "risk_flags": [],
        "policy_violations": [],
        "conditions": [],
        "reasoning_chain": [
            "Information Validation: complete domain packets accepted; "
            "targeted reanalysis prepared"
        ],
        "audit_log": [make_audit_event(
            state, "validate_information", "INFORMATION_ACCEPTED",
            details={"target_agents": targets, "sections": sorted(submitted_sections)},
        )],
    }

def route_after_information_validation(
    state: UnderwritingStateWithHumanReview
) -> str:
    return (
        "coordinator" if state.get("information_submission_completed")
        else "information_collection"
    )

def human_review_node(
    state: UnderwritingStateWithHumanReview
) -> UnderwritingStateWithHumanReview:
    """Pause the graph and record a human underwriting response.

    This node only collects the response. A separate validation node
    determines whether the response is complete and acceptable.
    """

    review_response = interrupt({
        "interrupt_type": "HUMAN_REVIEW",
        "case_id": state["case_id"],
        "workflow_run_id": state.get("workflow_run_id"),
        "hitl_implementation_version": state.get(
            "hitl_implementation_version", HITL_IMPLEMENTATION_VERSION
        ),
        "workflow_status": state.get("workflow_status"),
        "next_agent": state.get("next_agent"),
        "reasoning_chain": state.get("reasoning_chain", []),
        "human_review_required": state.get("human_review_required", False),

        # Only sanitized application data is exposed for review.
        "sanitized_data": state.get("sanitized_data", {}),

        # Complete specialist report
        "credit_analysis": state.get("credit_analysis"),
        "income_analysis": state.get("income_analysis"),
        "asset_analysis": state.get("asset_analysis"),
        "collateral_analysis": state.get("collateral_analysis"),

        # Quality and compliance findings
        "bias_flags": state.get("bias_flags", []),
        "policy_violations": state.get("policy_violations", []),
        "risk_flags": state.get("risk_flags", []),
        "risk_score_description": RISK_SCORE_CLARIFICATION,
        "risk_rubric_version": state.get(
            "risk_rubric_version", RISK_RUBRIC["version"]
        ),
        "specialist_findings": state.get("specialist_findings", []),
        "rejected_findings": state.get("rejected_findings", []),
        "ambiguous_findings": state.get("ambiguous_findings", []),
        "critic_result": state.get("critic_result"),
        "critic_history": state.get("critic_history", []),
        "final_findings": state.get("final_findings", []),
        "conditions": state.get("conditions", []),
        "pending_items": state.get("pending_items", []),
        "specialist_retry_counts": state.get("specialist_retry_counts", {}),

        # AI recommendation
        "ai_recommendation": state.get("final_decision"),
        "risk_score": state.get("risk_score"),
        "decision_memo": state.get("decision_memo"),
        "memo_status": state.get("memo_status"),
        "memo_validation_errors": state.get("memo_validation_errors", []),

        # Feedback from a previous invalid submission
        "validation_errors": state.get(
            "human_review_validation_errors", []
        ),

        "required_response": {
            "decision": (
                "APPROVED, DENIED, or CONDITIONAL_APPROVAL"
            ),
            "notes": "Required review justification",
            "conditions": (
                "Required for CONDITIONAL_APPROVAL; otherwise empty"
            ),
        },
    })

    # LangGraph merges this partial update into the existing state.
    return {
        "human_decision": review_response.get("decision"),
        "human_notes": redact_direct_identifiers(review_response.get("notes")),
        "human_conditions": review_response.get("conditions", []),
        "human_review_completed": False,
        "workflow_status": "HUMAN_REVIEW_SUBMITTED",
        "next_agent": "validate_human_review",
        "reasoning_chain": [
            "Human Review: Reviewer response received"
        ],
        "audit_log": [make_audit_event(
            state, "human_review", "HUMAN_RESPONSE_RECEIVED"
        )],
    }

def validate_human_review_node(
    state: UnderwritingStateWithHumanReview
) -> UnderwritingStateWithHumanReview:
    """Validate the structure and completeness of a human response.

    This node does not judge whether the underwriting decision is correct.
    It only ensures that the response is usable by the workflow.
    """

    errors = []
    valid_decisions = {
        "APPROVED",
        "DENIED",
        "CONDITIONAL_APPROVAL",
    }

    raw_decision = state.get("human_decision")
    decision = (
        raw_decision.strip().upper().replace(" " , "_")
        if isinstance(raw_decision, str) else raw_decision
    )
    notes = state.get("human_notes")
    conditions = state.get("human_conditions", [])

    # Validate the selected decision.
    if not isinstance(decision, str) or decision not in valid_decisions:
        errors.append(
            "Decision must be APPROVED, DENIED, or "
            "CONDITIONAL_APPROVAL."
        )

    # Require a minimally useful human justification.
    if not isinstance(notes, str) or len(notes.strip()) < 20:
        errors.append(
            "Provide review notes containing at least 20 characters."
        )

    # Conditions must be a list containing nonempty strings.
    normalized_conditions = []
    if not isinstance(conditions, list):
        errors.append("Conditions must be provided as a list.")
    else:
        invalid_conditions = [
            condition
            for condition in conditions
            if not isinstance(condition, str)
            or not condition.strip()
        ]
        if invalid_conditions:
            errors.append(
                "Every condition must be a nonempty string."
            )
        else:
            normalized_conditions = [
                condition.strip() for condition in conditions
            ]

    # Conditional approval requires actionable conditions. Other
    # decisions should not carry conditional-approval requirements.
    if decision == "CONDITIONAL_APPROVAL" and not normalized_conditions:
        errors.append(
            "Conditional approval requires at least one condition."
        )
    elif decision in {"APPROVED", "DENIED"} and normalized_conditions:
        errors.append(
            "Conditions are only allowed for CONDITIONAL_APPROVAL."
        )

    validation_passed = not errors

    # Return only fields changed by this node.
    return {
        "human_decision": decision,
        "human_conditions": normalized_conditions,
        "human_review_validation_errors": errors,
        "human_review_completed": validation_passed,
        "workflow_status": (
            "HUMAN_REVIEW_COMPLETED"
            if validation_passed else "PENDING_HUMAN_REVIEW"
        ),
        "next_agent": (
            "finalization" if validation_passed else "human_review"
        ),
        "reasoning_chain": [
            "Human Review Validation: "
            + ("Passed" if validation_passed else "Failed")
        ],
        "audit_log": [make_audit_event(
            state, "validate_human_review",
            "HUMAN_REVIEW_VALIDATED" if validation_passed else "HUMAN_REVIEW_REJECTED",
            status="SUCCESS" if validation_passed else "FAILED",
            details={"errors": errors},
        )],
    }

def route_after_human_validation(
    state: UnderwritingStateWithHumanReview
) -> str:
    """Route valid reviews to finalization and invalid reviews back."""

    if state.get("human_review_completed", False):
        return "finalization"

    return "human_review"

def finalization_node(
    state: UnderwritingStateWithHumanReview
) -> UnderwritingStateWithHumanReview:
    """Set the authoritative outcome and prepare the final memo.

    Decision authority is deterministic. The LLM is used only to draft
    a reconciled narrative after a completed human review.
    """

    # No human review: preserve the AI recommendation and its memo.
    if not state.get("human_review_required", False):
        ai_decision = state.get("final_decision")
        if not ai_decision:
            raise ValueError(
                "Cannot finalize without an AI recommendation."
            )

        return {
            "authoritative_decision": ai_decision,
            "final_reconciled_memo": state.get("decision_memo"),
            "workflow_status": "COMPLETED",
            "next_agent": None,
            "analysis_complete": True,
            "pending_items": [],
            "reasoning_chain": [
                "Finalization: AI recommendation became authoritative; "
                "human review was not required"
            ],
            "audit_log": [make_audit_event(
                state, "finalization", "AI_DECISION_FINALIZED",
                details={"decision": ai_decision},
            )],
        }

    # Human review path: validation must have completed successfully.
    if not state.get("human_review_completed", False):
        raise ValueError(
            "Cannot finalize before human review validation passes."
        )

    human_decision = state.get("human_decision")
    human_notes = (state.get("human_notes") or "").strip()
    human_conditions = state.get("human_conditions", [])

    views = derive_final_finding_views(state.get("final_findings", []))
    for index, condition in enumerate(human_conditions, start=1):
        views["conditions"].append({
            "finding_id": f"HUMAN-C{index:03d}",
            "source_agent": "human_underwriter",
            "finding_type": "CONDITION",
            "description": condition,
            "evidence": "Authoritative human review",
            "policy_reference": "Human underwriting judgment",
        })
    memo_input = build_memo_input(
        state, human_decision, state.get("risk_score") or 0, views,
        human_context={
            "ai_recommendation": state.get("final_decision"),
            "notes": human_notes,
            "conditions": human_conditions,
        },
    )
    memo_result = generate_governed_memo(memo_input)

    return {
        "authoritative_decision": human_decision,
        "final_reconciled_memo": memo_result["memo"],
        "memo_status": memo_result["status"],
        "memo_validation_errors": memo_result["errors"],
        "memo_attempts": memo_result["attempts"],
        "workflow_status": "COMPLETED",
        "next_agent": None,
        "analysis_complete": True,
        "pending_items": [],
        "reasoning_chain": [
            "Finalization: Human decision became authoritative; governed memo completed"
        ],
        "audit_log": [make_audit_event(
            state, "finalization", "HUMAN_DECISION_FINALIZED",
            details={
                "decision": human_decision,
                "memo_status": memo_result["status"],
            },
        )],
    }

def route_after_decision(
    state: UnderwritingStateWithHumanReview
) -> str:
    """Route applications to human review or finalization."""

    if state.get("human_review_required", False):
        return "human_review"

    return "finalization"
