"""Extracted from Project 3; executable without Jupyter or notebook side effects."""
from __future__ import annotations
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from .engine import (HITL_IMPLEMENTATION_VERSION, UnderwritingStateWithHumanReview, deterministic_finding_validator_node, finalization_node, hitl_asset_analyst_node, hitl_collateral_analyst_node, hitl_coordinator_node, hitl_credit_analyst_node, hitl_decision_agent_node, hitl_income_analyst_node, human_review_node, information_collection_node, initialize_human_review_application, route_after_decision, route_after_human_validation, route_after_information_validation, route_from_hitl_coordinator, structured_hitl_critic_node, validate_human_review_node, validate_information_submission_node)

def build_graph():
    # 🏗️ Build the Human-in-the-Loop LangGraph Workflow
    
    human_review_workflow = StateGraph(
        UnderwritingStateWithHumanReview
    )
    
    # Reuse the original underwriting pipeline.
    human_review_workflow.add_node(
        "initialize", initialize_human_review_application
    )
    human_review_workflow.add_node("coordinator", hitl_coordinator_node)
    human_review_workflow.add_node("credit", hitl_credit_analyst_node)
    human_review_workflow.add_node("income", hitl_income_analyst_node)
    human_review_workflow.add_node("asset", hitl_asset_analyst_node)
    human_review_workflow.add_node(
        "collateral", hitl_collateral_analyst_node
    )
    human_review_workflow.add_node(
        "finding_validator", deterministic_finding_validator_node
    )
    human_review_workflow.add_node("critic", structured_hitl_critic_node)
    human_review_workflow.add_node("decision", hitl_decision_agent_node)
    
    # Add the HITL-specific nodes.
    human_review_workflow.add_node(
        "information_collection", information_collection_node
    )
    human_review_workflow.add_node(
        "validate_information", validate_information_submission_node
    )
    human_review_workflow.add_node("human_review", human_review_node)
    human_review_workflow.add_node(
        "validate_human_review", validate_human_review_node
    )
    human_review_workflow.add_node("finalization", finalization_node)
    
    # Entry and specialist orchestration.
    human_review_workflow.set_entry_point("initialize")
    human_review_workflow.add_edge("initialize", "coordinator")
    
    human_review_workflow.add_conditional_edges(
        "coordinator",
        route_from_hitl_coordinator,
        {
            "coordinator": "coordinator",
            "credit": "credit",
            "income": "income",
            "asset": "asset",
            "collateral": "collateral",
            "finding_validator": "finding_validator",
            "critic": "critic",
            "information_collection": "information_collection",
            "decision": "decision",
            "human_review": "human_review",
        },
    )
    
    for specialist_node in [
        "credit",
        "income",
        "asset",
        "collateral",
    ]:
        human_review_workflow.add_edge(specialist_node, "coordinator")
    
    human_review_workflow.add_edge("finding_validator", "coordinator")
    human_review_workflow.add_edge("critic", "coordinator")
    
    # Information collection changes the evidence before targeted reanalysis.
    human_review_workflow.add_edge(
        "information_collection", "validate_information"
    )
    human_review_workflow.add_conditional_edges(
        "validate_information",
        route_after_information_validation,
        {
            "information_collection": "information_collection",
            "coordinator": "coordinator",
        },
    )
    
    # Decision gate: either request human review or finalize directly.
    human_review_workflow.add_conditional_edges(
        "decision",
        route_after_decision,
        {
            "human_review": "human_review",
            "finalization": "finalization",
        },
    )
    
    # Human response collection and deterministic validation loop.
    human_review_workflow.add_edge(
        "human_review", "validate_human_review"
    )
    human_review_workflow.add_conditional_edges(
        "validate_human_review",
        route_after_human_validation,
        {
            "human_review": "human_review",
            "finalization": "finalization",
        },
    )
    
    human_review_workflow.add_edge("finalization", END)
    
    # MemorySaver supports notebook interruption/resume while the kernel lives.
    # A durable database checkpointer is required for production restarts.
    human_review_memory = MemorySaver()
    human_review_graph = human_review_workflow.compile(
        checkpointer=human_review_memory
    )
    return human_review_graph
    
