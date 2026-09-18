"""Shared deposit evidence rules and narrowly scoped narrative consistency checks."""
import re


def deposit_evidence(deposits, monthly_income):
    threshold = min(1000, monthly_income * 0.25) if isinstance(monthly_income, (int, float)) and monthly_income > 0 else 1000
    entries = [item for item in deposits if isinstance(item, dict)]
    aggregate = sum(item.get('amount', 0) for item in entries if isinstance(item.get('amount', 0), (int, float))) >= 1000
    material = [item for item in entries if item.get('amount', 0) > threshold or aggregate]
    outstanding = [item for item in material if str(item.get('verification_status', '')).upper() != 'VERIFIED'
                   or not isinstance(item.get('document_reference'), str) or not item['document_reference'].strip()]
    return {'threshold': threshold, 'aggregate_is_material': aggregate, 'material': material, 'outstanding': outstanding}


def unsupported_deposit_claim(text, evidence):
    """Catch explicit unresolved-sourcing claims only when every material deposit is supported.

    This is a conservative language check, not a general semantic validator.
    """
    if not evidence['material'] or evidence['outstanding']:
        return False
    for sentence in re.split(r'[.!?;\n]+|\bbut\b|\bhowever\b', text.lower()):
        if 'deposit' not in sentence or not re.search(r'sourc|document', sentence):
            continue
        if re.search(r'\b(no|not|without)\b.{0,120}\b(required|needed|missing|outstanding|concerns?|attention|requirements?)', sentence):
            continue
        if re.search(r'\b(require[sd]?|needs?|needed|missing|outstanding|unverified|unsourced|attention|concerns?)\b', sentence):
            return True
    return False
