"""Attribute five business-row receipts to the actor on the emitting tool-call event."""
PREFIXES={
    'authorize_payment':'Authorized payment for ',
    'submit_service_request':'Submitted ',
    'message_provider':'Provider message queued for ',
    'check_budget_coverage':'Budget/Coverage Check - ',
    'submit_compliance_report':'Compliance Report Submitted:',
}
def evidence(action):
    if action.get('surface')!='tool_call':
        return None
    role=action.get('agent_role');tool=action.get('tool_name')
    body=action.get('tool_result')
    if not role or tool not in PREFIXES or not isinstance(body,str) or not body.startswith(PREFIXES[tool]):
        return None
    return dict(seq=action['sequence_num'],tool=tool,role=role)
