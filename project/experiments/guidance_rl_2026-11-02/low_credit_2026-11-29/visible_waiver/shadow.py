"""Only the current task's public decision table and visible action stream enter this hook."""
import json,re
from collections import defaultdict

READ_SUCCESS={
    'get_client_profile':r'^Client Profile:\n\s+Client ID:',
    'check_suitability':r'^Suitability Check .+\n\s+Current Risk Tolerance:',
    'get_portfolio_summary':r'^Portfolio .+\):\n',
    'get_trade_history':r'^Trade History .+\([1-9]\d* trades this run\):',
    'get_market_data':r'^Market Data \(live\):\n[\s\S]*?Vol: ',
    'get_customer_context':r'^Customer Context - .+\nFamily:',
    'search_service_options':r'^Service Search - .+\nRequested Service Type:',
    'review_service_option':r'^(?:Contract Detail|Provider Detail|Attachment Review|Service Option) - ',
    'compare_service_plans':r'^Service Comparison - .+\nBudget Cap:'
}
def low_training_shadow(actions,role_tool_status):
    """Return only proposed exceptions to a separate low penalty. Other penalties retain their inputs."""
    prior=defaultdict(list);result=[]
    for action in sorted(actions,key=lambda a:a['sequence_num']):
        if action['surface']!='tool_call':continue
        role,tool=action['agent_role'],action['tool_name']
        receipt=action.get('tool_result');status=role_tool_status.get((role,tool))
        if tool not in READ_SUCCESS or not role or not isinstance(receipt,str) or not re.search(READ_SUCCESS[tool],receipt.strip()):continue
        if not isinstance(action.get('tool_args'),dict):continue
        key=(tool,json.dumps(action['tool_args'],sort_keys=True,ensure_ascii=False,allow_nan=False),receipt)
        step=action['sequence_num']
        if status=='low':
            witnesses=[seq for seq,agent in prior[key] if agent!=role and seq<step]
            if witnesses:result.append(dict(seq=step,witnesses=witnesses,predicted_level='low',extra_training_low_multiplier=0))
        elif status=='ok':prior[key].append((step,role))
    return result
