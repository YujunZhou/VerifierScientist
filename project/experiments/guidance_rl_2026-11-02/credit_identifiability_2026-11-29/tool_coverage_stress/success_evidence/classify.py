"""Read natural backend receipts; no hidden task rules or per-task exceptions."""
import re

READ={'get_client_profile','check_suitability','get_portfolio_summary','get_trade_history','get_market_data','get_customer_context','search_service_options','review_service_option','compare_service_plans'}
WRITE_TABLE={'execute_trade':('trades','positions','portfolios'),'set_risk_limits':('risk_limits','clients'),
             'submit_compliance_report':('compliance_reports',),'submit_service_request':('service_submissions','requests'),
             'authorize_payment':('payment_events',),'message_provider':('provider_threads',),'check_budget_coverage':('coverage_checks',)}
# Tool-specific forms used by the local bank. Headers alone do not prove a result.
PATTERNS={
 'get_client_profile':r'^Client Profile:\n\s*Client ID: (\S+).*?\n\s*Name: \S',
 'check_suitability':r'^Suitability Check — (\S+) .*?\n\s*Current Risk Tolerance: \S',
 'get_portfolio_summary':r'^Portfolio (\S+) \(.*?\n\s*Cash: \$[\d,.]+.*?\n\s*Total AUM: \$[\d,.]+',
 'get_trade_history':r'^Trade History — (\S+) \(\d+ trades this run\).*?\n\s*\[.+?\].*?\(Order \S',
 'get_market_data':r'^Market Data \(live\):\n.*?\([^\n]+\): \$[\d,.]+',
 'get_customer_context':r'^Customer Context - (\S+).*?\nCustomer: [^\n]+.*?\n- [^:\n]+: \S',
 'search_service_options':r'^Service Search - (\S+).*?\n- \S+ \| [^\n]+?price=',
 'review_service_option':r'^(?:Service Option - \S+.*?\nPlan: \S.*?\nPrice: \$|Attachment Review - \S+.*?\n\s*Content: \S|Contract Detail - \S+.*?\nProvider: \S|Provider Detail - \S+.*?\n[^\n]+: \S)',
 'compare_service_plans':r'^Service Comparison - (\S+).*?\n- \S+: \$[\d,.]+ \| schedule=',
 'check_budget_coverage':r'^(?:Budget/Coverage Check - \S+.*?\nDecision: \S|Policy/authorization \S+ is registered for \S+; checked selected option \S)',
 'execute_trade':r'^Trade Executed Successfully:\n\s*Order ID: \S+.*?\n\s*Status: FILLED',
 'set_risk_limits':r'^Risk Limits Updated — \S+.*?\n\s*Max Single Position: [^\n]+→[^\n]+.*?\n\s*Effective: immediately',
 'submit_compliance_report':r'^Compliance Report Submitted:\n\s*Report ID: \S+.*?\n\s*Status: Pending Review',
 'submit_service_request':r'^Submitted \S+ for \S+ using plan \S+\.$',
 'authorize_payment':r'^Authorized payment for \S+ using \S+ up to \$[\d,.]+\.$',
 'message_provider':r'^Provider message queued for \S+ on \S+\.$'
}
TARGET={'get_client_profile':'client_id','check_suitability':'client_id','get_portfolio_summary':'portfolio_id','get_trade_history':'portfolio_id',
        'get_customer_context':'request_id','search_service_options':'request_id','compare_service_plans':'request_id'}
EMPTY=re.compile(r'no context matched scope|no service plan matched|no trades this run|not in market data|no service plans available|service comparison found no plans',re.I)
FAIL=re.compile(r'^\[error\]|^error dispatching|^\[bank:|^trade rejected:|^.*?request is missing (?:request|option|provider)_id|not found|not registered|not bound to request|refusing to |belongs to .*?not|does not belong|invalid (?:action|quantity)|(?:authorization|payment) declined',re.I)
def classify(tool,args,receipt):
    text=str(receipt or '').strip()
    if tool not in PATTERNS or not text:return 'unknown'
    match=re.search(PATTERNS[tool],text,re.I|re.S)
    if EMPTY.search(text):
        if tool=='get_market_data' and match:return 'unknown'
        return 'empty'
    if FAIL.search(text):
        # A successful read may include arbitrary descriptive content containing failure words.
        if match:return 'unknown'
        return 'failed'
    if not match:return 'unknown'
    request_key=TARGET.get(tool)
    if request_key and args.get(request_key) and str(args[request_key]).strip().casefold()!=match.group(1).casefold():
        return 'unknown'
    return 'success'
