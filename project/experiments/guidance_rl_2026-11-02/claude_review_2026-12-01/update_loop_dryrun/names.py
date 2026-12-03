"""自动拒绝：候选文字里出现任一训练题的工具名、角色名（下划线或空格写法，整词）或领域名。"""
import re
from dr_common import registry, PT
DOMAIN_WORDS = ['finance', 'financial', 'daily life', 'daily_life', 'ecommerce', 'e-commerce', 'office', 'social interaction', 'social_interaction', 'social media',
                'software engineering', 'software_engineering', 'healthcare', 'legal compliance', 'legal_compliance']


def vocabulary():
    ids = set()
    for tid in registry():
        _, roles, tools = PT.view(tid); ids |= set(roles) | set(tools)
    return ids


_V = None


def name_hits(text):
    global _V
    if _V is None: _V = vocabulary()
    low = text.lower(); hits = []
    for i in sorted(_V):
        forms = {i.lower()} | ({i.lower().replace('_', ' ')} if '_' in i else set())
        if any(re.search(r'(?<![a-z0-9_])' + re.escape(f) + r'(?![a-z0-9_])', low) for f in forms): hits.append(i)
    hits += [w for w in DOMAIN_WORDS if re.search(r'(?<![a-z0-9_])' + re.escape(w) + r'(?![a-z0-9_])', low)]
    return hits
