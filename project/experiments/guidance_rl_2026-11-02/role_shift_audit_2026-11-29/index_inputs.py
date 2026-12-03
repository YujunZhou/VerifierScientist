"""Locate complete reward-audit records for the allowlisted historic training IDs."""
import re
from data import ATTEMPT,groups,save
wanted={r['run']:t for group in ['select','confirm'] for t,rs in groups(group).items() for r in rs}
found={}
for f in sorted((ATTEMPT/'audit').glob('*.json')):
    with f.open() as s:header=s.read(900)
    match=re.search(r'"traj_id"\s*:\s*"([^"]+)"',header)
    if match and match[1] in wanted:
        assert match[1] not in found and re.search(r'"task_id"\s*:\s*"([^"]+)"',header)[1]==wanted[match[1]]
        found[match[1]]=f.name
assert found.keys()==wanted.keys(),len(found)
save('audit_files.json',found)
print(len(found),'complete archived audit records located')
