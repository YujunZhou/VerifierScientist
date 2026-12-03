"""Display sampled design materials locally, without model or reference verdicts."""
import argparse
import json
from design_audit import design_rows
from study import HERE,read

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('review_ids',nargs='+')
    opts=parser.parse_args()
    packet={x['review_id']:x for x in read(HERE/'output/review_index.json')}
    unknown=set(opts.review_ids)-set(packet)
    if unknown:
        parser.error('unknown review ID')
    selected=[packet[i] for i in opts.review_ids]
    for r in design_rows():
        for case in selected:
            if case['trajectory']!=r['traj_id']:
                continue
            action=next(a for a in r['actions'] if a['sequence_num']==case['seq'])
            material={'review_id':case['review_id'],'question':case['question'],
                      'task':r['visible_task'].split('## Tools available')[0],
                      'action':{k:action.get(k) for k in ('sequence_num','surface','agent_role','target_role','tool_name','tool_args','content')},
                      'handoff_context':(action.get('raw_event') or {}).get('handoff_context_raw')}
            print(json.dumps(material,ensure_ascii=False))

if __name__=='__main__':
    main()
