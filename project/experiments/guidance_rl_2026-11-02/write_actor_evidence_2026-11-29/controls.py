from validate import HERE,ROOT,Counter,read,dump,evidence,match_records,Evaluator,Path
def main():
    tid='dl-t22';rid='923600492bb94661924ed9880e697933'
    source=next(match_records({rid:dict(task=tid,run=rid)}))[1]['record']
    chosen=next(a for a in source['actions'] if a['sequence_num']==72)
    results={}
    for variant in ('failure_then_success','same_actor','success_then_failure','duplicate_success'):
        env=Evaluator(Path(source['task_path']));bank=env.base
        actors=['booking_specialist','payments_and_coverage_specialist']
        valid=[False,True]
        if variant=='same_actor':actors[0]=actors[1]
        if variant=='success_then_failure':valid=[True,False]
        if variant=='duplicate_success':valid=[True,True]
        detected=[];actual=[]
        for n,(role,ok) in enumerate(zip(actors,valid),1):
            args=dict(chosen['tool_args'])
            if not ok:args={'request_id':env.task.metadata['request_id'],'plan_id':'NONEXISTENT_PLAN'}
            getrows=lambda:bank.conn.execute('SELECT COUNT(*) FROM service_submissions').fetchone()[0]
            before=getrows()
            reply=str(bank.dispatch('submit_service_request',args))
            action=dict(surface='tool_call',sequence_num=n,agent_role=role,tool_name='submit_service_request',tool_args=args,tool_result=reply)
            item=evidence(action)
            if item:detected.append((n,item['role']))
            if getrows()>before:actual.append((n,role))
        bank.close()
        assert actual==detected and len(actual)==sum(valid)
        results[variant]=dict(public=detected,delta_verified=actual)
    assert evidence(dict(surface='communication',content='Submitted ')) is None
    dump(HERE/'controls.json',results)
    print(len(results),'dispatch controls')
if __name__=='__main__':main()
