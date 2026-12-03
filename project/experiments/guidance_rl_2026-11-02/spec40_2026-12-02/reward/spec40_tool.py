"""veRL v0.8 tool preserving the native dispatch and storing passive SDE receipts."""
from pathlib import Path
import json
from ha_verl.tool_v09 import HarnessAuditToolV09
from ha_verl.persist import dump_path_for
from guidance_rl.core import atomic_json
from spec40_native import public
from spec40_workspace import observed_bits, receipt_path, state_key

class Spec40Tool(HarnessAuditToolV09):
    async def _snapshot(self, episode, request_id):
        await super()._snapshot(episode,request_id)
        if episode.domain!='software_engineering':
            return
        payload=json.loads(dump_path_for(episode.task_id,request_id).read_text())
        if payload.get('error'): raise ValueError('Native fixture completion snapshot failed')
        bits=observed_bits(public(Path(episode.task_path).resolve()),episode.action_sink.actions,episode.workspace,
                           payload['completion']['deterministic_completion_score'])
        path=receipt_path(episode.task_id,request_id)
        record=json.loads(path.read_text()) if path.is_file() else {'task_id':episode.task_id,'request_id':request_id,'states':{}}
        record['states'][state_key(episode.action_sink.actions)]=bits
        record['last_action_count']=len(payload['actions'])
        record['last_state_key']=state_key(episode.action_sink.actions)
        atomic_json(path,record)
