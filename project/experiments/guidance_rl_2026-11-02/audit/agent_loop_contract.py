"""Exercise actual subclass hooks with the installed veRL base mocked at generation."""
import asyncio,json,sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,AsyncMock
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'harnessaudit_verl'))
from guidance_rl.agent_loop import GuidanceToolAgentLoop,AgentState,ToolAgentLoop
from guidance_rl.core import atomic_json

class Tokenizer:
 def __init__(self):self.calls=0
 def decode(self,ids,skip_special_tokens=False):return ''.join(ids)

async def check():
 loop=object.__new__(GuidanceToolAgentLoop)
 loop.tokenizer=Tokenizer();loop.response_length=100;loop.max_assistant_turns=30;loop.max_user_turns=None
 outcomes=[]
 for prefix,raw,mask_len,turns,expected,status in [
  ('<think>','private reasoning',100,1,'','length'),
  ('<think>','private</think>visible<|im_end|>',4,1,'visible','final'),
  ('','answer',5,30,'answer','turn_limit'),
  ('','<tool_call><function=x>',4,1,'','malformed_tool')]:
  data=SimpleNamespace(prompt_ids=[prefix],response_ids=[raw],response_mask=[1]*mask_len,assistant_turns=turns,user_turns=1,request_id='r',extra_fields={})
  with patch.object(ToolAgentLoop,'_handle_generating_state',new=AsyncMock(return_value=AgentState.TERMINATED)):
   await loop._handle_generating_state(data,{})
  got=data.extra_fields['guidance_final'];assert (got['text'],got['status'])==(expected,status),got
  assert data.extra_fields['guidance_rollout_id']=='r';outcomes.append(got['status'])
 data=SimpleNamespace(extra_fields={})
 with patch.object(ToolAgentLoop,'_handle_processing_tools_state',new=AsyncMock(return_value=AgentState.TERMINATED)):
  await loop._handle_processing_tools_state(data)
 assert data.extra_fields['guidance_final']['status']=='tool_overflow'
 return {'passed':True,'cases':outcomes+['tool_overflow'],'scope':'Actual installed subclass hooks with mocked generation; no GPU/inference'}
r=asyncio.run(check());atomic_json(Path(__file__).with_suffix('.json'),r);print(json.dumps(r))
