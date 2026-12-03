"""付费调用的薄封装：用现有的带预算客户端（与 severity_question/extract.py 相同的客户端、同一个共享账本），
另外把本次演练自己的每次调用花费单独记在 data/own_spend.json，到 3.50 美元停止（硬上限 4.00）。"""
import sys, json, time, threading
sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent
EXP = HERE.parent.parent
from guidance_rl.client import OpenAIClient, digest
from guidance_rl.optimize import _call
cfg = json.loads((EXP / 'adaptive28_2026-11-04/training_config_v5.json').read_text())
CHEAP = cfg['optimization']['generator_model']
STRONG = 'gpt-6-sol'
assert CHEAP in cfg['api']['prices'] and STRONG in cfg['api']['prices']
client = OpenAIClient({**cfg['api'], 'max_usd': 246, 'max_calls': 400000})
OWN = HERE / 'data/own_spend.json'
STOP_AT, HARD_CAP = 3.50, 4.00
_lock = threading.Lock()
STAGE = 'update_loop_dryrun_2026-12-02'


def ledger():
    return json.loads(Path(cfg['api']['budget_file']).read_text())['spent']


def own():
    return json.loads(OWN.read_text()) if OWN.exists() else {}


def own_total():
    return sum(v['usd'] for v in own().values())


def call(system, user, schema, *, model, tag, salt='', max_output_tokens=None):
    """返回 (解析结果, 本次花费, 用时秒)。同一请求再次调用走缓存，不重复计费、不重复记账。"""
    salt = f'{STAGE}:{salt}'
    req = client.request_spec(system, user, schema, model=model, salt=salt, max_output_tokens=max_output_tokens)
    key = digest(req); path = client.root / key[:2] / (key + '.json')
    cached = path.exists()
    with _lock:
        if not cached and own_total() >= STOP_AT:
            raise RuntimeError('own budget guard hit')
    t = time.time()
    out = _call(client, system, user, schema, model=model, tag='uld:' + tag, salt=salt, max_output_tokens=max_output_tokens)
    dt = time.time() - t
    usd = json.loads(path.read_text())['usd_upper']
    with _lock:
        o = own()
        if key not in o and not cached:
            o[key] = dict(tag=tag, model=model, usd=usd, seconds=round(dt, 1), time=time.time())
            OWN.write_text(json.dumps(o, indent=1))
    return out, (0.0 if cached else usd), dt
