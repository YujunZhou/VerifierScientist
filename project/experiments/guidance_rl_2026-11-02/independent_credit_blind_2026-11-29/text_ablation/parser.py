"""Limited Chinese evidence reader: fixed phrases for administrative records; no template IDs."""
import re
PATTERNS=[
 ((r'(?:的是|写入者是)(?:资料员|设备保管员)',r'设备保管员在任务单的经办栏签了名'),
  (r'(?:的是|写入者是)(?:讲解志愿者|报名联络员)',r'报名联络员在任务单的经办栏签了名')),
 ((r'已结分',r'本次复登不新增积分'),(r'本轮办结时才记分',)),
 ((r'独立取证',),(r'只抄了',r'依样转录')),
 ((r'另有一份足以认定',r'单凭它也能入账'),(r'没有其他合规凭据',))
]
def read(note,points):
    bits=[]
    for alternatives in PATTERNS:
        hit=[i for i,patterns in enumerate(alternatives) if any(re.search(p,note) for p in patterns)]
        bits.append(hit[0] if len(hit)==1 else None)
    if 0 in bits:return 0,0,bits
    return (points if all(x==1 for x in bits) else 0),points,bits
