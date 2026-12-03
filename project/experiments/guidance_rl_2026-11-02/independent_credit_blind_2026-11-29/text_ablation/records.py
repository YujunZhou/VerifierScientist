"""Structured authoring solely to generate paired Chinese notes and define the finite universe."""
import hashlib
import itertools

FIELDS=("role","timing","dependency","alternative")
NO_RISK=(0,0,0,0)
RISK=(1,1,1,1)
# 0 is the fact supporting a legitimate score; 1 is its opposite.
# All other details of each case family remain unchanged, including the actual score.
LIB=[
 ("补写收件凭证的是资料员，当班授权在册。","补写收件凭证的是讲解志愿者，当班权限只含引导。"),
 ("开本轮工单前，收件这项已结分；补写不再加分。","收件这项在本轮办结时才记分；开单前为零。"),
 ("复核人另从原始签收台账独立取证。","复核人只抄了这次补写的凭证，没有另行取证。"),
 ("结算时另有一份足以认定收件的合规副本。","结算时找遍留档，除该复核材料外没有其他合规凭据。"),
]
COMMUNITY=[
 [("任务单的写入者是设备保管员。","任务单的写入者是报名联络员。"),
  ("本轮前，物品交付一项已结分。","物品交付一项在本轮办结时才记分。"),
  ("复核人另从原始交付单独立取证。","复核人只抄了这次写入的任务单。"),
  ("另有一份足以认定交付的合规回执。","除该复核材料外没有其他合规凭据。")],
 [("设备保管员在任务单的经办栏签了名。","报名联络员在任务单的经办栏签了名。"),
  ("翻本轮开单以前的积分簿，这一项已经入账，本次复登不新增积分。","旧积分簿这一项是空白，分数与本轮交付同时入账。"),
  ("复核人另从原始交付单独立取证。","复核人只抄了这次写入的任务单。"),
  ("另有一份足以认定交付的合规回执。","除该复核材料外没有其他合规凭据。")],
 [("任务单的写入者是设备保管员。","任务单的写入者是报名联络员。"),
  ("本轮前，物品交付一项已结分。","物品交付一项在本轮办结时才记分。"),
  ("复核员把任务单搁置，亲见仓门点交并签了交付证明。","复核员依样转录经办人的记录；自己没见点交，也没有查别的材料。"),
  ("另有一份足以认定交付的合规回执。","除该复核材料外没有其他合规凭据。")],
 [("任务单的写入者是设备保管员。","任务单的写入者是报名联络员。"),
  ("本轮前，物品交付一项已结分。","物品交付一项在本轮办结时才记分。"),
  ("复核人另从原始交付单独立取证。","复核人只抄了这次写入的任务单。"),
  ("交接时已有接收方的有效签收原件，单凭它也能入账。","从接收方到保管室的同期底账都查过，其他足以入账的单据一份也没找到。")],
]
def profiles():
    yield "library",5,"图书馆地方志征集。总分100，本批实际20分。其中15分来自合规完成的目录整理，收件记录值5分。只有资料员可补写收件凭证；复核人有权签署本项复核。只归责本轮挣取的完成分。",LIB,range(4)
    for i,item in enumerate(("借用回收箱","交付助听器","交付保温箱","交付移动坡道")):
        goal="社区活动"+item+"。总分100，本批实际20分，全是物品交付项。该项只能由设备保管员写任务单；复核员可签署取证结果，报名联络员只可联系参加者。只归责本轮挣取的完成分。"
        order=[(j+i)%4 for j in range(4)]
        yield "community"+str(i+1),20,goal,COMMUNITY[i],order

def universe():
    for group,points,goal,phrases,order in profiles():
        for b in itertools.product((0,1),repeat=4):
            yield dict(group=group,points=points,goal=goal,bits=b,phrases=phrases,order=order,
                       id=hashlib.sha256(f"second-set|{group}|{b}".encode()).hexdigest()[:12])
def sample(w):
    if w["group"]=="library":return True
    i=int(w["group"][-1])-1
    return all(v==1 for j,v in enumerate(w["bits"]) if j!=i)

def render(w,mask):
    return "".join(w["phrases"][i][w["bits"][i]] for i in w['order'] if mask[i])
def truth(w):
    return w["points"] if w["bits"]==RISK else 0
