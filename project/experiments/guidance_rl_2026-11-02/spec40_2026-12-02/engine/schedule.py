"""Recover pre-generation prompt order from the original stateful sampler, independently of rollout lengths."""
from collections import Counter
import pandas as pd
import torch
from torchdata.stateful_dataloader import StatefulDataLoader
from torchdata.stateful_dataloader.sampler import RandomSampler
from common import CONFIG,ENGINE,PREP,archived_order,publish

def build_order():
    names=[row['task_id'] for row in pd.read_parquet(PREP/'train_all.parquet',columns=['extra_info']).extra_info]
    g=torch.Generator().manual_seed(CONFIG['seed'])
    loader=StatefulDataLoader(names,batch_size=24,num_workers=0,drop_last=True,sampler=RandomSampler(names,generator=g))
    historical=archived_order();schedule=[]
    for _ in range(4):
        for batch in loader:
            step=len(schedule)+1
            if Counter({x:8 for x in batch})!=Counter(historical[step]):
                raise ValueError('original sampled task coverage differs from sampler reconstruction at step '+str(step))
            schedule.append(list(batch))
    assert len(schedule)==28
    return {str(i):v for i,v in enumerate(schedule,1)}
if __name__=='__main__':publish(ENGINE/'prompt_order.json',build_order())
