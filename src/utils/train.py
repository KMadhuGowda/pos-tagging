
import torch, torch.nn as nn
from ..config import DEVICE
loss_fn=nn.CrossEntropyLoss(ignore_index=-100)

def train(model,loader,opt):
    model.train(); tot=0
    for x,y in loader:
        x,y=x.to(DEVICE),y.to(DEVICE)
        opt.zero_grad()
        l=loss_fn(model(x).view(-1,model(x).size(-1)),y.view(-1))
        l.backward(); opt.step()
        tot+=l.item()
    return tot/len(loader)
