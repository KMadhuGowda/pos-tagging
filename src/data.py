
from collections import Counter
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from .config import PAD_TOKEN, UNK_TOKEN

def load_pos_data(path):
    sents,tags=[],[]; w=[]; t=[]
    for line in open(path,encoding="utf-8"):
        line=line.strip()
        if not line:
            if w: sents.append(w); tags.append(t); w=[]; t=[]
        else:
            a=line.split()
            if len(a)==2: w.append(a[0]); t.append(a[1])
    if w: sents.append(w); tags.append(t)
    return sents,tags

def build_vocab(sents):
    c=Counter(w for s in sents for w in s)
    word2idx={PAD_TOKEN:0,UNK_TOKEN:1}
    for w in c: word2idx.setdefault(w,len(word2idx))
    return word2idx

def build_tag_vocab(tags):
    tag2idx={}
    for seq in tags:
        for t in seq: tag2idx.setdefault(t,len(tag2idx))
    return tag2idx

class POSDataset(Dataset):
    def __init__(self,sents,tags,w2i,t2i):
        self.sents=sents; self.tags=tags; self.w2i=w2i; self.t2i=t2i
    def __len__(self): return len(self.sents)
    def __getitem__(self,i):
        x=[self.w2i.get(w,1) for w in self.sents[i]]
        y=[self.t2i[t] for t in self.tags[i]]
        return torch.tensor(x),torch.tensor(y)

def collate(batch):
    xs,ys=zip(*batch)
    return pad_sequence(xs,batch_first=True),pad_sequence(ys,batch_first=True,padding_value=-100)
