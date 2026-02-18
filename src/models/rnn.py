
import torch.nn as nn

class RNNTagger(nn.Module):
    def __init__(self,vocab,labels,emb=128,hid=256,typ="LSTM"):
        super().__init__()
        self.emb=nn.Embedding(vocab,emb,padding_idx=0)
        rnn=nn.LSTM if typ=="LSTM" else nn.GRU
        self.rnn=rnn(emb,hid,batch_first=True,bidirectional=True)
        self.fc=nn.Linear(hid*2,labels)
    def forward(self,x):
        o,_=self.rnn(self.emb(x))
        return self.fc(o)
