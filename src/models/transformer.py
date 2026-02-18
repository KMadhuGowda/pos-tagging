
import torch.nn as nn
class TransformerTagger(nn.Module):
    def __init__(self,vocab,labels,emb=128):
        super().__init__()
        self.emb=nn.Embedding(vocab,emb,padding_idx=0)
        layer=nn.TransformerEncoderLayer(d_model=emb,nhead=4,batch_first=True)
        self.enc=nn.TransformerEncoder(layer,2)
        self.fc=nn.Linear(emb,labels)
    def forward(self,x):
        return self.fc(self.enc(self.emb(x)))
