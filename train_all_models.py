
from src.config import set_seed,DEVICE
from src.data import load_pos_data,build_vocab,build_tag_vocab,POSDataset,collate
from src.models.rnn import RNNTagger
from src.models.transformer import TransformerTagger
from src.utils.train import train
from torch.utils.data import DataLoader
import torch

set_seed()
sents,tags=load_pos_data("data/assignment3-pos-dataset.txt")
w2i=build_vocab(sents); t2i=build_tag_vocab(tags)

ds=POSDataset(sents,tags,w2i,t2i)
loader=DataLoader(ds,batch_size=32,shuffle=True,collate_fn=collate)

models={
"BiLSTM":RNNTagger(len(w2i),len(t2i),"LSTM"),
"BiGRU":RNNTagger(len(w2i),len(t2i),"GRU"),
"Transformer":TransformerTagger(len(w2i),len(t2i))
}

for name,m in models.items():
    m.to(DEVICE)
    opt=torch.optim.Adam(m.parameters(),lr=1e-3)
    for e in range(2):
        print(name,"epoch",e+1,"loss",train(m,loader,opt))
