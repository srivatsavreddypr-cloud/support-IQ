"""Small, inspectable PyTorch sequence models; padding-aware attention."""
import re
from collections import Counter
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

def tokenize(text): return re.findall(r"[a-z0-9']+", text.lower())

def vocabulary(texts, limit=12000):
    counts = Counter(t for text in texts for t in tokenize(text))
    return {'<pad>':0, '<unk>':1, **{word:i+2 for i,(word,_) in enumerate(counts.most_common(limit-2))}}

def encode(texts, vocab, length=64):
    values=[]
    for text in texts:
        ids=[vocab.get(t,1) for t in tokenize(text)[:length]] or [1]
        values.append(ids+[0]*(length-len(ids)))
    return torch.tensor(values,dtype=torch.long)

class IntentNetwork(nn.Module):
    def __init__(self, vocab_size, classes, architecture='textcnn', dim=96):
        super().__init__()
        self.architecture=architecture
        self.embedding=nn.Embedding(vocab_size,dim,padding_idx=0)
        self.dropout=nn.Dropout(.25)
        if architecture=='textcnn':
            self.convs=nn.ModuleList([nn.Conv1d(dim,96,k,padding=k//2) for k in [3,5,7]])
            width=288
        elif architecture=='bilstm':
            self.rnn=nn.LSTM(dim,96,batch_first=True,bidirectional=True)
            self.attention=nn.Linear(192,1)
            width=192
        elif architecture=='mlp':
            width=dim
        else: raise ValueError(architecture)
        self.head=nn.Sequential(nn.Linear(width,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,classes))
    def forward(self, x):
        mask=x.ne(0)
        emb=self.dropout(self.embedding(x))
        if self.architecture=='textcnn':
            hidden=torch.cat([torch.relu(conv(emb.transpose(1,2))).masked_fill(~mask[:,None,:],-1e4).amax(dim=2) for conv in self.convs],dim=1)
        elif self.architecture=='bilstm':
            packed=pack_padded_sequence(emb,mask.sum(1).cpu(),batch_first=True,enforce_sorted=False)
            packed,_=self.rnn(packed)
            seq,_=pad_packed_sequence(packed,batch_first=True,total_length=x.shape[1])
            weights=self.attention(seq).squeeze(-1).masked_fill(~mask,-1e4).softmax(1)
            hidden=(seq*weights[:,:,None]).sum(1)
        else:
            hidden=(emb*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp(min=1)
        return self.head(hidden)
