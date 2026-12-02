"""Train neural baselines with early stopping; distill teacher on TRAIN only."""
import argparse, json, random, time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from ml.data import ROOT, load
from ml.neural import IntentNetwork, vocabulary, encode
from ml.metrics import classification_metrics

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--architecture',choices=['mlp','textcnn','bilstm'],default='textcnn')
    ap.add_argument('--epochs',type=int,default=15)
    ap.add_argument('--distill-from',type=str)
    ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    (texts,labels),(test,testlabels)=load()
    le=LabelEncoder().fit(labels)
    train,val,ytrain,yval=train_test_split(texts,le.transform(labels),test_size=.2,stratify=labels,random_state=args.seed)
    vocab=vocabulary(train)
    xtrain,xval,xtest=[encode(x,vocab) for x in [train,val,test]]
    model=IntentNetwork(len(vocab),len(le.classes_),args.architecture).to(device)
    targets=torch.zeros((len(train),len(le.classes_)))
    if args.distill_from:
        checkpoint=torch.load(args.distill_from,map_location='cpu',weights_only=False)
        if checkpoint['labels']!=le.classes_.tolist(): raise ValueError('Teacher label order mismatch')
        teacher=IntentNetwork(len(checkpoint['vocab']),len(le.classes_),checkpoint['architecture'])
        teacher.load_state_dict(checkpoint['state']);teacher.eval()
        with torch.no_grad():
            tx=encode(train,checkpoint['vocab'])
            targets=torch.cat([teacher(batch).softmax(1) for batch in tx.split(128)])
    loader=DataLoader(TensorDataset(xtrain,torch.tensor(ytrain),targets),batch_size=64,shuffle=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    best=-1.;history=[];patience=0;start=time.perf_counter()
    run_name=args.architecture+('-distilled' if args.distill_from else '')
    checkpoint_path=ROOT/'artifacts'/f'{run_name}.pt'
    for epoch in range(args.epochs):
        model.train();loss_sum=0
        for x,y,teacher_probs in loader:
            x,y=x.to(device),y.to(device);optimizer.zero_grad()
            logits=model(x);loss=nn.functional.cross_entropy(logits,y,label_smoothing=.05)
            if args.distill_from:
                loss=.5*loss+.5*nn.functional.kl_div(logits.log_softmax(1),teacher_probs.to(device),reduction='batchmean')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();loss_sum+=float(loss.detach())
        model.eval()
        with torch.no_grad():pred=torch.cat([model(b.to(device)).argmax(1).cpu() for b in xval.split(128)]).numpy()
        score=classification_metrics(yval,pred)['macro_f1']
        history.append({'epoch':epoch+1,'loss':loss_sum/len(loader),'validation_macro_f1':score})
        print(run_name,history[-1],flush=True)
        if score>best:
            best=score;patience=0
            torch.save({'state':model.cpu().state_dict(),'vocab':vocab,'labels':le.classes_.tolist(),'architecture':args.architecture},checkpoint_path)
            model.to(device)
        else:
            patience+=1
            if patience>=3: break
    model.load_state_dict(torch.load(checkpoint_path,map_location=device,weights_only=False)['state']);model.eval()
    with torch.no_grad():
        predictions=torch.cat([model(b.to(device)).argmax(1).cpu() for b in xtest.split(128)]).numpy()
        timings=[]
        for b in xtest[:100]:
            t=time.perf_counter();model(b[None].to(device));timings.append((time.perf_counter()-t)*1000)
    result={'name':run_name.upper(),'family':'Deep learning','status':'trained','architecture':args.architecture,'representation':'Learned token embeddings','seed':args.seed,'device':str(device),'epochs':len(history),'validation_macro_f1':best,**classification_metrics(le.transform(testlabels),predictions),'latency_p50_ms':float(np.percentile(timings,50)),'latency_p95_ms':float(np.percentile(timings,95)),'training_seconds':time.perf_counter()-start,'parameters':sum(p.numel() for p in model.parameters()),'test_samples':len(test),'history':history,'distillation_teacher':args.distill_from}
    (ROOT/'reports'/f'{run_name}.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='history'},indent=2))
if __name__=='__main__':main()
