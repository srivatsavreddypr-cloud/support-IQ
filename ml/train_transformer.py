"""Fine-tune a compact pretrained Transformer, optional LoRA, no Trainer dependency."""
import argparse,json,time,random
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer,AutoModelForSequenceClassification, BertConfig
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from ml.data import ROOT,load
from ml.metrics import classification_metrics

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',default='prajjwal1/bert-tiny');p.add_argument('--epochs',type=int,default=5);p.add_argument('--lora',action='store_true');args=p.parse_args()
    torch.manual_seed(42);random.seed(42);np.random.seed(42);torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    (texts,labels),(test,testlabels)=load();le=LabelEncoder().fit(labels)
    train,val,yt,yv=train_test_split(texts,le.transform(labels),test_size=.2,stratify=labels,random_state=42)
    try:
        tok=AutoTokenizer.from_pretrained(args.model)
    except ValueError:
        from transformers import BertTokenizer
        from huggingface_hub import hf_hub_download
        tok=BertTokenizer(vocab=hf_hub_download(args.model,'vocab.txt'))
    config = BertConfig.from_pretrained(args.model) if args.model=='prajjwal1/bert-tiny' else None
    label_config={'num_labels':len(le.classes_),'id2label':dict(enumerate(le.classes_)),'label2id':{v:i for i,v in enumerate(le.classes_)}}
    if config is not None:
        config.num_labels=len(le.classes_); config.id2label=label_config['id2label']; config.label2id=label_config['label2id']
    model=AutoModelForSequenceClassification.from_pretrained(args.model,**({'config':config} if config else label_config))
    if args.lora:
        from peft import LoraConfig,get_peft_model,TaskType
        model=get_peft_model(model,LoraConfig(task_type=TaskType.SEQ_CLS,r=8,lora_alpha=16,lora_dropout=.1,target_modules=['query','value']))
    model.to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=5e-4 if args.lora else 5e-5,weight_decay=.01)
    def batches(text,lab,shuffle=False):
        rows=list(zip(text,[int(y) for y in lab]))
        def collate(rows):
            out=tok([r[0] for r in rows],padding=True,truncation=True,max_length=96,return_tensors='pt');out['labels']=torch.tensor([r[1] for r in rows]);return out
        return DataLoader(rows,batch_size=32,shuffle=shuffle,collate_fn=collate)
    def predict(text,lab):
        model.eval();pred=[]
        with torch.no_grad():
            for batch in batches(text,lab):pred.extend(model(**{k:v.to(device) for k,v in batch.items()}).logits.argmax(1).cpu().tolist())
        return pred
    best=-1;patience=0;history=[];start=time.perf_counter();out=ROOT/'artifacts'/('transformer-lora' if args.lora else 'transformer')
    for epoch in range(args.epochs):
        model.train();losses=[]
        for batch in batches(train,yt,True):
            optimizer.zero_grad();loss=model(**{k:v.to(device) for k,v in batch.items()}).loss;loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();losses.append(float(loss.detach()))
        score=classification_metrics(yv,predict(val,yv))['macro_f1'];history.append({'epoch':epoch+1,'loss':float(np.mean(losses)),'validation_macro_f1':score});print(history[-1],flush=True)
        if score>best:
            best=score;patience=0;model.save_pretrained(out);tok.save_pretrained(out)
        else:
            patience+=1
            if patience>=5:break
    if args.lora:
        from peft import AutoPeftModelForSequenceClassification
        model=AutoPeftModelForSequenceClassification.from_pretrained(out).to(device)
    else:model=AutoModelForSequenceClassification.from_pretrained(out).to(device)
    pred=predict(test,le.transform(testlabels));timings=[]
    for text in test[:50]:
        begin=time.perf_counter();predict([text],[0]);timings.append((time.perf_counter()-begin)*1000)
    result={'name':'Transformer'+(' LoRA' if args.lora else ''),'family':'Deep learning','status':'trained','representation':args.model,'validation_macro_f1':best,**classification_metrics(le.transform(testlabels),pred),'training_seconds':time.perf_counter()-start,'latency_p50_ms':float(np.percentile(timings,50)),'latency_p95_ms':float(np.percentile(timings,95)),'test_samples':len(test),'history':history,'seed':42,'device':device}
    (ROOT/'reports'/('transformer-lora.json' if args.lora else 'transformer.json')).write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
