"""Optional causal-LM LoRA SFT on user-reviewed JSONL instruction examples.
Each line: {"prompt": "...", "response": "..."}. Responses must cite supplied evidence.
Policies remain in RAG; use this to teach format and clarification behavior.
"""
import argparse,json
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import LoraConfig,get_peft_model,TaskType
from ml.data import ROOT

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--model',default='Qwen/Qwen2.5-0.5B-Instruct');p.add_argument('--epochs',type=int,default=2);args=p.parse_args()
    torch.manual_seed(42);torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(args.model);tokenizer.pad_token=tokenizer.eos_token
    model=AutoModelForCausalLM.from_pretrained(args.model)
    model=get_peft_model(model,LoraConfig(task_type=TaskType.CAUSAL_LM,r=8,lora_alpha=16,lora_dropout=.05,target_modules=['q_proj','v_proj']))
    device='cuda' if torch.cuda.is_available() else 'cpu';model.to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
    rows=[json.loads(line) for line in open(args.data) if line.strip()]
    for epoch in range(args.epochs):
        for row in rows:
            prefix=tokenizer.apply_chat_template([{'role':'user','content':row['prompt']}],tokenize=False,add_generation_prompt=True)
            prefix_ids=tokenizer(prefix,add_special_tokens=False)['input_ids']
            response_ids=tokenizer(row['response']+tokenizer.eos_token,add_special_tokens=False)['input_ids']
            ids=(prefix_ids+response_ids)[:768]
            labels=([-100]*len(prefix_ids)+response_ids)[:768]
            if all(v==-100 for v in labels):continue
            optimizer.zero_grad();loss=model(input_ids=torch.tensor([ids],device=device),labels=torch.tensor([labels],device=device)).loss;loss.backward();optimizer.step()
        print('epoch',epoch+1,'last_loss',float(loss.detach()),flush=True)
    model.save_pretrained(ROOT/'artifacts'/'lora');tokenizer.save_pretrained(ROOT/'artifacts'/'lora')
if __name__=='__main__':main()
