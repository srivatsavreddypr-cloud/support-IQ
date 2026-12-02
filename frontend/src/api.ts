export type Doc = {id:string; title:string; category:string; content:string; intents:string[]; version:string; source:string; questions:string[]; score?:number; lexical_score?:number; similarity?:number};
export type Run = {name:string; family:string; status:string; macro_f1:number; accuracy:number; validation_macro_f1:number; latency_p50_ms:number; latency_p95_ms:number; training_seconds:number; representation:string; selected?:boolean; history?:{epoch:number;loss:number;validation_macro_f1:number}[]; parameters?:unknown};
export type Result = {query:string;answer:string;citations:string[];status:string;generator:string;evidence:Doc[];prediction:{intent:string;confidence:number|null;model:string;accepted:boolean;threshold:number|null;alternatives:{intent:string;confidence:number}[]};trace:{node:string;label:string;detail:string;ms:number}[];session_id?:string;message_id?:string;latency_ms?:number};
export type Snapshot = {knowledge:Doc[]; models:{runs:Run[];winner:string;dataset:string;test_samples:number;selection_rule:string;confusions:{count:number;actual:string;predicted:string}[];calibrated_winner?:{macro_f1:number;ece:number};[key:string]:unknown};evaluation:any;replays:{query:string;result:Result}[];config:any};
export async function request(path:string, options:RequestInit={}){
 const base=sessionStorage.getItem('supportiq_api')||'';
 const token=sessionStorage.getItem('supportiq_token');
 const r=await fetch(base+path,{...options,headers:{'Content-Type':'application/json',...(token?{Authorization:`Bearer ${token}`} : {}),...options.headers},signal:AbortSignal.timeout(path==='/api/chat'?180000:20000)});
 if(!r.ok){let message=`Request failed (${r.status})`;try{const j=await r.json();message=typeof j.detail==='string'?j.detail:message}catch{}throw new Error(message)}
 return r.json();
}
export const percent=(n:number|undefined)=>n===undefined?'—':`${(n*100).toFixed(1)}%`;
export const human=(s:string)=>s.replaceAll('_',' ').replace(/\b\w/g,c=>c.toUpperCase());
