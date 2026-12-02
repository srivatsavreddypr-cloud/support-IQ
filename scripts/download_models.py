"""Download optional local models. Approximately 1–2 GB total disk space required."""
from pathlib import Path
from sentence_transformers import SentenceTransformer,CrossEncoder
from transformers import AutoTokenizer,AutoModelForCausalLM
root=Path(__file__).resolve().parents[1]/'artifacts'
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').save(str(root/'retrieval'/'encoder'))
CrossEncoder('cross-encoder/ms-marco-TinyBERT-L-2-v2').save(str(root/'retrieval'/'reranker'))
tokenizer=AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct');tokenizer.save_pretrained(root/'generator')
model=AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct');model.save_pretrained(root/'generator')
print('All optional model weights saved under artifacts/.')
