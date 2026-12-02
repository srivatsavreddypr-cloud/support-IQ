"""Portable source + trained research checkpoints; excludes downloaded base models."""
from pathlib import Path
import zipfile
root=Path(__file__).resolve().parents[1]
target=root.parent/'SupportIQ-project.zip'
exclude={'.git','.venv','node_modules','__pycache__','.pytest_cache','var','.cache'}
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(root.rglob('*')):
        rel=p.relative_to(root)
        if not p.is_file() or any(part in exclude for part in rel.parts):continue
        if any(rel.as_posix().startswith(prefix) for prefix in ['artifacts/generator/','artifacts/retrieval/','data/banking77/','.openai/']):continue
        if p.name.startswith('.env') and p.name!='.env.example':continue
        z.write(p,'supportiq/'+str(rel))
print(target,round(target.stat().st_size/1024**2,1),'MiB')
