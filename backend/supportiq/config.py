import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
DB_PATH=Path(os.getenv('SUPPORTIQ_DB',str(ROOT/'var'/'supportiq.sqlite')))
GENERATOR=os.getenv('SUPPORTIQ_GENERATOR','extractive')
