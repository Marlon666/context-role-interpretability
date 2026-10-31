"""Run the original CPU-only preparation, span-decoder and loss self-checks."""
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
for name in ('prepare_data.py','training_runner.py'):
    subprocess.run([sys.executable,'-X','utf8',str(root/'archive/workspace/research_rams_roles'/name),'--self-check'],check=True)
