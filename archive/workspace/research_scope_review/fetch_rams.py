"""Fetch the author-hosted RAMS release and safely inspect its train/dev data."""
import hashlib
import json
import tarfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEST = ROOT/'sources'/'rams'
URL = 'https://nlp.jhu.edu/rams/RAMS_1.0c.tar.gz'
DEST.mkdir(parents=True,exist_ok=True)
archive = DEST/'RAMS_1.0c.tar.gz'
if not archive.exists():
    with urllib.request.urlopen(URL,timeout=45) as src:
        content = src.read()
    archive.write_bytes(content)
with tarfile.open(archive,'r:gz') as tf:
    members=tf.getmembers()
    for member in members:
        resolved=(DEST/member.name).resolve()
        if not resolved.is_relative_to(DEST.resolve()) or member.issym() or member.islnk():
            raise ValueError('Unsafe archive member: '+member.name)
    # Write only checked regular files/directories; do not restore archive modes
    # or ownership. This also avoids Windows tarfile realpath ACL traversal.
    for member in members:
        target=DEST/member.name
        if member.isdir():
            target.mkdir(parents=True,exist_ok=True)
        elif member.isfile():
            target.parent.mkdir(parents=True,exist_ok=True)
            with tf.extractfile(member) as source:
                target.write_bytes(source.read())
        else:
            raise ValueError('Unsupported archive member: '+member.name)
record={'url':URL,'downloaded_utc':datetime.now(timezone.utc).isoformat(),
        'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
        'bytes':archive.stat().st_size,'members':[m.name for m in members],
        'scope':'Acquisition only. No neural outputs or test performance inspected.'}
(DEST/'download_manifest.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
print(json.dumps(record))
