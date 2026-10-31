"""Download the author-hosted RAMS release into ignored local assets; verify its checksum."""
import hashlib
import json
from pathlib import Path
import tarfile
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
URL='https://nlp.jhu.edu/rams/RAMS_1.0c.tar.gz'
EXPECTED='cbcbec6759d520afe565d065c8086925120a42609bd0ad8ed79f49f0ccd68b54'

def main():
    dest=ROOT/'.assets/rams'
    dest.mkdir(parents=True,exist_ok=True)
    archive=dest/'RAMS_1.0c.tar.gz'
    if not archive.exists():
        with urllib.request.urlopen(URL,timeout=60) as response:
            data=response.read()
        if hashlib.sha256(data).hexdigest()!=EXPECTED:
            raise RuntimeError('Upstream release checksum differs; review the version before using it.')
        archive.write_bytes(data)
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=EXPECTED:
        raise RuntimeError('Existing archive checksum differs.')
    with tarfile.open(archive,'r:gz') as tf:
        members=tf.getmembers()
        for item in members:
            target=(dest/item.name).resolve()
            if not target.is_relative_to(dest.resolve()) or item.issym() or item.islnk() or not (item.isdir() or item.isfile()):
                raise RuntimeError('Unsafe archive member: '+item.name)
        for item in members:
            target=dest/item.name
            if item.isdir():
                target.mkdir(parents=True,exist_ok=True)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                with tf.extractfile(item) as stream:
                    data=stream.read()
                if target.exists() and target.read_bytes()!=data:
                    raise RuntimeError('Refusing to overwrite changed local dataset file: '+item.name)
                target.write_bytes(data)
    print(json.dumps({'dataset_directory':str(dest/'RAMS_1.0c'),'sha256':EXPECTED,'url':URL}))

if __name__=='__main__':
    main()
