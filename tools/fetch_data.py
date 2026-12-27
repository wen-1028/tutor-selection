"""Import the exact MRBench V2 snapshot from upstream or a local file."""
import argparse
from pathlib import Path
from urllib.request import urlopen
from hashlib import sha256

URL = 'https://raw.githubusercontent.com/kaushal0494/UnifyingAITutorEvaluation/main/MRBench/MRBench_V2.json'
SHA = 'a8792225075533d15c23e1c903d0c649f19708ee93f5c3d8267eaa6ab623aac1'
TARGET = Path(__file__).resolve().parents[1] / 'data' / 'MRBench_V2.json'

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', nargs='?', type=Path)
    args = parser.parse_args()
    if TARGET.exists():
        payload = TARGET.read_bytes()
    elif args.source:
        payload = args.source.read_bytes()
    else:
        with urlopen(URL, timeout=45) as response:
            payload = response.read()
    if sha256(payload).hexdigest() != SHA:
        raise SystemExit('Unexpected MRBench version. Check the local file or upstream snapshot.')
    if not TARGET.exists():
        TARGET.write_bytes(payload)
    print('Verified', TARGET.name)
