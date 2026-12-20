"""Build a fresh, isolated replay bundle from official Task 10 inputs. No inference."""
import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REV = '79246231d1d7463424634ac3629c2dc56ae64de8'
SOURCE = 'NLP2CT/NLPCC-2026-Task10-Science'
GOLD = 'traindev-track-1.jsonl'
IMAGES = 'images.zip'
SCORER = 'official_evaluate.py'
HASHES = {
    GOLD: json.loads((ROOT/'data/sample_manifest.json').read_text('utf8'))['dataset_sha256'],
    IMAGES: '47f8e5f7bdafc529a7e5cfdee435ef689a2bfd5b856094398b5ac48d799b8f7c',
    SCORER: 'fa353abf85620c59b5a6204fb8004b447ebc514dbccace41f35fabff0163c760',
}


def verify(path, name):
    data = path.read_bytes()
    if name == SCORER:
        data = data.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f'Unexpected {path}. Check revision, Git LFS and line endings.')
    return data


def fetch(out, name):
    host = 'media.githubusercontent.com/media' if name == IMAGES else 'raw.githubusercontent.com'
    tail = 'offline_eval/evaluate.py' if name == SCORER else 'data/' + name
    path = out/name
    if not path.exists():
        url = f'https://{host}/{SOURCE}/{REV}/{tail}'
        with urllib.request.urlopen(url, timeout=180) as response:
            data = response.read()
        temp = path.with_suffix('.download')
        temp.write_bytes(data)
        path.write_bytes(verify(temp, name))
        temp.unlink()
    return verify(path, name)


def build(out):
    package = out/'CSC6052_D4_Final_Evaluation_Data.zip'
    with zipfile.ZipFile(package, 'w') as dest:
        for name in HASHES:
            dest.writestr(name, verify(out/name, name))
        dest.writestr('images_sha256.txt', HASHES[IMAGES])
        dest.write(ROOT/'data/protocol.json', 'protocol.json')
        dest.write(ROOT/'data/forecast.json', 'historical_usage.json')
    digest = hashlib.sha256(package.read_bytes()).hexdigest()
    for kind in ['Final_Evaluation']:
        nb = json.loads((ROOT/f'notebooks/CSC6052_D4_{kind}.ipynb').read_text('utf8'))
        output = []
        nb['metadata'] = {'kernelspec': {'name':'python3','display_name':'Python 3'}}
        for i, cell in enumerate(nb['cells']):
            code = ''.join(cell['source'])
            if cell['cell_type'] == 'code':
                cell.update(outputs=[], execution_count=None, metadata={})
                code = code.replace('MyDrive/CSC6052_D4_Final_Study', 'MyDrive/CSC6052_D4_Public_Replay')
                code = '\n'.join(
                    f"PACKAGE_SHA256 = '{digest}'" if line.startswith('PACKAGE_SHA256 =') else line
                    for line in code.splitlines() if 'development_audit' not in line
                ) + '\n'
                if i == 2:
                    code += 'ALLOW_PAID_CALLS = False\n'
                if i == 6:
                    manifest = json.loads((ROOT/'data/sample_manifest.json').read_text('utf8'))
                    code += f'if manifest != {manifest!r}: raise RuntimeError("Evaluation split drift")\n'
                if i == 12:
                    code = 'if not ALLOW_PAID_CALLS: raise RuntimeError("Paid inference disabled")\n' + code
                compile(code, kind, 'exec')
                cell['source'] = code.splitlines(True)
            output.append(cell)
        output[0]['source'] = ['# Public replay · '+kind.replace('_',' ')+'\n',
            'Generated copy. Use an empty MyDrive/CSC6052_D4_Public_Replay folder for a fresh study. ',
            'Only enable ALLOW_PAID_CALLS after checking costs. Do not use the historical recovery notebook on a new run.']
        (out/f'{kind}.ipynb').write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf8')
    print('Upload this bundle only to the generated notebook:', package, digest)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('local'))
    p.add_argument('--download', action='store_true')
    p.add_argument('--full', action='store_true', help='Include figure archive, scorer and notebooks')
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name in HASHES if args.full else [GOLD]:
        if args.download:
            fetch(args.out, name)
        verify(args.out/name, name)
        print('Verified', name)
    if args.full:
        build(args.out)
