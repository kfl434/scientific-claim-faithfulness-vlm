"""Offline integration test of the generated notebook, through request assembly only."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from prepare_evaluation_data import ROOT, HASHES, build, verify


def offline(path):
    for name in HASHES:
        verify(path/name, name)
    subprocess.run([sys.executable, ROOT/'scripts/classifier/prepare_features.py',
                    '--data', path], check=True)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        for name in HASHES:
            shutil.copyfile(path/name, tmp/name)
        build(tmp)
        nb = json.loads((tmp/'Final_Evaluation.ipynb').read_text('utf8'))
        shutil.copyfile(tmp/'CSC6052_D4_Final_Evaluation_Data.zip', tmp/'evaluation_data.zip')
        ns = {}
        for i in (2,4,6,8,10):
            code = ''.join(nb['cells'][i]['source'])
            code = code.replace('from google.colab import drive, files', '').replace("drive.mount('/content/drive')", '')
            exec(compile(code, f'input_cell_{i}', 'exec'), ns)
            ns['STATE'] = tmp
        if ns['ALLOW_PAID_CALLS'] or not nb['cells'][12]['source'][0].startswith('if not ALLOW_PAID_CALLS'):
            raise RuntimeError('Inference guard missing')
        cases = json.loads((ROOT/'data/request_checks.json').read_text('utf8'))
        for case in cases:
            obj = ns['make_payload'](case['model'], case['method'], case['index'])
            obj['max_tokens'] = case['output_cap']
            raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',',':')).encode()
            if hashlib.sha256(raw).hexdigest() != case['fingerprint']:
                raise ValueError(f'Unexpected request for {case}')
        print('PASS: fixed sample and',len(cases),'historical request hashes. No inference.')


if __name__ == '__main__':
    offline(Path(sys.argv[1] if len(sys.argv)>1 else 'local'))
