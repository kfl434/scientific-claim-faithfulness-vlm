"""Prepare CLIP features. Default mode only validates the shared source data."""
import argparse
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

import core

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT/'results/classifier'
IMAGE_SHA = '47f8e5f7bdafc529a7e5cfdee435ef689a2bfd5b856094398b5ac48d799b8f7c'


def encode_images(rows, split, ids, paths, archive, target):
    import torch
    import pipeline
    from PIL import Image

    key = pipeline.feature_key(rows, ids, split)
    cache = {'fingerprint':key, 'images':{}}
    if target.exists():
        cache = torch.load(target, map_location='cpu', weights_only=True)
        if cache['fingerprint'] != key:
            raise ValueError('Incompatible image cache')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = pipeline.CLIPModel.from_pretrained(pipeline.MODEL, revision=pipeline.REVISION).to(device).eval()
    processor = pipeline.CLIPProcessor.from_pretrained(pipeline.MODEL, revision=pipeline.REVISION)
    todo = sorted(paths - cache['images'].keys())
    with zipfile.ZipFile(archive) as z, torch.no_grad():
        for k in range(0, len(todo), 16):
            batch = todo[k:k+16]
            images = []
            for p in batch:
                with Image.open(io.BytesIO(z.read(p.removeprefix('images/')))) as image:
                    images.append(image.convert('RGB'))
            pixels = processor(images=images, return_tensors='pt')['pixel_values'].to(device)
            vectors = model.vision_model(pixel_values=pixels).pooler_output.cpu()
            cache['images'].update(zip(batch, vectors, strict=True))
            if k % 256 == 0 or k+16 >= len(todo):
                pipeline.atomic_torch(cache, target)
                print('Cached images:', len(cache['images']), flush=True)


def check_weights(model, cache, rows, split):
    import pipeline
    import torch
    for seed in pipeline.SEEDS:
        path = RESULTS/'weights'/f'best_model_seed_{seed}.pt'
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['seed'] != seed or not saved['fingerprint'].startswith(cache['fingerprint']+'|'):
            raise ValueError(f'Unexpected checkpoint: {path}')
        head = pipeline.Head(model).cpu()
        head.load_state_dict(saved['state_dict'], strict=True)
        for group in ['natural', 'enriched']:
            ids = split['evaluation_'+group]
            ds = pipeline.materialize(rows, ids, cache)
            pred = pipeline.predict(head, ds, 'cpu')
            _, by_id = pipeline.score_predictions(rows, ids, ds, pred)
            ref = json.loads((RESULTS/f'prediction_seed_{seed}_{group}.json').read_text('utf8'))
            if {str(i):labels for i,labels in by_id.items()} != ref['predictions']:
                raise ValueError(f'Predictions differ: {seed} {group}')
            print('Checkpoint predictions match:', seed, group)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, default=Path('local'))
    cli.add_argument('--mode', choices=['validate','features','evaluate','train'], default='validate')
    args = cli.parse_args()
    archive = args.data/'images.zip'
    if hashlib.sha256(archive.read_bytes()).hexdigest() != IMAGE_SHA:
        raise ValueError('Wrong image archive')
    rows, manifest = core.load_data(args.data/'traindev-track-1.jsonl',ROOT/'data/sample_manifest.json')
    split = core.make_split(rows,manifest)
    if split != json.loads((RESULTS/'classifier_split.json').read_text('utf8')):
        raise ValueError('Split mismatch')
    ids = sorted(i for k in ('training','validation','evaluation_natural','evaluation_enriched') for i in split[k])
    paths = {p for i in ids for p in core.imgpaths(rows[i])}
    with zipfile.ZipFile(archive) as z:
        missing = {p.removeprefix('images/') for p in paths} - set(z.namelist())
        if missing or z.testzip():
            raise ValueError('Missing or corrupted images')
    sequences = [core.make_text(rows[i],s['sentence']) for i in ids for s in rows[i]['sentence_label']]
    if len(sequences) != 17102 or not all(sequences):
        raise ValueError('Text coverage mismatch')
    print(len(paths),'images and',len(sequences),'text inputs verified.')
    if args.mode == 'validate':
        return
    base = args.data.resolve()/'clip'
    base.mkdir(parents=True, exist_ok=True)
    os.environ['HF_HOME'] = str(base/'hf_cache')
    image_file = base/'feature_cache.pt'
    encode_images(rows, split, ids, paths, archive, image_file)
    import text_fix
    model, cache = text_fix.features(rows, split, image_file, base)
    info = json.loads((base/'text_feature_info.json').read_text('utf8'))
    ref = json.loads((RESULTS/'text_feature_info.json').read_text('utf8'))
    for key in ('feature_fingerprint','source_text_tokens','processed_text_tokens','text_chunks'):
        if info[key] != ref[key]:
            raise ValueError('Feature metadata mismatch: '+key)
    if args.mode == 'evaluate':
        check_weights(model, cache, rows, split)
    elif args.mode == 'train':
        (base/'training').mkdir(exist_ok=True)
        text_fix.run(model, rows, split, cache, base/'training', ROOT/'results/summary.csv')


if __name__ == '__main__':
    main()
