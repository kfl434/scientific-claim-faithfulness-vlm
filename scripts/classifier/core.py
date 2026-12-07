"""Data preparation and scorer for a separate Track 1 classifier experiment."""
import csv, hashlib, json, random
from collections import Counter, defaultdict
from pathlib import Path

LABELS=['Supported','Unsupported Causal Mechanistic','Unsupported Entity','Scope Overgeneralization','Contradiction']
DATA_SHA='530aa8654c9be6fb606575d9ea4f848e849b4cb61a87e453ee74c3abf1c63b72'

def digest(b): return hashlib.sha256(b).hexdigest()
def load_data(data_path, manifest_path):
    raw=Path(data_path).read_bytes()
    if digest(raw)!=DATA_SHA: raise ValueError('Dataset hash mismatch. Stop: indexes might refer to a different file.')
    rows=[json.loads(x) for x in raw.splitlines()]
    manifest=json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    if len(rows)!=3333 or manifest['dataset_sha256']!=DATA_SHA: raise ValueError('Dataset/manifest mismatch')
    natural=manifest['natural_indices']; enriched=manifest['enriched_indices']
    if len(natural)!=150 or len(enriched)!=150 or len(set(natural+enriched))!=300: raise ValueError('Evaluation manifest mismatch')
    return rows,manifest

def imgpaths(row):
    paths=[]
    for e in row['evidence_bundle']:
        p=e.get('img_path')
        if p and p not in paths: paths.append(p)
    return paths

def make_split(rows,manifest,seed=2031):
    """Exclude evaluation/example components, not only individual records, and split by connected images."""
    parent=list(range(len(rows)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[b]=a
    first={}
    for i,row in enumerate(rows):
        for path in imgpaths(row):
            if path in first: union(i,first[path])
            else:first[path]=i
    groups=defaultdict(list)
    for i in range(len(rows)):groups[find(i)].append(i)
    eval_ids=set(manifest['natural_indices']+manifest['enriched_indices'])
    prompt_ids=set(manifest['example_indices'])
    excluded_roots={find(i) for i in eval_ids|prompt_ids}
    candidates=[sorted(v) for k,v in groups.items() if k not in excluded_roots]
    random.Random(seed).shuffle(candidates)
    target=round(sum(map(len,candidates))*0.2)
    validation=[]; training=[]
    for component in candidates:
        (validation if len(validation)<target else training).extend(component)
    def image_set(ids):return {p for i in ids for p in imgpaths(rows[i])}
    assert not (set(training)&set(validation) or set(training)&eval_ids or set(validation)&eval_ids)
    assert not image_set(training)&image_set(validation)
    assert not image_set(training)&image_set(eval_ids)
    assert not image_set(validation)&image_set(eval_ids)
    def distribution(ids):return dict(Counter(x for i in ids for s in rows[i]['sentence_label'] for x in s['types']))
    return {'split_seed':seed,'training':sorted(training),'validation':sorted(validation),
            'evaluation_natural':manifest['natural_indices'],'evaluation_enriched':manifest['enriched_indices'],
            'excluded_examples':sorted(prompt_ids),'excluded_component_records':sum(len(v) for k,v in groups.items() if k in excluded_roots),
            'group_rule':'connected components by exact img_path; exclude components containing evaluation or few-shot examples',
            'counts':{'training_records':len(training),'validation_records':len(validation),'evaluation_records':len(eval_ids)},
            'label_counts':{'training':distribution(training),'validation':distribution(validation)}}

def make_text(row,sentence):
    captions=[]
    for item in row['evidence_bundle']:
        for key in ('image_caption','table_caption'):
            val=item.get(key,[])
            captions += [val] if isinstance(val,str) else list(val)
    return 'Claim: '+sentence+'\nCaptions: '+' '.join(captions)+'\nContext: '+row['claim_text']

def score(rows,predictions):
    true=[];pred=[];correct=[];pems=[]
    if len(rows)!=len(predictions):raise ValueError('Record count mismatch')
    for row,labels in zip(rows,predictions):
        if len(row['sentence_label'])!=len(labels):raise ValueError('Sentence count mismatch')
        local=[]
        for sample,p in zip(row['sentence_label'],labels):
            if p not in LABELS:raise ValueError('Invalid label')
            options=sample['types'];ok=p in options
            local.append(ok);correct.append(ok);true.append(p if ok else options[0]);pred.append(p)
        pems.append(all(local))
    classes={}
    for label in LABELS:
        tp=sum(t==label and p==label for t,p in zip(true,pred));fp=sum(t!=label and p==label for t,p in zip(true,pred));fn=sum(t==label and p!=label for t,p in zip(true,pred))
        prec=tp/(tp+fp) if tp+fp else 0;rec=tp/(tp+fn) if tp+fn else 0
        classes[label]={'tp':tp,'fp':fp,'fn':fn,'precision':prec,'recall':rec,'f1':2*prec*rec/(prec+rec) if prec+rec else 0,'support':true.count(label),'predicted':pred.count(label)}
    return {'macro_f1':sum(x['f1'] for x in classes.values())/5,'pem':sum(pems)/len(pems),'sentence_accuracy':sum(correct)/len(correct),'per_label':classes,'records':len(rows),'sentences':len(true)}
