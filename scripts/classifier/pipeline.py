"""A small multimodal classification baseline; called by the Colab notebook.

CLIP's pretrained text and image encoders are frozen. Their pretrained projection
matrices and the new classifier are fine-tuned. This is not full-model tuning.
Image and text encoder features are cached, checkpointed, and reused.
"""
import os, io, json, math, random, time, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from core import LABELS, imgpaths, make_text, score

MODEL='openai/clip-vit-base-patch32'
REVISION='3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
SEEDS=(2026,2027)
EPOCHS=5
BATCH_SIZE=64
LR=0.0001

def atomic_torch(obj,path):
    path=Path(path);tmp=path.with_name(path.name+'.tmp');torch.save(obj,tmp);os.replace(tmp,path)
def atomic_json(obj,path):
    path=Path(path);tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,path)
def load_checkpoint(path, device='cpu'):
    # Only load checkpoints created by this notebook in its own trusted Drive folder.
    return torch.load(path,map_location=device,weights_only=False)
def feature_key(rows,ids,split):
    payload=json.dumps({'model':MODEL,'revision':REVISION,'record_ids':ids,'data_sha':'530aa8654c9be6fb606575d9ea4f848e849b4cb61a87e453ee74c3abf1c63b72','text_template':'claim_captions_context_v1','split':split['split_seed']},sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()
def sample_key(i,j): return str(i)+':'+str(j)

def extract_features(rows,split,image_zip,workdir):
    import zipfile
    workdir=Path(workdir); workdir.mkdir(parents=True,exist_ok=True)
    ids=sorted(set(split['training']+split['validation']+split['evaluation_natural']+split['evaluation_enriched']))
    key=feature_key(rows,ids,split); file=workdir/'feature_cache.pt'
    if file.exists():
        cache=load_checkpoint(file)
        if cache['fingerprint']!=key:raise RuntimeError('Feature cache belongs to another configuration. Choose a new work directory.')
    else:cache={'fingerprint':key,'images':{},'texts':{},'truncated':{}}
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Loading CLIP on',device,'(downloads once; cache is on Google Drive).',flush=True)
    model=CLIPModel.from_pretrained(MODEL,revision=REVISION).to(device).eval()
    processor=CLIPProcessor.from_pretrained(MODEL,revision=REVISION)
    for p in model.parameters():p.requires_grad=False
    unique=sorted({p for i in ids for p in imgpaths(rows[i])})
    pending=[p for p in unique if p not in cache['images']]
    print('Images already cached:',len(unique)-len(pending),'/',len(unique),flush=True)
    with zipfile.ZipFile(image_zip) as archive:
        names=set(archive.namelist())
        for start in range(0,len(pending),16):
            batch=pending[start:start+16];images=[]
            for path in batch:
                name=path.removeprefix('images/')
                if name not in names:raise FileNotFoundError('Missing evidence image: '+name)
                with archive.open(name) as source:
                    with Image.open(io.BytesIO(source.read())) as im:images.append(im.convert('RGB'))
            pixels=processor(images=images,return_tensors='pt')['pixel_values'].to(device)
            with torch.no_grad(): features=model.vision_model(pixel_values=pixels).pooler_output.cpu()
            for path,feature in zip(batch,features):cache['images'][path]=feature
            if (start//16)%16==15 or start+len(batch)==len(pending):
                atomic_torch(cache,file);print('Image cache:',len(cache['images']),'/',len(unique),flush=True)
    samples=[(i,j,make_text(rows[i],s['sentence'])) for i in ids for j,s in enumerate(rows[i]['sentence_label'])]
    pending=[x for x in samples if sample_key(x[0],x[1]) not in cache['texts']]
    print('Sentences already cached:',len(samples)-len(pending),'/',len(samples),flush=True)
    for start in range(0,len(pending),32):
        batch=pending[start:start+32];texts=[x[2] for x in batch]
        untruncated=processor.tokenizer(texts,add_special_tokens=True,truncation=False)['input_ids']
        tokens=processor.tokenizer(texts,padding='max_length',max_length=77,truncation=True,return_tensors='pt')
        with torch.no_grad(): features=model.text_model(input_ids=tokens['input_ids'].to(device),attention_mask=tokens['attention_mask'].to(device)).pooler_output.cpu()
        for (i,j,_),feature,original in zip(batch,features,untruncated):
            k=sample_key(i,j);cache['texts'][k]=feature;cache['truncated'][k]=len(original)>77
        if (start//32)%16==15 or start+len(batch)==len(pending):
            atomic_torch(cache,file);print('Text cache:',len(cache['texts']),'/',len(samples),flush=True)
    meta={'fingerprint':key,'images':len(unique),'sentences':len(samples),'text_truncated':sum(cache['truncated'].values()),'text_limit_tokens':77,
          'image_preprocessing':'CLIP default processor; all images encoded and mean-pooled','model':MODEL,'model_revision':REVISION}
    atomic_json(meta,workdir/'feature_cache_info.json')
    print('Feature cache complete:',meta,flush=True)
    return model,cache

class Head(nn.Module):
    def __init__(self,pretrained):
        super().__init__()
        self.text_projection=nn.Linear(pretrained.text_projection.in_features,pretrained.text_projection.out_features,bias=False)
        self.visual_projection=nn.Linear(pretrained.visual_projection.in_features,pretrained.visual_projection.out_features,bias=False)
        self.text_projection.load_state_dict(pretrained.text_projection.state_dict())
        self.visual_projection.load_state_dict(pretrained.visual_projection.state_dict())
        self.classifier=nn.Linear(2*pretrained.text_projection.out_features,5)
    def forward(self,text,image):
        t=F.normalize(self.text_projection(text),dim=-1);v=F.normalize(self.visual_projection(image),dim=-1)
        return self.classifier(torch.cat((t,v),dim=-1))

def materialize(rows,ids,cache):
    text=[];image=[];masks=[];keys=[]
    for i in ids:
        paths=imgpaths(rows[i])
        if not paths:raise ValueError('Record has no image: '+str(i))
        visual=torch.stack([cache['images'][p] for p in paths]).mean(dim=0)
        for j,item in enumerate(rows[i]['sentence_label']):
            text.append(cache['texts'][sample_key(i,j)]);image.append(visual)
            opts=item['types']
            if not opts or any(x not in LABELS for x in opts):raise ValueError('Invalid gold labels')
            masks.append([label in opts for label in LABELS]);keys.append((i,j))
    return {'text':torch.stack(text),'image':torch.stack(image),'mask':torch.tensor(masks,dtype=torch.bool),'keys':keys}

def predict(head,ds,device):
    head.eval();out=[]
    with torch.no_grad():
        for start in range(0,len(ds['keys']),256):
            logits=head(ds['text'][start:start+256].to(device),ds['image'][start:start+256].to(device))
            out.extend(logits.argmax(dim=-1).cpu().tolist())
    return out
def score_predictions(rows,ids,ds,pred):
    by_id={i:[None]*len(rows[i]['sentence_label']) for i in ids}
    for (i,j),label in zip(ds['keys'],pred):by_id[i][j]=LABELS[label]
    if any(x is None for vals in by_id.values() for x in vals):raise ValueError('Missing prediction')
    return score([rows[i] for i in ids],[by_id[i] for i in ids]),by_id

def train_one(seed,pretrained,rows,split,cache,workdir):
    workdir=Path(workdir);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    head=Head(pretrained).to(device);opt=torch.optim.AdamW(head.parameters(),lr=LR)
    train=materialize(rows,split['training'],cache);val=materialize(rows,split['validation'],cache)
    path=workdir/f'checkpoint_seed_{seed}.pt';history=[];best=-1.0;best_state=None;start_epoch=0
    fingerprint=cache['fingerprint']+f'|{seed}|{EPOCHS}|{BATCH_SIZE}|{LR}|projection_partial_v1'
    if path.exists():
        saved=load_checkpoint(path,device)
        if saved['fingerprint']!=fingerprint:raise RuntimeError('Training configuration changed; use a new work directory')
        head.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);start_epoch=saved['epoch'];history=saved['history'];best=saved['best'];best_state=saved['best_state']
        torch.set_rng_state(saved['torch_rng'].cpu())
        if torch.cuda.is_available() and saved.get('cuda_rng') is not None:torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
        print('Seed',seed,'resuming after epoch',start_epoch,flush=True)
    for epoch in range(start_epoch,EPOCHS):
        head.train();order=torch.randperm(len(train['keys']));total=0
        for offset in range(0,len(order),BATCH_SIZE):
            ix=order[offset:offset+BATCH_SIZE];logits=head(train['text'][ix].to(device),train['image'][ix].to(device));mask=train['mask'][ix].to(device)
            # Partial-label likelihood accepts any of a sentence's gold options.
            logprobs=F.log_softmax(logits,dim=-1);loss=-torch.logsumexp(logprobs.masked_fill(~mask,float('-inf')),dim=-1).mean()
            opt.zero_grad();loss.backward();opt.step();total+=float(loss.item())*len(ix)
        val_score,_=score_predictions(rows,split['validation'],val,predict(head,val,device));entry={'epoch':epoch+1,'train_loss':total/len(order),'validation_macro_f1':val_score['macro_f1'],'validation_pem':val_score['pem']};history.append(entry)
        if val_score['macro_f1']>best:
            best=val_score['macro_f1'];best_state={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
        atomic_torch({'fingerprint':fingerprint,'epoch':epoch+1,'model':head.state_dict(),'optimizer':opt.state_dict(),'history':history,'best':best,'best_state':best_state,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},path)
        atomic_json(history,workdir/f'training_log_seed_{seed}.json');print('Seed',seed,entry,flush=True)
    head.load_state_dict(best_state);head.to(device)
    atomic_torch({'seed':seed,'state_dict':best_state,'fingerprint':fingerprint,'selected_by':'validation macro-F1','history':history},workdir/f'best_model_seed_{seed}.pt')
    return head,history

def evaluate_all(pretrained,rows,split,cache,workdir,baseline_csv):
    import csv
    workdir=Path(workdir);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');report=[]
    for seed in SEEDS:
        model,history=train_one(seed,pretrained,rows,split,cache,workdir)
        for group in ('natural','enriched'):
            ids=split['evaluation_'+group];ds=materialize(rows,ids,cache)
            metrics,pred=score_predictions(rows,ids,ds,predict(model,ds,device))
            out={'seed':seed,'group':group,'metrics':metrics,'predictions':{str(k):v for k,v in pred.items()}}
            atomic_json(out,workdir/f'prediction_seed_{seed}_{group}.json')
            report.append({'group':group,'model':f'CLIP projection classifier seed {seed}','method':'image+claim+captions','macro_f1':metrics['macro_f1'],'pem':metrics['pem'],'records':metrics['records'],'sentences':metrics['sentences']})
            print('Evaluation',seed,group,'macro-F1',round(metrics['macro_f1'],4),'PEM',round(metrics['pem'],4),flush=True)
    with open(baseline_csv,encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['sample_variant']=='with_recovery':report.append({'group':row['group'],'model':row['model'],'method':row['method'],'macro_f1':row['sentence_macro_f1'],'pem':row['paragraph_exact_match'],'records':row['record_count'],'sentences':''})
    tmp=workdir/'comparison.csv.tmp'
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['group','model','method','macro_f1','pem','records','sentences']);writer.writeheader();writer.writerows(report)
    os.replace(tmp,workdir/'comparison.csv')
    atomic_json({'model':MODEL,'revision':REVISION,'trainable':'pretrained text/vision projection matrices + new classification layer; encoders frozen','seeds':list(SEEDS),'epochs':EPOCHS,'learning_rate':LR,'batch_size':BATCH_SIZE,'selection':'validation macro-F1','label_loss':'negative log probability of any acceptable label','input':'target claim then captions then paragraph; CLIP text limit 77 tokens; all evidence images mean pooled','limits':'CLIP image processor resizes/crops; can lose chart text; use feature_cache_info.json for truncation'},workdir/'experiment_config.json')
    print('Saved comparison and prediction files to',workdir,flush=True)
