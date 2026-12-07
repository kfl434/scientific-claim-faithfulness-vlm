"""Only change the original CLIP text feature preparation to encode every token.

The exact original text template and original cached image features are used.
Long token sequences are split into 75-content-token chunks; CLIP BOS/EOS give
each chunk a maximum length of 77. The pooled output of all chunks is averaged.
The classifier model, optimizer, loss, train/validation split, seeds, epoch
count and selection rule are delegated unchanged to the original pipeline.
"""
import csv,hashlib,json,os
from collections import Counter
from pathlib import Path
import torch
from transformers import CLIPModel,CLIPProcessor
from core import LABELS,imgpaths,make_text
import pipeline

VERSION='same_images_full_text_chunks_v1'

def make_chunks(tokenizer,text):
    tokens=tokenizer(text,add_special_tokens=False,truncation=False,verbose=False)['input_ids']
    parts=[tokens[i:i+75] for i in range(0,len(tokens),75)] or [[]]
    if [x for chunk in parts for x in chunk]!=tokens:raise RuntimeError('Text token coverage check failed')
    return tokens,parts

def batch_tensors(tokenizer,parts):
    bos,eos,pad=tokenizer.bos_token_id,tokenizer.eos_token_id,tokenizer.pad_token_id
    if None in (bos,eos,pad):raise ValueError('CLIP tokenizer has incomplete special token IDs')
    sequences=[];masks=[]
    for part in parts:
        if len(part)>75:raise ValueError('Chunk exceeds the CLIP token window')
        seq=[bos]+part+[eos];missing=77-len(seq)
        sequences.append(seq+[pad]*missing);masks.append([1]*len(seq)+[0]*missing)
    return torch.tensor(sequences,dtype=torch.long),torch.tensor(masks,dtype=torch.long)

def features(rows,split,old_feature_path,workdir):
    workdir=Path(workdir);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ids=sorted(set(split['training']+split['validation']+split['evaluation_natural']+split['evaluation_enriched']))
    old=pipeline.load_checkpoint(old_feature_path)
    old_fingerprint=pipeline.feature_key(rows,ids,split)
    if old['fingerprint']!=old_fingerprint:raise RuntimeError('Original image features do not match this study')
    paths={p for i in ids for p in imgpaths(rows[i])}
    if set(old['images'])!=paths:raise RuntimeError('Original image features are incomplete or incompatible')
    fingerprint=hashlib.sha256((old_fingerprint+'|'+VERSION).encode()).hexdigest()
    path=workdir/'text_features_full.pt'
    if path.exists():
        state=pipeline.load_checkpoint(path)
        if state['fingerprint']!=fingerprint:raise RuntimeError('The text feature cache belongs to a different study')
    else:state={'fingerprint':fingerprint,'texts':{},'source_counts':{},'processed_counts':{},'chunk_counts':{}}
    print('Loading the original pinned CLIP checkpoint from Drive on',device,flush=True)
    model=CLIPModel.from_pretrained(pipeline.MODEL,revision=pipeline.REVISION,local_files_only=True).to(device).eval()
    processor=CLIPProcessor.from_pretrained(pipeline.MODEL,revision=pipeline.REVISION,local_files_only=True)
    if model.config.text_config.max_position_embeddings!=77:raise RuntimeError('Unexpected CLIP text limit')
    for param in model.parameters():param.requires_grad=False
    samples=[(i,j,make_text(rows[i],s['sentence'])) for i in ids for j,s in enumerate(rows[i]['sentence_label'])]
    pending=[x for x in samples if pipeline.sample_key(x[0],x[1]) not in state['texts']]
    print('Reused original image features:',len(paths))
    print('Full-text features already saved:',len(samples)-len(pending),'/',len(samples),flush=True)
    for start in range(0,len(pending),16):
        samples_batch=pending[start:start+16];all_parts=[];lengths=[];tokens_each=[]
        for i,j,text in samples_batch:
            tokens,parts=make_chunks(processor.tokenizer,text)
            lengths.append(len(parts));tokens_each.append((len(tokens),sum(map(len,parts))))
            all_parts.extend(parts)
        vectors=[]
        for offset in range(0,len(all_parts),32):
            seq,mask=batch_tensors(processor.tokenizer,all_parts[offset:offset+32])
            with torch.no_grad():vectors.append(model.text_model(input_ids=seq.to(device),attention_mask=mask.to(device)).pooler_output.cpu())
        vectors=torch.cat(vectors);at=0
        for (i,j,_),num,(n_total,n_processed) in zip(samples_batch,lengths,tokens_each):
            key=pipeline.sample_key(i,j)
            state['texts'][key]=vectors[at:at+num].mean(dim=0)
            state['source_counts'][key]=n_total;state['processed_counts'][key]=n_processed;state['chunk_counts'][key]=num;at+=num
        if (start//16)%16==15 or start+len(samples_batch)==len(pending):
            pipeline.atomic_torch(state,path)
            print('Full-text feature cache:',len(state['texts']),'/',len(samples),flush=True)
    expected={pipeline.sample_key(i,j) for i,j,_ in samples}
    if set(state['texts'])!=expected or set(state['source_counts'])!=expected or set(state['processed_counts'])!=expected:
        raise RuntimeError('Text feature cache is incomplete')
    total=sum(state['source_counts'].values());processed=sum(state['processed_counts'].values())
    if total!=processed:raise RuntimeError('Some original text tokens were not processed')
    meta={'version':VERSION,'feature_fingerprint':fingerprint,'input_template':'unchanged original claim + captions + paragraph context',
          'text_sequences':len(samples),'source_text_tokens':total,'processed_text_tokens':processed,'omitted_text_tokens':total-processed,
          'text_chunks':sum(state['chunk_counts'].values()),'tokens_per_chunk':75,
          'text_pooling':'mean of CLIP pooled features for every chunk',
          'image_preprocessing':'unchanged; reuse the original CLIP-processor image features; all record images mean pooled',
          'caveat':'Token coverage is not comprehension; chunk pooling does not allow cross-chunk attention. Original image resizing/cropping is unchanged.'}
    pipeline.atomic_json(meta,workdir/'text_feature_info.json')
    print('Text coverage:',processed,'/',total,'source tokens; omitted:',total-processed,flush=True)
    return model,{'fingerprint':fingerprint,'images':old['images'],'texts':state['texts']}

def run(pretrained,rows,split,cache,workdir,baseline_csv):
    workdir=Path(workdir);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');report=[]
    for seed in pipeline.SEEDS:
        head,history=pipeline.train_one(seed,pretrained,rows,split,cache,workdir)
        for group in ('natural','enriched'):
            ids=split['evaluation_'+group];ds=pipeline.materialize(rows,ids,cache)
            pred=pipeline.predict(head,ds,device)
            metrics,by_id=pipeline.score_predictions(rows,ids,ds,pred)
            counts=dict(Counter(LABELS[i] for i in pred))
            pipeline.atomic_json({'seed':seed,'group':group,'metrics':metrics,'prediction_counts':counts,
                'predictions':{str(k):v for k,v in by_id.items()}},workdir/f'prediction_seed_{seed}_{group}.json')
            report.append({'group':group,'model':f'CLIP full-text seed {seed}','method':'same images; full text chunks',
                           'macro_f1':metrics['macro_f1'],'pem':metrics['pem'],'records':metrics['records']})
            print('Evaluation:',seed,group,'macro-F1',round(metrics['macro_f1'],4),'PEM',round(metrics['pem'],4),'class counts',counts,flush=True)
    with open(baseline_csv,encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['sample_variant']=='with_recovery':report.append({'group':row['group'],'model':row['model'],'method':row['method'],
                'macro_f1':row['sentence_macro_f1'],'pem':row['paragraph_exact_match'],'records':row['record_count']})
    tmp=workdir/'comparison.csv.tmp'
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['group','model','method','macro_f1','pem','records']);writer.writeheader();writer.writerows(report)
    os.replace(tmp,workdir/'comparison.csv')
    pipeline.atomic_json({'version':VERSION,'model':pipeline.MODEL,'revision':pipeline.REVISION,'seeds':list(pipeline.SEEDS),
        'epochs':pipeline.EPOCHS,'batch_size':pipeline.BATCH_SIZE,'learning_rate':pipeline.LR,
        'trainable':'unchanged pretrained text/vision projection matrices and new classification layer; encoders frozen',
        'selection':'unchanged validation macro-F1','loss':'unchanged partial-label likelihood',
        'text':'original text template, full token sequence split into 75-token chunks and mean-pooled',
        'image':'unchanged original cached CLIP image processing, mean-pooled across all images',
        'limits':'All source text tokens processed but chunk averaging does not guarantee comprehension or cross-chunk attention; original image resizing/cropping unchanged.'},workdir/'experiment_config.json')
    print('Completed. Saved new results under:',workdir,flush=True)
