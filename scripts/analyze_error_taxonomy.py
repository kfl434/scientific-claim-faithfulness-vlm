import argparse, csv, gzip, hashlib, json
from pathlib import Path
from collections import Counter, defaultdict

REPO = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description='Recompute error analysis without API calls.')
parser.add_argument('--dataset', type=Path, required=True, help='Original Task 10 traindev-track-1.jsonl')
parser.add_argument('--output-dir', type=Path, required=True, help='Output folder for generated tables')
args = parser.parse_args()
OUT = args.output_dir
DATASET = args.dataset
LABELS = ['Supported', 'Unsupported Causal Mechanistic', 'Unsupported Entity', 'Scope Overgeneralization', 'Contradiction']
OUT.mkdir(parents=True, exist_ok=True)

manifest = json.loads((REPO/'data/sample_manifest.json').read_text(encoding='utf8'))
raw = DATASET.read_bytes()
assert hashlib.sha256(raw).hexdigest() == manifest['dataset_sha256']
data = [json.loads(x) for x in raw.splitlines()]
groups = {g: manifest[g+'_indices'] for g in ('natural','enriched')}
with gzip.open(REPO/'results/predictions_4800.csv.gz','rt',encoding='utf-8-sig',newline='') as f:
    source = list(csv.DictReader(f))
preds = defaultdict(dict)
for r in source:
    k=(r['group'],r['model'],r['method']); i=int(r['record_index_0_based'])
    assert i not in preds[k]
    preds[k][i]=json.loads(r['predicted_labels_json'])
assert len(preds)==32 and len(source)==4800
for g in groups:
    for seed in (2026,2027):
        p=REPO/f'results/classifier/prediction_seed_{seed}_{g}.json'
        d=json.loads(p.read_text(encoding='utf8'))
        preds[(g,'CLIP fine-tuned classifier',f'seed_{seed}')]= {int(k):v for k,v in d['predictions'].items()}

result=[]; classes=[]; distributions=[]
for (group,model,method), by_id in preds.items():
    assert set(by_id)==set(groups[group]) and len(by_id)==150
    counts=Counter(); gold_truth=[]; predicted=[]; paragraphs=[]; pred_counts=Counter()
    for idx in groups[group]:
        ss=data[idx]['sentence_label']; ys=by_id[idx]; assert len(ss)==len(ys)
        record_ok=True
        for sent,pred in zip(ss,ys):
            gold=sent['types']; assert gold and set(gold)<=set(LABELS) and pred in LABELS
            match=pred in gold; record_ok &= match
            gold_truth.append(pred if match else gold[0]); predicted.append(pred); pred_counts[pred]+=1
            if set(gold)=={'Supported'}:
                counts['gold_supported_only']+=1
                counts['tn_supported' if pred=='Supported' else 'fp_error_alert']+=1
            elif 'Supported' not in gold:
                counts['gold_unsupported_only']+=1
                if pred=='Supported': counts['fn_missed_error']+=1
                else:
                    counts['tp_error_alert']+=1
                    counts['tp_correct_error_type' if match else 'tp_wrong_error_type']+=1
            else:
                counts['gold_mixed_excluded']+=1
                counts['mixed_label_match' if match else 'mixed_label_mismatch']+=1
        paragraphs.append(record_ok)
    n=len(predicted); pure=counts['gold_supported_only']+counts['gold_unsupported_only']
    assert n==pure+counts['gold_mixed_excluded']
    assert counts['tn_supported']+counts['fp_error_alert']==counts['gold_supported_only']
    assert counts['tp_error_alert']+counts['fn_missed_error']==counts['gold_unsupported_only']
    assert counts['tp_correct_error_type']+counts['tp_wrong_error_type']==counts['tp_error_alert']
    def rate(a,b): return a/b if b else None
    entry=dict(group=group,model=model,method=method,records=len(by_id),sentences=n,
      **{k:counts[k] for k in ['gold_supported_only','gold_unsupported_only','gold_mixed_excluded','tn_supported','fp_error_alert','tp_error_alert','fn_missed_error','tp_correct_error_type','tp_wrong_error_type','mixed_label_match','mixed_label_mismatch']})
    entry.update(fp_rate=rate(counts['fp_error_alert'],counts['gold_supported_only']),
       fn_rate=rate(counts['fn_missed_error'],counts['gold_unsupported_only']),
       error_detection_recall=rate(counts['tp_error_alert'],counts['gold_unsupported_only']),
       error_alert_precision=rate(counts['tp_error_alert'],counts['tp_error_alert']+counts['fp_error_alert']),
       error_type_exact_recall=rate(counts['tp_correct_error_type'],counts['gold_unsupported_only']),
       official_pem=sum(paragraphs)/len(paragraphs))
    f1s=[]
    for label in LABELS:
        tp=sum(t==label and p==label for t,p in zip(gold_truth,predicted))
        fp=sum(t!=label and p==label for t,p in zip(gold_truth,predicted))
        fn=sum(t==label and p!=label for t,p in zip(gold_truth,predicted))
        pr=rate(tp,tp+fp) or 0.; rec=rate(tp,tp+fn) or 0.; f1=rate(2*tp,2*tp+fp+fn) or 0.; f1s.append(f1)
        classes.append(dict(group=group,model=model,method=method,label=label,tp=tp,fp=fp,fn=fn,
          precision=pr,recall=rec,f1=f1,scorer_support=tp+fn,predicted=tp+fp))
        distributions.append(dict(group=group,model=model,method=method,label=label,count=pred_counts[label],sentences=n))
    entry['official_macro_f1']=sum(f1s)/5
    result.append(entry)

stored={(x['group'],x['model'],x['method'],x['label']):x for x in csv.DictReader((REPO/'results/class_metrics.csv').open(encoding='utf-8-sig',newline='')) if x['sample_variant']=='with_recovery'}
for c in classes:
    if c['model']=='CLIP fine-tuned classifier':
        d=json.loads((REPO/f"results/classifier/prediction_{c['method']}_{c['group']}.json").read_text(encoding='utf8'))['metrics']['per_label'][c['label']]
    else: d=stored[(c['group'],c['model'],c['method'],c['label'])]
    for name in ('tp','fp','fn','precision','recall','f1','predicted'):
        assert abs(float(c[name])-float(d[name]))<1e-9,(c,name,d)

def write(name, rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
write('binary_error_summary.csv',result)
write('per_class_official_metrics.csv',classes)
write('prediction_distributions.csv',distributions)
short={'deepseek-ai/DeepSeek-V4.1-Flash':'DeepSeek','Qwen/Qwen3.8-27B':'Qwen3.8',
       'Qwen/Qwen3.6-35B-A3B':'Qwen3.6','Pro/moonshotai/Kimi-K2.6':'Kimi',
       'CLIP fine-tuned classifier':'CLIP'}
cnlabels=['支持','因果机制','实体','范围扩大','直接矛盾']
doc=['# CSC6052 D4：逐类表现、误报和漏报完整统计','',
'## 范围与定义','',
'使用 300 条记录（自然组 150 条、775 句；异常富集组 150 条、860 句）的 4,800 个 VLM 组合，包含 13 个恢复组合；另包含 CLIP 分类器种子 2026 和 2027 各自的预测。分类器与 VLM 共用评估记录，但训练与输入处理不同。',
'',
'逐类指标按原实验评分器的多可接受标签归一化：预测在金标集合中时，以预测标签为该句计算金标；否则使用金标列表中的第一个标签。该规则下各条件的逐类支持数可能变化。无预测或无金标导致分母为 0 时，按原评分器将对应 precision、recall、F1 记为 0；不应将未定义精确率误解为有预测且全部错误。',
'',
'误报/漏报是另行定义的二元检测任务，金标集合仅为 Supported 的句子为负类；不含 Supported 的句子为正类；同时含 Supported 和其他标签的句子视为不确定并排除。本次样本两组均无该类混合标签。误报 FP：负类预测其他类别；漏报 FN：正类预测 Supported；检测 TP：正类预测任一非 Supported 类别。检测 TP 再分成“类别命中”（预测属于金标集合）和“类别分错”。二元率的分母固定，不等同于官方逐类混淆矩阵。','',
'## 分组一：自然组','',
'分母：733 个仅 Supported 句子、42 个仅非 Supported 句子；无混合句子。','',
]
for group in ('natural','enriched'):
    if group=='enriched': doc += ['## 分组二：异常富集组','','分母：708 个仅 Supported 句子、152 个仅非 Supported 句子；无混合句子。','']
    doc += ['### 五类别 F1','', '| 模型 | 方法 | Supported | Causal | Entity | Scope | Contradiction | Macro-F1 |','|---|---|---:|---:|---:|---:|---:|---:|']
    for e in [x for x in result if x['group']==group]:
        cs=[next(c for c in classes if all(c[k]==e[k] for k in ('group','model','method')) and c['label']==l) for l in LABELS]
        doc.append('| '+short[e['model']]+' | '+e['method']+' | '+' | '.join(f"{c['f1']:.3f}" for c in cs)+f" | {e['official_macro_f1']:.3f} |")
    doc += ['', '### 错误检测：误报、漏报与类别判断','',
            '误报率以仅 Supported 的句子为分母；漏报率以仅非 Supported 的句子为分母。“检出后类别命中”和“检出但类别分错”的和等于检测 TP。','',
            '| 模型 | 方法 | 误报 FP | 误报率 | 漏报 FN | 漏报率 | 检出后类别命中 | 检出但类别分错 |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for e in [x for x in result if x['group']==group]:
        doc.append(f"| {short[e['model']]} | {e['method']} | {e['fp_error_alert']}/{e['gold_supported_only']} | {e['fp_rate']:.1%} | {e['fn_missed_error']}/{e['gold_unsupported_only']} | {e['fn_rate']:.1%} | {e['tp_correct_error_type']} | {e['tp_wrong_error_type']} |")
    doc += ['']
doc += ['## 主要观察','',
'1. **少样本提示存在误报与漏报权衡。** Qwen3.6 的 A→C：自然组误报 280→116、漏报 18→21；富集组误报 335→133、漏报 38→72。富集组能标记为错误的句子由 114 减少到 80，错误类别正确命中由 79 减少到 68。这是同一批句子的描述性结果，不证明变化的唯一原因。',
'2. **同一提示对不同模型的影响不同。** DeepSeek 富集组 A→C 误报 318→138，但漏报 58→96；Kimi 富集组 A→C 误报 211→188，漏报 36→28。同一种方法不产生统一方向的变化。',
'3. **更积极报错也可能带来大量误报。** Qwen3.8 + A 在富集组漏报 8/152，但误报 556/708；Kimi + D 在富集组漏报 12/152、误报 409/708。低漏报不能单独解读为最佳分类器。',
'4. **检出错误与分对错误类别不同。** Qwen3.8 + A 在富集组检出 144/152 个仅非 Supported 句子，其中 90 个标签命中、54 个错误类型分错；不应把所有报警算作分类完全正确。',
'5. **分类器不是零误报就可靠。** 两个 CLIP 种子均全预测 Supported：两组误报分别为 0/733、0/708，漏报分别为 42/42、152/152；它没有检出任何仅非 Supported 句子。',
'6. **总体最优仍有盲区。** Qwen3.6 + C 两组 Scope F1 均为 0；自然组该类预测 0 次，富集组预测 1 次但未命中。少数类别支持数有限，不能据此估计所有论文上的表现。',
'',
'## 文件与验证','',
'- `binary_error_summary.csv`：36 个分组与实验条件的二元误报、漏报、检出和错误类别命中等完整计数和比率。',
'- `per_class_official_metrics.csv`：180 行逐类 TP、FP、FN、precision、recall、F1、支持数与预测数；逐类 FP/FN 采用官方归一化，与二元误报漏报是不同口径。',
'- `prediction_distributions.csv`：各条件五类预测数量。',
'- `scripts/analyze_error_taxonomy.py`：本次独立统计代码，需要仓库结果、原始任务数据及 manifest，运行时不调用 API。',
'',
'原始数据 SHA-256 已与 manifest 比对；4,800 条 VLM 记录、四份 CLIP 预测、36 个条件以及 180 行逐类指标已经与已有结果逐项核对。两个 CLIP 种子分别记录，不能当成 4,800 个 VLM 组合中的重复。该结果是对已有样本的描述；模型服务版本、测试集历史和恢复方法的限制见原项目文档。']
(OUT/'分析报告.md').write_text('\n'.join(doc)+'\n',encoding='utf8')
print('Checked source dataset hash, 4800 VLM record predictions, four classifier files, 36 conditions, 180 class rows.')
for g in groups:
 print('\n',g)
 for x in result:
  if x['group']==g:
   print(x['model'].split('/')[-1],x['method'],'F1',round(x['official_macro_f1'],3),'FP',x['fp_error_alert'],'/',x['gold_supported_only'],'FN',x['fn_missed_error'],'/',x['gold_unsupported_only'],'correct_type',x['tp_correct_error_type'],'wrong_type',x['tp_wrong_error_type'],'mixed',x['gold_mixed_excluded'])
