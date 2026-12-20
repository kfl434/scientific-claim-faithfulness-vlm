"""Standalone vector charts for the published comparisons."""
from collections import defaultdict
from html import escape

INK = '#142f47'
GREEN = '#006c68'
GREY = '#91a8b9'


class Chart:
    def __init__(self, title, height):
        self.items = [f'<svg xmlns="http://www.w3.org/2000/svg" width="940" height="{height}" font-family="Arial, sans-serif">',
                      '<rect width="100%" height="100%" fill="white"/>']
        self.text(26, 34, title, 22, 'start')

    def text(self, x, y, value, size=15, anchor='middle', color=INK):
        self.items.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}">{escape(str(value))}</text>')

    def box(self, x, y, w, h, color):
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def save(self, path):
        path.write_text('\n'.join(self.items+['</svg>']), encoding='utf8')


def render(out, table, classes, audit):
    heat = Chart('Sentence Macro-F1   /   A direct    B boundaries    C three-shot    D evidence-first', 326)
    bars = Chart('Qwen3.6   /   F1 by class', 396)
    bars.text(705, 32, 'A direct', 16, color='#536d85')
    bars.text(825, 32, 'C three-shot', 16, color=GREEN)
    vlms = [r for r in table if not r['model'].startswith('CLIP')]
    models = list(dict.fromkeys(r['model'] for r in vlms))
    for i, m in enumerate(models):
        heat.text(18, 144+48*i, m.split('/')[-1], 15, 'start')
    for j, group in enumerate(['natural','enriched']):
        heat.text(380+j*360, 72, group.title(), 17)
        bars.text(235+j*460, 78, group.title(), 17)
        for k,p in enumerate('ABCD'):
            x = 212+j*360+84*k
            heat.text(x+40, 105, p)
            for i,m in enumerate(models):
                value = next(r['macro_f1'] for r in vlms if r['group']==group and r['model']==m and r['method'][0]==p)
                color = '#%02x%02x%02x' % tuple(int(a+(b-a)*value*2) for a,b in zip((238,248,246),(0,78,92)))
                heat.box(x,115+48*i,81,45,color)
                heat.text(x+40,144+48*i,f'{value:.3f}',17,color='white' if value>.27 else INK)
        bars.box(20+j*460, 320, 440, 1, INK)
        for i,name in enumerate(['Supported','Entity','Scope','Causal','Contradiction']):
            x = 64+i*88+j*460
            bars.text(x,347,name,12)
            for p,offset,color in [('A',-19,GREY),('C',19,GREEN)]:
                value = float(next(r['f1'] for r in classes if r['group']==group and 'Qwen3.6' in r['model']
                                   and r['method'][0]==p and name in r['label']))
                h = value*220
                bars.box(x+offset-15,320-h,30,h,color)
                bars.text(x+offset,314-h,f'{value:.3f}',11)
    heat.save(out/'heatmap.svg')
    bars.save(out/'classes.svg')
    scatter = Chart('Reviewer agreement   /   Contradiction hits (of 8) vs. Supported matches (of 47)', 514)
    points = defaultdict(list)
    for row in audit:
        m = row['model'].split('/')[-1].split('-')[0]
        m = {'Qwen3.6':'Q3.6','Qwen3.8':'Q3.8','DeepSeek':'DS','Kimi':'K'}.get(m,m)
        points[int(row['supported_matches']),int(row['contradiction_matches'])].append(m+' '+row['prompt'][0])
    points[47,0].append('Always Supported')
    for y in range(9):
        scatter.box(66,402-y*42,820,1,'#d2dfe4')
        scatter.text(42,407-y*42,y)
    for x in range(36,48):
        scatter.text(86+(x-36)*69,441,x)
    for (x,y),names in points.items():
        px,py=86+(x-36)*69,402-y*42
        scatter.box(px-4,py-4,8,8,GREEN)
        scatter.text(px,py-10,' / '.join(names),11)
    scatter.text(470,483,'Supported matches (of 47)     •     DS DeepSeek   Q Qwen   K Kimi   /   Tied points share a label')
    scatter.save(out/'audit.svg')
