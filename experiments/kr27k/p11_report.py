"""Render local P11 tables from the result JSON. No remote data necessary."""
from pathlib import Path
import json,numpy as np
folder=Path('results/p11')
def read(name):return json.loads((folder/(name+'.json')).read_text())
names=dict(tree='LambdaRank',dcn='DCNv2',frozen='P7 frozen',old='Old train',align='Aligned',
           route='Lite route',score='Lite route + score',lite='Lite full inputs',hy='HyFormer',
           din='DIN',long='LONGER',hstu='HSTU',one='OneTrans',coarse='Coarse only',blend='50/50 blend')
def name(a):
    if a.endswith('_route'):return names[a[:-6]]+' route'
    return names[a]
def main():
    x=read('summary')
    rows=['# P11 - 27K / top 100 to top 10','',
          'April selection uses three dates and two seeds. May development uses four dates and two seeds. Counts sum across dates and average across seeds. Both recall columns are percentages.','']
    for k in ('tree','dcn'):
        val=x['lock'][k]['valid']
        for a in ('coarse','old'):
            val[a]=np.mean([v[a] for s in [42,2026] for key,v in read('audit_'+str(s)).items()
                           if key.startswith(k) and int(key.split('_')[-1])>=19110],0)
        for a in ('frozen','blend'):val[a]=np.mean([r[a] for r in read('blend')[k]],0)
        rows+=['## '+names[k],'','|Model|Apr R10|Apr N10|May R100|May R10|May N10|Top 1 %|Hits|Entrant hits|Tower hits|R10 wins vs frozen / 8|N10 wins / 8|',
               '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for arm,r in x[k]['arms'].items():
            u,v,w=r['mean']
            t=r['top']
            rows.append(f"|{name(arm)}|{val[arm][1]*100:.5f}|{val[arm][2]:.6f}|{100*u:.5f}|{100*v:.5f}|{w:.6f}|{r['top1']*100:.3f}|{t['total']:g}|{t['outside']:g}|{t['sources'][2]:g}|{r['wins'][1]}|{r['wins'][2]}|")
        rows+=['','|Model|May 1 R10 / N10|May 2|May 3|May 4|Seed 42|Seed 2026|','|---|---:|---:|---:|---:|---:|---:|']
        for arm,r in x[k]['arms'].items():
            rows.append('|'+name(arm)+'|'+''.join(f'{v*100:.5f} / {w:.6f}|' for u,v,w in r['daily']+r['seed']))
        rows.append('')
    rows+=['## Paired contrasts','','95% user-cluster intervals on the same four days, without multiplicity correction.','',
           '|A minus B|R10 pp|R10 interval pp|N10|N10 interval|','|---|---:|---:|---:|---:|']
    for pair,r in x['contrasts'].items():
        (a,b),(c,d)=r['ci']
        v,w=r['mean']
        rows.append(f'|{pair}|{v*100:.5f}|{a*100:.5f} to {b*100:.5f}|{w:.6f}|{c:.6f} to {d:.6f}|')
    (folder/'tables.md').write_text('\n'.join(rows)+'\n',encoding='utf8')

if __name__=='__main__':main()
