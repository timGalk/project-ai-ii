# ruff: noqa
# Archived scratch script from the R5 split work (26 Nov 2026). Run from the repo root.
# Intermediates live in $R5_DIR (default data/interim/r5/, git-ignored); match.py writes presence.csv there,
# and the LEIE reinstatement CSVs go in $R5_DIR/dl/.
import os
R5 = os.environ.get('R5_DIR', 'data/interim/r5')
os.makedirs(R5, exist_ok=True)
import sys, glob, json, urllib.request, urllib.parse, pandas as pd
from concurrent.futures import ThreadPoolExecutor
leie = pd.read_csv(sys.argv[1], dtype=str)
reins = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(sys.argv[2]+'/*rein.csv'))])
def ok(s): return s.fillna('').str.strip().str.fullmatch(r'\d{10}') & (s.fillna('')!='0000000000')
for d in (leie, reins): d['npi_ok']=ok(d.NPI); d['yr']=d.EXCLDATE.str[:4]
print('reinstatements Jan25-Oct26:', len(reins), 'with NPI', reins.npi_ok.sum())
print(pd.crosstab(reins.yr, reins.npi_ok).loc['2015':].to_string())
print('rein excltype', reins.EXCLTYPE.value_counts().head(6).to_dict())
ids = {2020:'29d799aa-c660-44fe-a51a-72c4b3e661ac',2021:'44e0a489-666c-4ea4-a1a2-360b6cdc19db',2022:'21555c17-ec1b-4e74-b2c6-925c6cbb3147',2023:'8ba584c6-a43a-4b0b-a35a-eb9a59e3a571',2024:'8889d81e-2ee7-448f-8713-f071038289b5'}
sub = leie[leie.npi_ok & (leie.yr>='2021')].copy()
sub['NPI']=sub.NPI.str.strip()
npis = sorted(set(sub.NPI))
print('NPIs excluded 2021+:', len(npis))
def q(args):
    yr, batch = args
    p=[('filter[a][condition][path]','Rndrng_NPI'),('filter[a][condition][operator]','IN')]
    p+= [(f'filter[a][condition][value][{i}]',n) for i,n in enumerate(batch)]
    p+= [('column','Rndrng_NPI'),('size','1000')]
    url=f'https://data.cms.gov/data-api/v1/dataset/{ids[yr]}/data?'+urllib.parse.urlencode(p)
    for _ in range(3):
        try: return yr, {r['Rndrng_NPI'] for r in json.load(urllib.request.urlopen(url, timeout=60))}
        except Exception as e: err=e
    raise err
jobs=[(y,npis[i:i+100]) for y in ids for i in range(0,len(npis),100)]
with ThreadPoolExecutor(6) as ex: res=list(ex.map(q,jobs))
present={y:set() for y in ids}
for y,s in res: present[y]|=s
for y in ids: sub[f'b{y}']=sub.NPI.isin(present[y])
sub.to_csv(f'{R5}/presence.csv', index=False)
g=sub.groupby('yr')[[f'b{y}' for y in ids]].sum(); g.insert(0,'n_npi',sub.groupby('yr').size())
print(g.to_string())
