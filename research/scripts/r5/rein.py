# ruff: noqa
# Archived scratch script from the R5 split work (26 Nov 2026). Run from the repo root.
# Intermediates live in $R5_DIR (default data/interim/r5/, git-ignored); match.py writes presence.csv there,
# and the LEIE reinstatement CSVs go in $R5_DIR/dl/.
import os
R5 = os.environ.get('R5_DIR', 'data/interim/r5')
import glob, json, urllib.request, urllib.parse, pandas as pd
r = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(f'{R5}/dl/*rein.csv'))])
r=r[r.NPI.fillna('').str.fullmatch(r'\d{10}') & (r.NPI!='0000000000')]
r['d']=pd.to_datetime(r.EXCLDATE,format='%Y%m%d'); r=r[r.d>='2021-01-01'].drop_duplicates('NPI')
print('reinstated w/ NPI, excl 2021+:', len(r))
ids={2021:'44e0a489-666c-4ea4-a1a2-360b6cdc19db',2022:'21555c17-ec1b-4e74-b2c6-925c6cbb3147',2023:'8ba584c6-a43a-4b0b-a35a-eb9a59e3a571',2024:'8889d81e-2ee7-448f-8713-f071038289b5'}
for y,i in ids.items():
    p=[('filter[a][condition][path]','Rndrng_NPI'),('filter[a][condition][operator]','IN')]+[(f'filter[a][condition][value][{k}]',n) for k,n in enumerate(r.NPI)]+[('column','Rndrng_NPI'),('size','1000')]
    got={x['Rndrng_NPI'] for x in json.load(urllib.request.urlopen(f'https://data.cms.gov/data-api/v1/dataset/{i}/data?'+urllib.parse.urlencode(p),timeout=60))}
    r[f'b{y}']=r.NPI.isin(got)
for t,a,b in [(2021,'2022-01-01','2023-12-31'),(2022,'2023-01-01','2024-12-31'),(2023,'2024-01-01','2025-12-31'),(2024,'2025-01-01','2026-10-31')]:
    print(t,a,b,'extra positives from reinstated:', int((r[f'b{t}']&(r.d>=a)&(r.d<=b)).sum()))
print('in snapshot too?', 'check')
s=pd.read_csv('data/leie_snapshot.csv',dtype=str)
print('reinstated NPIs also in snapshot:', int(r.NPI.isin(set(s.NPI.str.strip()))).sum() if False else int(r.NPI.isin(set(s.NPI.str.strip())).sum()))
