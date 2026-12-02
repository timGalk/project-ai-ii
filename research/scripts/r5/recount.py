# ruff: noqa
# Archived scratch script from the R5 split work (26 Nov 2026). Run from the repo root.
# Intermediates live in $R5_DIR (default data/interim/r5/, git-ignored); match.py writes presence.csv there,
# and the LEIE reinstatement CSVs go in $R5_DIR/dl/.
import os
R5 = os.environ.get('R5_DIR', 'data/interim/r5')
import glob, json, urllib.request, urllib.parse, pandas as pd
P={'1128a1','1128a3','1128b1','1128b7','1128aa'}
S=P|{'1128b2','1128b3','1128b5','1128b6','1128b8','1128b15','1128b16','1128a4','brch sa','brch cia'}
norm=lambda x: x.fillna('').str.strip().str.replace(r'\s+',' ',regex=True).str.lower()
s=pd.read_csv(f'{R5}/presence.csv',dtype=str)
for c in [c for c in s if c.startswith('b20')]: s[c]=s[c]=='True'
s['d']=pd.to_datetime(s.EXCLDATE,format='%Y%m%d'); s=s.sort_values('d').drop_duplicates('NPI'); s['t']=norm(s.EXCLTYPE)
print('types seen in 2021+ NPI rows:', s.t.value_counts().to_dict())
# reinstated add-back
r=pd.concat([pd.read_csv(f,dtype=str) for f in sorted(glob.glob(f'{R5}/dl/*rein.csv'))])
r=r[r.NPI.fillna('').str.fullmatch(r'\d{10}')&(r.NPI!='0000000000')]
r['d']=pd.to_datetime(r.EXCLDATE,format='%Y%m%d'); r=r[r.d>='2021-01-01'].sort_values('d').drop_duplicates('NPI'); r['t']=norm(r.EXCLTYPE)
r=r[~r.NPI.isin(set(s.NPI))]  # avoid double count with snapshot
ids={2022:'21555c17-ec1b-4e74-b2c6-925c6cbb3147',2024:'8889d81e-2ee7-448f-8713-f071038289b5'}
for y,i in ids.items():
    p=[('filter[a][condition][path]','Rndrng_NPI'),('filter[a][condition][operator]','IN')]+[(f'filter[a][condition][value][{k}]',n) for k,n in enumerate(r.NPI)]+[('column','Rndrng_NPI'),('size','1000')]
    got={x['Rndrng_NPI'] for x in json.load(urllib.request.urlopen(f'https://data.cms.gov/data-api/v1/dataset/{i}/data?'+urllib.parse.urlencode(p),timeout=60))}
    r[f'b{y}']=r.NPI.isin(got)
for name,t,a,b in [('train',2022,'2023-01-01','2024-12-31'),('test',2024,'2025-01-01','2026-10-31')]:
    for lab,T in [('all',None),('primary',P),('sensitivity',S)]:
        f=lambda d: d[f'b{t}']&(d.d>=a)&(d.d<=b)&(d.t.isin(T) if T else True)
        print(name,lab,'snapshot',int(f(s).sum()),'+reinstated',int(f(r).sum()))
