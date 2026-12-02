# ruff: noqa
# Archived scratch script from the R5 split work (26 Nov 2026). Run from the repo root;
# pass the LEIE snapshot CSV (e.g. data/leie_snapshot.csv) as the first argument.
import sys, json, urllib.request, urllib.parse, pandas as pd
from concurrent.futures import ThreadPoolExecutor
s=pd.read_csv(sys.argv[1],dtype=str); s['NPI']=s.NPI.fillna('').str.strip()
s=s[s.NPI.str.fullmatch(r'\d{10}') & (s.NPI!='0000000000') & (s.EXCLDATE<'20210101')]
npis=sorted(set(s.NPI)); print('pre-2021 NPIs', len(npis))
ids={2022:'21555c17-ec1b-4e74-b2c6-925c6cbb3147',2024:'8889d81e-2ee7-448f-8713-f071038289b5'}
def q(a):
    y,b=a
    p=[('filter[a][condition][path]','Rndrng_NPI'),('filter[a][condition][operator]','IN')]+[(f'filter[a][condition][value][{k}]',n) for k,n in enumerate(b)]+[('column','Rndrng_NPI'),('size','1000')]
    return y,{x['Rndrng_NPI'] for x in json.load(urllib.request.urlopen(f'https://data.cms.gov/data-api/v1/dataset/{ids[y]}/data?'+urllib.parse.urlencode(p),timeout=60))}
with ThreadPoolExecutor(6) as ex: res=list(ex.map(q,[(y,npis[i:i+100]) for y in ids for i in range(0,len(npis),100)]))
for y in ids:
    got=set().union(*[r for yy,r in res if yy==y]); print(y,'pre-2021-excluded NPIs billing:',len(got))
    if got: print(s[s.NPI.isin(got)][['NPI','EXCLTYPE','EXCLDATE','GENERAL']].head(10).to_string())
