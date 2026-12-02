# ruff: noqa
# Archived scratch script from the R5 split work (26 Nov 2026). Run from the repo root.
# Intermediates live in $R5_DIR (default data/interim/r5/, git-ignored); match.py writes presence.csv there,
# and the LEIE reinstatement CSVs go in $R5_DIR/dl/.
import os
R5 = os.environ.get('R5_DIR', 'data/interim/r5')
import pandas as pd
s = pd.read_csv(f'{R5}/presence.csv', dtype=str)
for c in [c for c in s if c.startswith('b20')]: s[c]=s[c]=='True'
s['d']=pd.to_datetime(s.EXCLDATE, format='%Y%m%d'); s=s.sort_values('d').drop_duplicates('NPI')
fraud={'1128a1','1128a3','1128b7'}
s['fr']=s.EXCLTYPE.str.strip().isin(fraud)
def cnt(t, a, b):
    m = s[f'b{t}'] & (s.d>=a) & (s.d<=b)
    return int(m.sum()), int((m & s.fr).sum())
rows=[]
for t,a,b,name in [
 (2021,'2022-01-01','2023-12-31','t=2021, labels 2022-23'),
 (2022,'2023-01-01','2024-12-31','t=2022, labels 2023-24'),
 (2022,'2023-07-01','2024-12-31','t=2022, labels 2023-07..2024 (6-mo gap)'),
 (2023,'2024-01-01','2025-12-31','t=2023, labels 2024-25'),
 (2024,'2025-01-01','2026-10-31','t=2024, labels 2025-01..2026-10'),
 (2024,'2025-07-01','2026-10-31','t=2024, labels 2025-07..2026-10 (6-mo gap)'),
 (2024,'2026-05-21','2026-10-31','t=2024, after CMS release 2026-05-21'),
 (2021,'2022-01-01','2024-12-31','t=2021, labels 2022-24 (36 mo)'),
]:
    rows.append((name,)+cnt(t,pd.Timestamp(a),pd.Timestamp(b)))
print(pd.DataFrame(rows, columns=['split','pos_all_types','pos_a1_a3_b7']).to_string(index=False))
# billing after exclusion
for t in [2022,2023,2024]:
    print(t,'billers with EXCLDATE<=end of t (from 2021+ set):', int((s[f'b{t}'] & (s.d<=pd.Timestamp(f'{t}-12-31'))).sum()),
          ' with EXCLDATE < Jan 1 t:', int((s[f'b{t}'] & (s.d<pd.Timestamp(f'{t}-01-01'))).sum()))
# gap between last billing year and exclusion
s['last']=None
for t in [2020,2021,2022,2023,2024]: s.loc[s[f'b{t}'],'last']=t
x=s[s['last'].notna() & (s.yr.isin(['2023','2024','2025']))]
print('excl-year minus last Part B year (excl 2023-25, billed 2020-24):', (x.yr.astype(int)-x['last'].astype(int)).value_counts().sort_index().to_dict())
print('ever billed 2020-24 among NPIs excl 2021+:', int(s['last'].notna().sum()), 'of', len(s))
