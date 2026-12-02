# ruff: noqa
# Archived scratch script from the R5 split work (26 Nov 2026). Run from the repo root;
# pass the LEIE snapshot CSV (e.g. data/leie_snapshot.csv) as the first argument.
import sys, pandas as pd
df = pd.read_csv(sys.argv[1], dtype=str)
df['yr'] = df['EXCLDATE'].str[:4]
df['npi_ok'] = df['NPI'].fillna('0').str.strip().str.fullmatch(r'\d{10}') & (df['NPI']!='0000000000')
fraud = {'1128a1','1128a2','1128a3','1128b7','1128b1','1128b4','1128b5'}  # placeholder subset
t = df.groupby('yr').agg(all=('NPI','size'), npi=('npi_ok','sum'))
ind = df[df['GENERAL'].fillna('').str.upper()!='OTHER BUSINESS']
print(t.to_string())
print('total', len(df), 'npi', df.npi_ok.sum())
print('REINDATE nonzero', (df.REINDATE.fillna('0')!='0').sum(), 'WAIVERDATE nonzero', (df.WAIVERDATE.fillna('0')!='0').sum())
print('min/max EXCLDATE', df.EXCLDATE.min(), df.EXCLDATE.max())
# npi by year for 2018+ and by excltype
r = df[df.yr>='2018']
print(pd.crosstab(r.yr, r.npi_ok).to_string())
print(df[df.npi_ok].EXCLTYPE.value_counts().head(15).to_string())
print(pd.crosstab(df[df.npi_ok].yr, df[df.npi_ok].EXCLTYPE.str.strip().isin(['1128a1','1128a2','1128a3','1128b7'])).loc['2015':].to_string())
