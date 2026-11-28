# R4 - Which LEIE exclusion types count as "fraud" (label definition)

Status: complete, 26 Nov 2026. Counts computed from `data/leie_snapshot.csv` (84,093 rows, current LEIE, reinstated providers already dropped). "Usable NPI" = exactly 10 digits and not all zeros (8,924 rows; the other 75,169 have NPI = `0`).

## Findings

1. **Codes are clean.** 22 distinct EXCLTYPE values, 0 leading/trailing-whitespace variants, 0 case variants, max length 8 (field is 9 chars). The only "odd" values are real OIG codes: `1128Aa` (mixed case, on purpose), `BRCH SA`, `BRCH CIA` (contain a space on purpose) and `1160`. Normalisation I used and recommend for `labels.py`: `strip()`, collapse inner whitespace, then `lower()` (so `1128Aa` -> `1128aa`, `BRCH CIA` -> `brch cia`). Lowercasing every code uniformly causes no collisions (checked: all 22 stay distinct). Do not upper-case: `1128A1` would read like a CMP-law code.
2. **Source of meanings.** The OIG authorities page lists the statutory bases (SSA 1128(a)(1)-(4) mandatory; 1128(b)(1)-(16) permissive; 1156) but does NOT print the CSV code strings or the record-layout PDF's code list (the layout PDF only gives field lengths). The mapping `1128aN` -> section 1128(a)(N) and `1128bN` -> section 1128(b)(N) is my inference from the matching naming (high confidence). Meanings for `1128Aa`, `BRCH SA`, `BRCH CIA`, `1160` are NOT on the OIG page; third-party LEIE tooling lists them as raw OIG codes (https://apify.com/usta/hhs-oig-exclusion-screening). Marked "unverified" below.
3. **Type mix is dominated by non-fraud reasons.** 1128b4 (license revocation) alone is 39.8% of all rows and 30.1% of usable-NPI rows, and it is mostly about competence, impairment or conduct, not billing fraud. Counting "any exclusion" as fraud would mostly label license cases.
4. **Usable NPI is heavily uneven.** 62 of 8,924 usable-NPI rows were excluded in 2007 or earlier (NPIs only exist since 2007), so old exclusions can never match Part B. Entities (BUSNAME filled) are 3,466 rows, only 597 with NPI.
5. **Primary set keeps about half of the matchable positives:** 4,367 of 8,924 usable-NPI rows (48.9%).

## Table (sorted by count; "NPI" = usable 10-digit NPI)

Authority source: https://oig.hhs.gov/exclusions/background-information-exclusion-authorities/ (old URL /exclusions/authorities.asp redirects there; page modified 7 May 2026).

| Code | Meaning (SSA section) | Fraud-relevant? | 1-line reason | Rows | NPI |
|---|---|---|---|---:|---:|
| 1128b4 | Permissive: license revoked, suspended or surrendered | sensitivity-only | Competence/impairment/conduct reasons mixed with fraud; fraud share unknown from the CSV | 33,455 | 2,684 |
| 1128a1 | Mandatory: conviction of program-related crimes (Medicare/Medicaid) | **yes** | Convicted of crimes tied to delivery of or payment for program items/services, i.e. billing fraud | 26,072 | 3,405 |
| 1128a2 | Mandatory: conviction relating to patient abuse or neglect | no | Harm to patients, not billing behaviour | 8,116 | 403 |
| 1128a3 | Mandatory: felony conviction relating to health care fraud | **yes** | Explicit health care fraud felony | 5,886 | 684 |
| 1128a4 | Mandatory: felony conviction relating to controlled substances | sensitivity-only | Prescribing/diversion; weakly visible in Part B billing data, no fraud claim per se | 3,591 | 1,019 |
| 1128b14 | Permissive: default on health education loan/scholarship | no | Debt default, unrelated to claims | 2,166 | 196 |
| 1128b8 | Permissive: entities controlled by a sanctioned individual | sensitivity-only | Derivative of an individual's exclusion; entity-level, all 96 NPIs are entities | 1,497 | 96 |
| 1128b1 | Permissive: misdemeanor conviction relating to health care fraud | **yes** | Explicit health care fraud (misdemeanor), same behaviour as a3 at lower severity | 943 | 48 |
| 1128b5 | Permissive: excluded or suspended under another federal/state health program | sensitivity-only | Derivative: underlying reason unknown, often Medicaid exclusion | 811 | 89 |
| 1128b7 | Permissive: fraud, kickbacks, other prohibited activities | **yes** | OIG's own fraud/kickback authority (Anti-Kickback, false claims) | 755 | 198 |
| 1128b3 | Permissive: misdemeanor conviction relating to controlled substances | no | Drug offence, no billing link | 330 | 20 |
| 1128Aa | CMP Law (SSA 1128A(a)): exclusion tied to civil monetary penalty for false/improper claims (unverified, not on OIG page) | **yes** (unverified) | CMP basis is false or improper claims; treat as primary only after confirming the meaning | 173 | 32 |
| 1128b6 | Permissive: excessive charges, unnecessary or substandard services | sensitivity-only | Billing-adjacent (overcharging, medical necessity) but also quality; closest to what an anomaly score would flag | 77 | 9 |
| 1128b2 | Permissive: conviction relating to obstruction of an investigation or audit | sensitivity-only | Often follows fraud investigations, but the offence itself is obstruction | 66 | 8 |
| 1156 | QIO finding: failure to meet obligations of medically necessary, quality care | no | Quality of care | 53 | 1 |
| 1128b15 | Permissive: individuals controlling a sanctioned entity | sensitivity-only | Derivative of an entity's exclusion | 37 | 1 |
| BRCH SA | Breach of settlement agreement (unverified, not on OIG page) | sensitivity-only | Follow-on to an earlier fraud settlement, but a compliance breach, mostly entities | 28 | 20 |
| BRCH CIA | Breach of corporate integrity agreement (unverified, not on OIG page) | sensitivity-only | Same as above | 13 | 8 |
| 1128b11 | Permissive: failure to supply payment information (statute b9-b11 are disclosure failures) | no | Administrative non-compliance | 13 | 2 |
| 1160 | SSA section 1160 (old peer-review authority; all rows 1981-83; unverified) | no | Legacy, no NPI era | 8 | 0 |
| 1128b16 | Permissive: false statement or misrepresentation of material fact | sensitivity-only | Related to enrolment/disclosure, only 2 rows | 2 | 1 |
| 1128b12 | Permissive: failure to grant immediate access | no | Administrative | 1 | 0 |
| **Total** | | | | **84,093** | **8,924** |

Authority codes on the OIG page that do not occur in this snapshot: 1128(c)(3)(G)(i)/(ii) (repeat offenders), 1128(b)(8)(A), 1128(b)(9), (10), 1128(b)(13).
If a monthly refresh introduces new code strings, the normaliser should fail loudly on unknown codes, not silently drop them.

## Recommendation

**Primary label (precise "fraud" = billing-integrity exclusions): `1128a1`, `1128a3`, `1128b1`, `1128b7`, `1128aa` (CMP, after confirming its meaning; if it cannot be confirmed, drop it, losing only 32 NPIs).**
Snapshot: 33,829 rows, 4,367 with usable NPI (3,956 of them individuals; the rest are entities which will rarely match Part B by individual NPI).

**Sensitivity variant (one only): primary + `1128b6`, `1128b2`, `1128b8`, `1128b15`, `1128b16`, `1128b5`, `1128a4`, `1128b3`, `brch sa`, `brch cia`** = 40,281 rows, 5,638 usable NPI (5,063 individuals). Reason: adds billing-adjacent, derivative and drug-related exclusions. `1128b3` (misdemeanor controlled substance) is included only to keep drug cases together with a4; it is "no" in the table, so drop it for a cleaner variant (20 NPIs).
Leave out of both: `1128b4` (license; 2,684 NPIs would triple label noise), a2, b14, 1156, b11, b12, 1160. If the team wants a "license" experiment later, run it as a separate named variant, not part of the sensitivity set.

Why not "all exclusions": b4 + a2 + b14 are 52% of rows and are not billing behaviour, so a model could look good by ranking providers on the wrong thing and the metric would not mean "fraud".

## Caveats (apply to any variant)

- Labels are weak: the exclusion type is the conviction/legal basis, not proof that Part B billing in the feature year was fraudulent. Exclusion date is typically years after the conduct.
- Survivorship: reinstated providers are absent from the current LEIE (REINDATE is 0 on all rows). Monthly reinstatement files (https://oig.hhs.gov/exclusions/leie-database-supplement-downloads/) only go back 12 months, so a full historical positive set cannot be rebuilt from OIG alone.
- Positive counts after merging with a specific specialty or year will be tiny (the pilot found 0 exact matches in dermatology). Decide the primary set before seeing results and report both variants with the same K.

## Open questions / unverified

- Meanings of `1128Aa`, `BRCH SA`, `BRCH CIA`, `1160` come from third-party tooling, not OIG. Next step: check OIG's LEIE FAQ/online search code list, or ask OIG (exclusions@oig.hhs.gov); Nazarii should send, not an agent.
- Mapping of CSV code `1128bN` to section 1128(b)(N) is inferred, not stated by OIG.
- Individual vs entity split uses LASTNAME non-empty as a proxy (my heuristic).
