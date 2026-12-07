#!/usr/bin/env python3
"""Fetch live metadata and validation samples for R1, R2, and R3 data checks.

Writes raw validation artifacts into `data/interim/r1_r3/` and `data/leie_snapshot.csv`
(both git-ignored under `data/`). All downstream analysis runs offline in `validate_*.py`.
Run from the repo root before the validators: `python research/scripts/r1_r3/fetch_validation_data.py`.
Each step skips outputs that already exist; delete a file to re-fetch it.

R1 outputs: cms_catalog_summary.json (data.json + Data API stats/columns + CSV byte sizes),
sample_partb_{provider,service}_{year}.json (first 5,000 rows per sampled year).
R2 outputs: cms_taxonomy_crosswalk.json, LEIE snapshot + monthly supplements, NPPES ZIP metadata,
matching_benchmark.json. R3 outputs: r3/ (OpenMedicare, Kaggle, GitHub reference audit).
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT_DIR = Path(os.environ.get("R1_R3_DIR", "data/interim/r1_r3"))
LEIE_SNAPSHOT = Path("data/leie_snapshot.csv")
UA = "Mozilla/5.0 (compatible; HealthcareFraudResearch/1.0)"


def http_get(url: str, timeout: int = 45, headers: dict | None = None, retries: int = 3) -> tuple[bytes, dict]:
    hdrs = {"User-Agent": UA}
    if headers:
        hdrs.update(headers)
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read(), {k.lower(): v for k, v in resp.headers.items()}
        except Exception as exc:
            last_err = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"GET failed for {url}: {last_err}")


def http_size_probe(url: str, timeout: int = 25) -> dict:
    """Use GET Range: bytes=0-0 first (returns exact Content-Range total size on Akamai/CDN), fallback to HEAD."""
    last_err = ""
    for method, extra_hdr in (("GET", {"Range": "bytes=0-0", "Accept-Encoding": "identity"}), ("HEAD", {})):
        try:
            hdrs = {"User-Agent": UA, **extra_hdr}
            req = urllib.request.Request(url, method=method, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                out = {k.lower(): v for k, v in resp.headers.items()}
                out["_status"] = resp.status
                out["_final_url"] = resp.geturl()
                # If server ignored Range and returned 200 without content-length, don't read body
                if "content-range" in out or "content-length" in out:
                    return out
        except Exception as exc:
            last_err = str(exc)
    return {"_error": last_err}


CMS_CATALOG_URL = "https://data.cms.gov/data.json"
CMS_API = "https://data.cms.gov/data-api/v1/dataset"
CMS_CATALOG_PATH = OUT_DIR / "cms_catalog_summary.json"
# data.json lists one dataset entry per release, titled "<series title> : <release date>".
CMS_SERIES = {
    "partb_provider": "Medicare Physician & Other Practitioners - by Provider",
    "partb_service": "Medicare Physician & Other Practitioners - by Provider and Service",
    "taxonomy_crosswalk": "Medicare Provider and Supplier Taxonomy Crosswalk",
}
SAMPLE_ROWS = 5000
SAMPLE_YEARS = {"partb_provider": (2013, 2020, 2022, 2023, 2024), "partb_service": (2013, 2022, 2024)}
# Crosswalk release used for the R2 peer-group check (555 rows, 2021-10-29 release).
TAXONOMY_CROSSWALK_UUID = "88bd5fb4-7b5c-4107-8131-23c485e00ef0"


def cms_api_json(path: str, params: dict | None = None):
    url = f"{CMS_API}/{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    raw, _ = http_get(url, timeout=90)
    return json.loads(raw)


def fetch_cms_catalog_r1() -> dict:
    """Build `cms_catalog_summary.json` from data.json plus Data API stats/columns for each API distribution."""
    if CMS_CATALOG_PATH.exists():
        return json.loads(CMS_CATALOG_PATH.read_text())

    print(f"[R1] Downloading CMS catalog {CMS_CATALOG_URL}...")
    raw, _ = http_get(CMS_CATALOG_URL, timeout=120)
    datasets = json.loads(raw)["dataset"]

    summary: dict = {}
    for key, series in CMS_SERIES.items():
        releases = [d for d in datasets if (d.get("title") or "").startswith(f"{series} : ")]
        if not releases:
            raise RuntimeError(f"[R1] No '{series}' releases found in {CMS_CATALOG_URL}; catalog layout may have changed.")

        def start_date(d: dict) -> str:
            temporal = d.get("temporal") or [{}]
            return (temporal[0] if isinstance(temporal, list) else temporal).get("startDate", "")

        releases.sort(key=lambda d: (start_date(d), d.get("title", "")))
        entries, dists = [], []
        for ds in releases:
            temporal = ds.get("temporal") or [{}]
            temporal = temporal[0] if isinstance(temporal, list) else temporal
            year = int(temporal["startDate"][:4]) if temporal.get("startDate") else None
            entries.append(
                {
                    "title": ds.get("title"),
                    "identifier": ds.get("identifier"),
                    "modified": ds.get("modified"),
                    "temporal": temporal,
                    "license": ds.get("license", ""),
                    "landingPage": ds.get("landingPage"),
                    "n_distributions": len(ds.get("distribution", [])),
                }
            )
            for dist in ds.get("distribution", []):
                access_url = dist.get("accessURL", "")
                m = re.search(r"/dataset/([0-9a-f-]{36})/data$", access_url)
                entry = {
                    "dataset_title": ds.get("title"),
                    "dataset_identifier": ds.get("identifier"),
                    "year": year,
                    "title": dist.get("title"),
                    "temporal": temporal,
                    "format": dist.get("format"),
                    "modified": dist.get("modified") or ds.get("modified"),
                    "uuid": m.group(1) if m else None,
                    "accessURL": access_url,
                    "downloadURL": dist.get("downloadURL", ""),
                }
                if entry["uuid"]:
                    entry["stats"] = cms_api_json(f"{entry['uuid']}/data/stats")
                    first = cms_api_json(f"{entry['uuid']}/data", {"size": 1})
                    entry["sample_row"] = first[0] if first else {}
                    entry["columns"] = list(entry["sample_row"])
                dists.append(entry)
        summary[key] = {"entries": entries, "distributions": dists}
        n_api = sum(1 for d in dists if d["uuid"])
        print(f"[R1] {key}: {len(entries)} releases, {len(dists)} distributions ({n_api} API).")

    CMS_CATALOG_PATH.write_text(json.dumps(summary, indent=2))
    return summary


def first_api_uuid(summary: dict, key: str, year: int) -> str:
    for dist in summary[key]["distributions"]:
        if dist.get("year") == year and dist.get("uuid"):
            return dist["uuid"]
    raise RuntimeError(f"[R1] No CMS Data API distribution for {key} CY{year} in {CMS_CATALOG_PATH}.")


def fetch_cms_samples_r1(summary: dict) -> None:
    """Save the first SAMPLE_ROWS rows of each sampled year as `sample_partb_{provider,service}_{year}.json`."""
    for key, years in SAMPLE_YEARS.items():
        for year in years:
            out = OUT_DIR / f"sample_{key}_{year}.json"
            if out.exists():
                continue
            uuid = first_api_uuid(summary, key, year)
            print(f"[R1] Sampling {SAMPLE_ROWS} rows of {key} CY{year} ({uuid})...")
            rows = cms_api_json(f"{uuid}/data", {"size": SAMPLE_ROWS, "offset": 0})
            if len(rows) != SAMPLE_ROWS:
                raise RuntimeError(f"[R1] Expected {SAMPLE_ROWS} rows for {key} CY{year}, got {len(rows)}.")
            out.write_text(json.dumps(rows))


def fetch_taxonomy_crosswalk_r2() -> None:
    """Save the full pinned Medicare Provider/Supplier Taxonomy Crosswalk release as `cms_taxonomy_crosswalk.json`."""
    out = OUT_DIR / "cms_taxonomy_crosswalk.json"
    if out.exists():
        return
    rows: list[dict] = []
    while True:
        page = cms_api_json(f"{TAXONOMY_CROSSWALK_UUID}/data", {"size": SAMPLE_ROWS, "offset": len(rows)})
        rows.extend(page)
        if len(page) < SAMPLE_ROWS:
            break
    if not rows:
        raise RuntimeError(f"[R2] Taxonomy crosswalk {TAXONOMY_CROSSWALK_UUID} returned no rows.")
    out.write_text(json.dumps(rows, indent=2))
    print(f"[R2] Saved taxonomy crosswalk: {len(rows)} rows.")


def probe_cms_csv_sizes() -> dict:
    cat_path = CMS_CATALOG_PATH
    if not cat_path.exists():
        raise FileNotFoundError(f"{cat_path} is missing; run fetch_cms_catalog_r1() first.")
    summary = json.loads(cat_path.read_text())
    csv_dists = [
        dist
        for k in ("partb_provider", "partb_service", "taxonomy_crosswalk")
        for dist in summary.get(k, {}).get("distributions", [])
        if dist.get("downloadURL")
    ]
    need_probe = [d for d in csv_dists if "content-range" not in (d.get("head") or {})]
    if need_probe:
        print(f"[R1] Probing exact byte sizes via Range=0-0 for {len(need_probe)} CSV URLs...")
        with ThreadPoolExecutor(max_workers=8) as ex:
            heads = list(ex.map(lambda d: http_size_probe(d["downloadURL"]), need_probe))
        for d, h in zip(need_probe, heads):
            d["head"] = h
        cat_path.write_text(json.dumps(summary, indent=2))
    return summary


def fetch_leie_r2() -> bool:
    LEIE_SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    leie_urls = [
        "https://www.oig.hhs.gov/exclusions/downloadables/UPDATED.csv",
        "https://oig.hhs.gov/exclusions/downloadables/UPDATED.csv",
    ]
    if not LEIE_SNAPSHOT.exists():
        for u in leie_urls:
            try:
                print(f"[R2] Downloading current OIG LEIE from {u}...")
                raw, hdrs = http_get(u, timeout=90, retries=2)
                LEIE_SNAPSHOT.write_bytes(raw)
                (OUT_DIR / "leie_headers.json").write_text(json.dumps({"url": u, **hdrs}, indent=2))
                print(f"[R2] Saved LEIE snapshot: {len(raw):,} bytes")
                break
            except Exception as exc:
                print(f"[R2] Warning {u}: {exc}")

    supp_dir = OUT_DIR / "leie_supplements"
    supp_dir.mkdir(parents=True, exist_ok=True)
    supp_pages = [
        "https://www.oig.hhs.gov/exclusions/leie-database-supplement-downloads/",
        "https://oig.hhs.gov/exclusions/leie-database-supplement-downloads/",
    ]
    for sp_url in supp_pages:
        try:
            html_bytes, _ = http_get(sp_url, timeout=45, retries=2)
            html = html_bytes.decode("utf-8", errors="replace")
            (OUT_DIR / "leie_supplements_page.html").write_text(html)
            links = sorted(set(re.findall(r'href=["\']([^"\']*?(?:excl|rein)\.csv)["\']', html, flags=re.I)))
            print(f"[R2] Found {len(links)} monthly supplement CSV links on OIG page.")

            def dl_supp(href: str) -> None:
                full_url = urllib.parse.urljoin(sp_url, href)
                fname = Path(urllib.parse.urlparse(full_url).path).name
                if (supp_dir / fname).exists():
                    return
                try:
                    b, _ = http_get(full_url, timeout=30, retries=2)
                    (supp_dir / fname).write_bytes(b)
                except Exception as exc:
                    print(f"[R2] Warning supplement {fname}: {exc}")

            with ThreadPoolExecutor(max_workers=8) as ex:
                list(ex.map(dl_supp, links))
            break
        except Exception as exc:
            print(f"[R2] Warning supplements page {sp_url}: {exc}")

    return LEIE_SNAPSHOT.exists()


def inspect_zip_remote(url: str) -> dict:
    head = http_size_probe(url)
    size_str = head.get("content-length")
    if "content-range" in head:
        m = re.search(r"/(\d+)$", head["content-range"])
        if m:
            size_str = m.group(1)
    info = {"url": url, "head": head, "total_bytes": int(size_str) if size_str and str(size_str).isdigit() else None, "entries": []}
    if not info["total_bytes"]:
        return info
    total = info["total_bytes"]
    tail_len = min(262144, total)
    try:
        tail, _ = http_get(url, headers={"Range": f"bytes={total - tail_len}-{total - 1}"}, timeout=45)
        eocd_pos = tail.rfind(b"PK\x05\x06")
        if eocd_pos != -1:
            cd_size, cd_offset = struct.unpack_from("<II", tail, eocd_pos + 12)
            if cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
                z64_loc = tail.rfind(b"PK\x06\x07", 0, eocd_pos)
                if z64_loc != -1:
                    z64_eocd_off = struct.unpack_from("<Q", tail, z64_loc + 8)[0]
                    z64_buf, _ = http_get(
                        url, headers={"Range": f"bytes={z64_eocd_off}-{z64_eocd_off + 128}"}, timeout=30
                    )
                    if z64_buf.startswith(b"PK\x06\x06"):
                        cd_size, cd_offset = struct.unpack_from("<QQ", z64_buf, 40)
            cd_buf, _ = http_get(url, headers={"Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}"}, timeout=45)
            pos = 0
            while pos + 46 <= len(cd_buf) and cd_buf[pos : pos + 4] == b"PK\x01\x02":
                comp_method = struct.unpack_from("<H", cd_buf, pos + 10)[0]
                comp_sz, uncomp_sz = struct.unpack_from("<II", cd_buf, pos + 20)
                fn_len, extra_len, cmt_len = struct.unpack_from("<HHH", cd_buf, pos + 28)
                lh_off = struct.unpack_from("<I", cd_buf, pos + 42)[0]
                fname = cd_buf[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
                extra = cd_buf[pos + 46 + fn_len : pos + 46 + fn_len + extra_len]
                ep = 0
                while ep + 4 <= len(extra):
                    eid, elen = struct.unpack_from("<HH", extra, ep)
                    edata = extra[ep + 4 : ep + 4 + elen]
                    if eid == 0x0001:
                        idx = 0
                        if uncomp_sz == 0xFFFFFFFF and idx + 8 <= len(edata):
                            uncomp_sz = struct.unpack_from("<Q", edata, idx)[0]
                            idx += 8
                        if comp_sz == 0xFFFFFFFF and idx + 8 <= len(edata):
                            comp_sz = struct.unpack_from("<Q", edata, idx)[0]
                            idx += 8
                        if lh_off == 0xFFFFFFFF and idx + 8 <= len(edata):
                            lh_off = struct.unpack_from("<Q", edata, idx)[0]
                    ep += 4 + elen
                entry = {
                    "filename": fname,
                    "compressed_bytes": comp_sz,
                    "uncompressed_bytes": uncomp_sz,
                    "local_header_offset": lh_off,
                    "compression_method": comp_method,
                }
                if fname.lower().endswith(".csv"):
                    try:
                        chunk, _ = http_get(url, headers={"Range": f"bytes={lh_off}-{lh_off + 65535}"}, timeout=30)
                        if chunk.startswith(b"PK\x03\x04"):
                            l_fn, l_ex = struct.unpack_from("<HH", chunk, 26)
                            payload = chunk[30 + l_fn + l_ex :]
                            if comp_method == 8:
                                dec = zlib.decompressobj(-zlib.MAX_WBITS).decompress(payload, 32768)
                            elif comp_method == 0:
                                dec = payload[:32768]
                            else:
                                dec = b""
                            if dec:
                                lines = dec.decode("utf-8", errors="replace").splitlines()
                                if lines:
                                    cols = next(csv.reader([lines[0]]))
                                    entry["column_count"] = len(cols)
                                    entry["columns"] = cols
                    except Exception as exc:
                        entry["header_error"] = str(exc)
                info["entries"].append(entry)
                pos += 46 + fn_len + extra_len + cmt_len
    except Exception as exc:
        info["zip_inspect_error"] = str(exc)
    return info


def fetch_nppes_and_matching_r2(cms_summary: dict, has_leie: bool) -> None:
    zips_meta_path = OUT_DIR / "nppes_zips_meta.json"
    if not zips_meta_path.exists():
        try:
            print("[R2] Fetching NPPES NPI_Files.html...")
            html_bytes, _ = http_get("https://download.cms.gov/nppes/NPI_Files.html", timeout=45)
            html = html_bytes.decode("utf-8", errors="replace")
            (OUT_DIR / "nppes_files_page.html").write_text(html)
            zip_links = sorted(set(re.findall(r'href=["\']([^"\']+\.zip)["\']', html, flags=re.I)))
            nppes_zips = []
            for href in zip_links:
                zurl = urllib.parse.urljoin("https://download.cms.gov/nppes/", href)
                print(f"[R2] Inspecting NPPES ZIP metadata: {zurl}")
                if ("Dissemination" in zurl and "Weekly" not in zurl) or ("Deactivated" in zurl):
                    nppes_zips.append(inspect_zip_remote(zurl))
                else:
                    nppes_zips.append({"url": zurl, "head": http_size_probe(zurl)})
            zips_meta_path.write_text(json.dumps(nppes_zips, indent=2))
        except Exception as exc:
            print(f"[R2] Warning NPPES files page: {exc}")

    if not has_leie:
        print("[R2] Skipping LEIE matching benchmark because LEIE CSV was not downloaded.")
        return

    bench_path = OUT_DIR / "matching_benchmark.json"
    if bench_path.exists():
        return

    print("[R2] Running empirical matching benchmark against NPPES API v2.1 & CMS Part B API...")
    with LEIE_SNAPSHOT.open("r", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))

    primary_codes = {"1128a1", "1128a3", "1128b1", "1128b7", "1128aa"}
    rng = random.Random(42)

    def norm_code(c: str) -> str:
        return re.sub(r"\s+", " ", (c or "").strip()).lower()

    def valid_npi(n: str) -> bool:
        s = (n or "").strip()
        return len(s) == 10 and s.isdigit() and s != "0000000000"

    recent_with_npi_ind = [
        r for r in rows if valid_npi(r["NPI"]) and (r["EXCLDATE"] or "")[:4] >= "2021" and (r["LASTNAME"] or "").strip()
    ]
    recent_with_npi_org = [
        r
        for r in rows
        if valid_npi(r["NPI"])
        and (r["EXCLDATE"] or "")[:4] >= "2021"
        and not (r["LASTNAME"] or "").strip()
        and (r["BUSNAME"] or "").strip()
    ]
    recent_nonpi_primary_ind = [
        r
        for r in rows
        if not valid_npi(r["NPI"])
        and (r["EXCLDATE"] or "")[:4] >= "2021"
        and norm_code(r["EXCLTYPE"]) in primary_codes
        and (r["LASTNAME"] or "").strip()
    ]
    recent_nonpi_primary_org = [
        r
        for r in rows
        if not valid_npi(r["NPI"])
        and (r["EXCLDATE"] or "")[:4] >= "2021"
        and norm_code(r["EXCLTYPE"]) in primary_codes
        and not (r["LASTNAME"] or "").strip()
        and (r["BUSNAME"] or "").strip()
    ]

    sample_gt_ind = rng.sample(recent_with_npi_ind, min(150, len(recent_with_npi_ind)))
    sample_gt_org = rng.sample(recent_with_npi_org, min(60, len(recent_with_npi_org)))
    sample_nonpi_ind = rng.sample(recent_nonpi_primary_ind, min(200, len(recent_nonpi_primary_ind)))
    sample_nonpi_org = rng.sample(recent_nonpi_primary_org, min(80, len(recent_nonpi_primary_org)))

    def query_nppes(params: dict) -> list[dict]:
        q = {"version": "2.1", "limit": "200"}
        q.update({k: v for k, v in params.items() if v})
        url = "https://npiregistry.cms.hhs.gov/api/?" + urllib.parse.urlencode(q)
        try:
            raw, _ = http_get(url, timeout=25, retries=2)
            data = json.loads(raw)
            return data.get("results", [])
        except Exception:
            return []

    def eval_gt_ind(r: dict) -> dict:
        true_npi = r["NPI"].strip()
        ln = r["LASTNAME"].strip()
        fn = r["FIRSTNAME"].strip()
        st = r["STATE"].strip()
        by_npi = query_nppes({"number": true_npi})
        by_name_state = query_nppes({"last_name": ln, "first_name": fn, "state": st, "enumeration_type": "NPI-1"})
        by_name_us = (
            query_nppes({"last_name": ln, "first_name": fn, "enumeration_type": "NPI-1"})
            if not any(str(x.get("number")) == true_npi for x in by_name_state)
            else []
        )
        return {"leie": r, "nppes_by_npi": by_npi, "nppes_name_state": by_name_state, "nppes_name_us": by_name_us}

    def eval_gt_org(r: dict) -> dict:
        true_npi = r["NPI"].strip()
        bn = r["BUSNAME"].strip()
        st = r["STATE"].strip()
        by_npi = query_nppes({"number": true_npi})
        by_org_state = query_nppes({"organization_name": bn, "state": st, "enumeration_type": "NPI-2"})
        return {"leie": r, "nppes_by_npi": by_npi, "nppes_org_state": by_org_state}

    def eval_nonpi_ind(r: dict) -> dict:
        ln = r["LASTNAME"].strip()
        fn = r["FIRSTNAME"].strip()
        st = r["STATE"].strip()
        cands = query_nppes({"last_name": ln, "first_name": fn, "state": st, "enumeration_type": "NPI-1"})
        return {"leie": r, "nppes_name_state": cands}

    def eval_nonpi_org(r: dict) -> dict:
        bn = r["BUSNAME"].strip()
        st = r["STATE"].strip()
        cands = query_nppes({"organization_name": bn, "state": st, "enumeration_type": "NPI-2"})
        return {"leie": r, "nppes_org_state": cands}

    with ThreadPoolExecutor(max_workers=10) as ex:
        gt_ind_res = list(ex.map(eval_gt_ind, sample_gt_ind))
        gt_org_res = list(ex.map(eval_gt_org, sample_gt_org))
        nonpi_ind_res = list(ex.map(eval_nonpi_ind, sample_nonpi_ind))
        nonpi_org_res = list(ex.map(eval_nonpi_org, sample_nonpi_org))

    cand_npis = set()
    for item in nonpi_ind_res:
        for c in item["nppes_name_state"]:
            if c.get("number"):
                cand_npis.add(str(c["number"]))
    for item in nonpi_org_res:
        for c in item["nppes_org_state"]:
            if c.get("number"):
                cand_npis.add(str(c["number"]))
    for item in gt_ind_res:
        cand_npis.add(item["leie"]["NPI"].strip())
    for item in gt_org_res:
        cand_npis.add(item["leie"]["NPI"].strip())

    uuids_by_yr = {}
    for dist in cms_summary.get("partb_provider", {}).get("distributions", []):
        if dist.get("uuid") and dist.get("columns") and dist.get("year") in (2022, 2024):
            uuids_by_yr.setdefault(dist["year"], dist["uuid"])
    if set(uuids_by_yr) != {2022, 2024}:
        raise RuntimeError(
            f"[R2] CMS Part B API UUIDs for CY2022/CY2024 not found in {CMS_CATALOG_PATH} (got {sorted(uuids_by_yr)}); "
            "refusing to run the matching benchmark without the Part B presence check."
        )

    cms_presence = {str(yr): {} for yr in uuids_by_yr}
    npi_list = sorted(cand_npis)
    failed_batches = []
    for yr, uuid in uuids_by_yr.items():
        for i in range(0, len(npi_list), 80):
            batch = npi_list[i : i + 80]
            p = [("filter[a][condition][path]", "Rndrng_NPI"), ("filter[a][condition][operator]", "IN")]
            p += [(f"filter[a][condition][value][{j}]", n) for j, n in enumerate(batch)]
            p += [("size", "1000")]
            url = f"https://data.cms.gov/data-api/v1/dataset/{uuid}/data?" + urllib.parse.urlencode(p)
            try:
                b_raw, _ = http_get(url, timeout=45)
                for rec in json.loads(b_raw):
                    cms_presence[str(yr)][rec["Rndrng_NPI"]] = {
                        "Rndrng_Prvdr_Last_Org_Name": rec.get("Rndrng_Prvdr_Last_Org_Name"),
                        "Rndrng_Prvdr_First_Name": rec.get("Rndrng_Prvdr_First_Name"),
                        "Rndrng_Prvdr_MI": rec.get("Rndrng_Prvdr_MI"),
                        "Rndrng_Prvdr_State_Abrvtn": rec.get("Rndrng_Prvdr_State_Abrvtn"),
                        "Rndrng_Prvdr_City": rec.get("Rndrng_Prvdr_City"),
                        "Rndrng_Prvdr_Zip5": rec.get("Rndrng_Prvdr_Zip5"),
                        "Rndrng_Prvdr_Type": rec.get("Rndrng_Prvdr_Type"),
                        "Rndrng_Prvdr_Ent_Cd": rec.get("Rndrng_Prvdr_Ent_Cd"),
                    }
            except Exception as exc:
                failed_batches.append(f"CY{yr} batch {i // 80}: {exc}")
    if failed_batches:
        raise RuntimeError(
            f"[R2] {len(failed_batches)} CMS Part B presence batches failed; benchmark not saved. First: {failed_batches[0]}"
        )

    bench_path.write_text(
        json.dumps(
            {
                "gt_ind": gt_ind_res,
                "gt_org": gt_org_res,
                "nonpi_primary_ind": nonpi_ind_res,
                "nonpi_primary_org": nonpi_org_res,
                "cms_presence": cms_presence,
                "populations": {
                    "recent_with_npi_ind": len(recent_with_npi_ind),
                    "recent_with_npi_org": len(recent_with_npi_org),
                    "recent_nonpi_primary_ind": len(recent_nonpi_primary_ind),
                    "recent_nonpi_primary_org": len(recent_nonpi_primary_org),
                },
            },
            indent=2,
        )
    )
    print(f"[R2] Saved matching benchmark ({len(cand_npis)} candidate NPIs checked against CMS).")


def fetch_third_party_r3() -> None:
    print("[R3] Auditing OpenMedicare, Kaggle dataset, and GitHub reference...")
    r3_dir = OUT_DIR / "r3"
    r3_dir.mkdir(parents=True, exist_ok=True)

    for slug in ("downloads", "methodology", "about", "fraud"):
        url = f"https://www.openmedicare.us/{slug}"
        try:
            raw, _ = http_get(url, timeout=25, retries=2)
            (r3_dir / f"openmedicare_{slug}.html").write_bytes(raw)
        except Exception as exc:
            (r3_dir / f"openmedicare_{slug}_error.txt").write_text(str(exc))

    dl_html_path = r3_dir / "openmedicare_downloads.html"
    om_files = []
    if dl_html_path.exists():
        dl_html = dl_html_path.read_text(errors="replace")
        hrefs = sorted(set(re.findall(r'href=["\']([^"\']+\.(?:json|csv|zip|parquet))["\']', dl_html, flags=re.I)))
        for h in hrefs[:30]:
            furl = urllib.parse.urljoin("https://www.openmedicare.us/downloads", h)
            hd = http_size_probe(furl)
            entry = {"href": h, "url": furl, "head": hd}
            clen_s = hd.get("content-length", "0") or "0"
            if "content-range" in hd and "/" in hd["content-range"]:
                clen_s = hd["content-range"].split("/")[-1]
            clen = int(clen_s) if str(clen_s).isdigit() else 0
            if 0 < clen <= 5_000_000 or any(w in h.lower() for w in ("fraud", "watch", "ml", "risk", "excl")):
                try:
                    b, _ = http_get(furl, headers={"Range": "bytes=0-131071"}, timeout=25, retries=2)
                    fname = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(urllib.parse.urlparse(furl).path).name)
                    (r3_dir / f"om_sample_{fname}").write_bytes(b)
                    entry["sample_saved"] = f"om_sample_{fname}"
                except Exception as exc:
                    entry["sample_error"] = str(exc)
            om_files.append(entry)
    (r3_dir / "openmedicare_files_meta.json").write_text(json.dumps(om_files, indent=2))

    # The Kaggle archive is downloaded only for the one-off R3 audit (to show it is synthetic);
    # it is never used by the pipeline. See research/data_third_party.md §2.
    k_slug = "nudratabbas/healthcare-fraud-detection-dataset"
    try:
        k_html, _ = http_get(f"https://www.kaggle.com/datasets/{k_slug}", timeout=25, retries=2)
        (r3_dir / "kaggle_page.html").write_bytes(k_html)
    except Exception as exc:
        (r3_dir / "kaggle_page_error.txt").write_text(str(exc))

    try:
        k_zip, k_hdrs = http_get(f"https://www.kaggle.com/api/v1/datasets/download/{k_slug}", timeout=45, retries=2)
        (r3_dir / "kaggle_download.bin").write_bytes(k_zip)
        (r3_dir / "kaggle_download_headers.json").write_text(json.dumps(k_hdrs, indent=2))
    except Exception as exc:
        (r3_dir / "kaggle_download_error.txt").write_text(str(exc))

    try:
        gh_meta, _ = http_get("https://api.github.com/repos/venomez-viper/Healthcare-Fraud-Analytics", timeout=25, retries=2)
        (r3_dir / "github_ref_meta.json").write_bytes(gh_meta)
        gh_readme, _ = http_get(
            "https://raw.githubusercontent.com/venomez-viper/Healthcare-Fraud-Analytics/main/README.md", timeout=25, retries=2
        )
        (r3_dir / "github_ref_readme.md").write_bytes(gh_readme)
    except Exception as exc:
        (r3_dir / "github_ref_error.txt").write_text(str(exc))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fetch_cms_catalog_r1()
    cms_summary = probe_cms_csv_sizes()
    fetch_cms_samples_r1(cms_summary)
    fetch_taxonomy_crosswalk_r2()
    has_leie = fetch_leie_r2()
    fetch_nppes_and_matching_r2(cms_summary, has_leie)
    fetch_third_party_r3()
    print("[DONE] All R1-R3 validation artifacts fetched into", OUT_DIR)


if __name__ == "__main__":
    main()
