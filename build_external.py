"""
build_external.py  --  builds external.parquet, the one extra data file, from SEC EDGAR.

Every field comes from one dated SEC filing per company (its "evidence filing"):
  * 2025 / 2026 listings : the first public S-1 or F-1 that carries an SEC header with the
                           review office, filed before the listing date (so before the IPO);
  * established stocks   : the latest 10-K / 20-F / 40-F filed on or before 2 March 2026.
From that filing's SEC header (the "-index-headers.html" page, frozen when the filing was
accepted) it records, as filed: SIC code, SEC review office ("ORGANIZATION NAME"), state of
incorporation and fiscal year end, plus the form, filing date, accession number and link.
No later EDGAR snapshot is used, and no language model is involved.

SEC fair-access rules: a User-Agent with name + email, below 10 requests per second.
Run:  python build_external.py        (needs requests + pandas + pyarrow; ~5 minutes)
"""
import html
import re
import time
import requests
import pandas as pd

HEAD = {"User-Agent": "Krrish Singhania Krrish.s.ug24@plaksha.edu.in", "Accept-Encoding": "gzip, deflate"}
CUTOFF = "2026-03-02"
PAUSE = 0.15   # well below 10 requests per second


def get(url):
    for attempt in range(4):
        r = requests.get(url, headers=HEAD, timeout=30)
        if r.status_code == 200:
            time.sleep(PAUSE)
            return r
        time.sleep(2 * (attempt + 1))
    r.raise_for_status()


def filings(cik, need_old):
    j = get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json").json()
    rec = j["filings"]["recent"]
    rows = list(zip(rec["form"], rec["filingDate"], rec["accessionNumber"]))
    if need_old:   # a listing's first S-1/F-1 may sit on an older filing page
        for extra in j["filings"].get("files", []):
            e = get("https://data.sec.gov/submissions/" + extra["name"]).json()
            rows += list(zip(e["form"], e["filingDate"], e["accessionNumber"]))
    return rows


def header_fields(cik, adsh):
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{adsh.replace('-', '')}/{adsh}-index-headers.html"
    text = get(url).text
    # a filing can list several filers; keep the block of this company
    blocks = re.split(r"FILER:", text)
    block = next((b for b in blocks if re.search(rf"CENTRAL INDEX KEY:\s*0*{int(cik)}\b", b)), text)

    def field(pattern):
        m = re.search(pattern, block)
        return html.unescape(m.group(1)).strip() if m else ""
    return dict(sic=field(r"STANDARD INDUSTRIAL CLASSIFICATION:.*?\[(\d{4})\]"),
                sic_desc=field(r"STANDARD INDUSTRIAL CLASSIFICATION:\s*([^\[\n]+)"),
                sec_office=field(r"ORGANIZATION NAME:\s*([^\n<]+)"),
                state_inc=field(r"STATE OF INCORPORATION:\s*([^\n<]+)"),
                fye=field(r"FISCAL YEAR END:\s*(\d{4})"),
                filed_as_of=field(r"FILED AS OF DATE:\s*(\d{8})"))


def evidence(r):
    """dated evidence filing + its header fields for one company"""
    listing = r.listing_date if isinstance(r.listing_date, str) else ""
    rows = filings(r.sec_cik, need_old=(r.status != "established"))
    if r.status == "established":
        cands = sorted([(d, f, a) for f, d, a in rows if f in ("10-K", "20-F", "40-F") and d <= CUTOFF], reverse=True)
    else:   # oldest first; S-1/A and F-1/A only as a fallback for a header without the office
        cands = sorted([(d, f, a) for f, d, a in rows if f in ("S-1", "F-1") and d < listing]) + \
                sorted([(d, f, a) for f, d, a in rows if f in ("S-1/A", "F-1/A") and d < listing])
    for d, f, a in cands:
        h = header_fields(r.sec_cik, a)
        if h["sec_office"] and h["sic"]:
            url = f"https://www.sec.gov/Archives/edgar/data/{int(r.sec_cik)}/{a.replace('-', '')}/{a}-index.htm"
            return dict(ev_form=f, ev_date=d, ev_accession=a, ev_url=url, **h)
    return {}


def main():
    c = pd.read_csv("data/companies.csv", dtype={"listing_date": str})
    out = []
    for _, r in c.iterrows():
        rec = dict(stock_id=r.stock_id, sec_cik=int(r.sec_cik), company_name=r.company_name, **evidence(r))
        out.append(rec)
        print(r.stock_id, rec.get("ev_form"), rec.get("ev_date"), rec.get("sic"), rec.get("sec_office"), flush=True)
    e = pd.DataFrame(out)
    missing = e.sec_office.isna() | (e.sec_office == "")
    if missing.any():
        print("no dated header with an office for:", list(e.stock_id[missing]))
    e.to_parquet("external.parquet", index=False)
    print("wrote external.parquet", e.shape)


if __name__ == "__main__":
    main()
