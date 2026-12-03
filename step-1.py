#!/usr/bin/env python3
import html, json, math, re, unicodedata
from collections import Counter
from pathlib import Path

RE_CVE = re.compile(r"^CVE-\d{4}-\d{4,}$")
RE_WS = re.compile(r"\s+")
PLACEHOLDERS = ("** reject **", "** disputed **", "rejected reason:", "do not use this candidate number")

W_AV = {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.20}
W_AC = {"L": 0.77, "H": 0.44}
W_PR = {("U", "N"): 0.85, ("U", "L"): 0.62, ("U", "H"): 0.27, ("C", "N"): 0.85, ("C", "L"): 0.68, ("C", "H"): 0.50}
W_UI = {"N": 0.85, "R": 0.62}
W_CIA = {"N": 0.0, "L": 0.22, "H": 0.56}
VER_KEYS = frozenset(("versionStartIncluding", "versionStartExcluding", "versionEndIncluding", "versionEndExcluding"))


def verify_cvss31(vec: str, score: float, band: str) -> str | None:
    """Returns None if valid, else the specific Table I Label/Vector quarantine code."""
    if not vec.startswith("CVSS:3.1/"):
        return "ERR_LABEL_SYNTAX"
    m = dict(p.split(":", 1) for p in vec.split("/")[1:] if ":" in p)
    try:
        s = m["S"]
        iss = 1.0 - (1.0 - W_CIA[m["C"]]) * (1.0 - W_CIA[m["I"]]) * (1.0 - W_CIA[m["A"]])
        imp = 6.42 * iss if s == "U" else 7.52 * (iss - 0.029) - 3.25 * ((iss - 0.02) ** 15)
        exp = 8.22 * W_AV[m["AV"]] * W_AC[m["AC"]] * W_PR[(s, m["PR"])] * W_UI[m["UI"]]
        raw = 0.0 if imp <= 0 else min((imp + exp) if s == "U" else 1.08 * (imp + exp), 10.0)
    except KeyError:
        return "ERR_LABEL_SYNTAX"

    n = round(raw * 100000)
    calc = (n / 100000.0) if (n % 10000 == 0) else ((math.floor(n / 10000) + 1) / 10.0)
    expected_band = "NONE" if calc == 0.0 else "LOW" if calc < 4.0 else "MEDIUM" if calc < 7.0 else "HIGH" if calc < 9.0 else "CRITICAL"

    if abs(calc - score) > 1e-6:
        return "ERR_VECTOR_COHERENCE"
    if expected_band != band:
        return "ERR_LABEL_COHERENCE"
    return None


def process_instance(rec: dict) -> tuple[dict | None, str | None]:
    # 1. Identity, Status & Temporal Gates
    cid = rec.get("id", "")
    if not isinstance(cid, str) or not RE_CVE.match(cid):
        return None, "ERR_IDENTITY"
    if rec.get("vulnStatus") == "Rejected":
        return None, "ERR_STATUS_REJECTED"

    pub, mod = rec.get("published", ""), rec.get("lastModified", "")
    if not pub or not mod or pub > mod:
        return None, "ERR_TEMPORAL"

    # 2. Label Syntax, Coherence & Vector Coherence Gates (NVD Primary CVSS v3.1 only)
    v31_list = rec.get("metrics", {}).get("cvssMetricV31", ())
    prim = next((m for m in v31_list if m.get("type") == "Primary" and m.get("source") == "nvd@nist.gov"), None)
    if prim is None:
        return None, "ERR_NO_PRIMARY_V31"

    cvss = prim.get("cvssData", {})
    try:
        score = float(cvss["baseScore"])
    except (KeyError, TypeError, ValueError):
        return None, "ERR_LABEL_SYNTAX"

    band = str(cvss.get("baseSeverity", "")).upper()
    if not (0.0 <= score <= 10.0):
        return None, "ERR_LABEL_COHERENCE"
    if score == 0.0 or band == "NONE":
        return None, "ERR_OUT_OF_SCOPE_NONE"

    cvss_err = verify_cvss31(cvss.get("vectorString", ""), score, band)
    if cvss_err:
        return None, cvss_err

    # 3. Description Gate & Conservative Normalization
    en_val = next((d["value"] for d in rec.get("descriptions", ()) if d.get("lang") == "en" and d.get("value")), "")
    if not en_val:
        return None, "ERR_DESCRIPTION"
    desc = RE_WS.sub(" ", html.unescape(unicodedata.normalize("NFC", en_val))).strip()
    if not desc or any(p in desc.lower() for p in PLACEHOLDERS):
        return None, "ERR_DESCRIPTION"

    # 4. Leak-Free Metadata Extraction (Zero CVSS vectors/scores emitted)
    cpes, vendors, products, has_ver = set(), set(), set(), 0
    configs = rec.get("configurations", ())
    for cfg in configs:
        for node in cfg.get("nodes", ()):
            for m in node.get("cpeMatch", ()):
                if m.get("vulnerable", True):
                    uri = m.get("criteria", "")
                    if uri:
                        cpes.add(uri)
                        parts = uri.split(":")
                        if len(parts) >= 5:
                            vendors.add(parts[3])
                            products.add(parts[4])
                    if not has_ver and VER_KEYS.intersection(m.keys()):
                        has_ver = 1

    for aff in rec.get("affected", ()):
        for item in aff.get("affectedData", ()):
            if item.get("vendor"):
                vendors.add(item["vendor"].lower())
            if item.get("product"):
                products.add(item["product"].lower().replace(" ", "_"))
            cpes.update(item.get("cpes", ()))

    p_cwe, s_cwe, all_cwes = None, None, set()
    for w in rec.get("weaknesses", ()):
        is_p = w.get("type") == "Primary"
        for d in w.get("description", ()):
            if d.get("lang") == "en":
                v = d.get("value", "").strip()
                if v.startswith("CWE-"):
                    all_cwes.add(v)
                    if is_p and not p_cwe:
                        p_cwe = v
                    elif not is_p and not s_cwe:
                        s_cwe = v

    refs = rec.get("references", ())
    tags, r_srcs = set(), set()
    for r in refs:
        if r.get("source"):
            r_srcs.add(r["source"])
        tags.update(t.lower() for t in r.get("tags", ()))

    src = rec.get("sourceIdentifier", "unknown")
    words = desc.split()

    return {
        "id": cid,
        "published": pub,
        "lastModified": mod,
        "vulnStatus": rec.get("vulnStatus", ""),
        "target_severity": band,
        "description_en": desc,
        "desc_char_len": len(desc),
        "desc_word_count": len(words),
        "flag_short_desc": int(len(words) < 10),
        "source_identifier": src,
        "is_vuldb_cna": int("vuldb.com" in src),
        "is_github_cna": int("github.com" in src),
        "num_vulnerable_cpe": len(cpes),
        "num_affected_vendors": len(vendors),
        "num_affected_products": len(products),
        "has_cpe_version_range": has_ver,
        "is_configurations_empty": int(len(configs) == 0),
        "cwe_primary": p_cwe or s_cwe or "CWE-MISSING",
        "num_cwes": len(all_cwes),
        "has_primary_cwe": int(p_cwe is not None),
        "num_references": len(refs),
        "num_ref_sources": len(r_srcs),
        "ref_tag_exploit": int("exploit" in tags),
        "ref_tag_patch": int("patch" in tags),
        "ref_tag_vendor_advisory": int("vendor advisory" in tags),
        "ref_tag_third_party": int("third party advisory" in tags),
        "ref_tag_issue_tracking": int("issue tracking" in tags),
        "ref_tag_release_notes": int("release notes" in tags),
        "audit_base_score": score,
        "audit_cna_disagreement": int(any(m.get("cvssData", {}).get("baseSeverity", "").upper() != band for m in v31_list if m.get("type") == "Secondary")),
    }, None


def run(in_path: Path, clean_path: Path, quar_path: Path) -> None:
    stats = Counter()
    seen_ids = set()

    with in_path.open("r", encoding="utf-8", errors="replace") as f_in, \
         clean_path.open("w", encoding="utf-8") as f_clean, \
         quar_path.open("w", encoding="utf-8") as f_quar:

        for idx, line in enumerate(f_in, 1):
            line = line.strip()
            if not line:
                continue
            stats["total_lines"] += 1

            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                stats["ERR_MALFORMED_JSON"] += 1
                f_quar.write(json.dumps({"line": idx, "reason": "ERR_MALFORMED_JSON", "err": str(e)}) + "\n")
                continue

            cid = rec.get("id", "")
            if cid in seen_ids:
                stats["ERR_DUPLICATE_ID"] += 1
                f_quar.write(json.dumps({"id": cid, "reason": "ERR_DUPLICATE_ID"}) + "\n")
                continue
            if cid:
                seen_ids.add(cid)

            out, reason = process_instance(rec)
            if reason:
                stats[reason] += 1
                f_quar.write(json.dumps({"id": cid or f"LINE_{idx}", "reason": reason}) + "\n")
            else:
                stats["valid_clean"] += 1
                stats[f"class_{out['target_severity']}"] += 1
                f_clean.write(json.dumps(out, ensure_ascii=False) + "\n")

    for k, v in sorted(stats.items()):
        print(f"{k:<28}: {v:,}")


if __name__ == "__main__":
    INPUT_FILE = Path(r"C:\Users\Anand Raj\OneDrive\Desktop\Masters - Data Mining\project\convert.jsonl")  # <-- Replace with your 72k file path
    run(INPUT_FILE, Path("nvd_clean_feature_store.jsonl"), Path("nvd_quarantine_log.jsonl"))