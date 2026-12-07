import html
import json
import re
import unicodedata
from pathlib import Path

RE_WS = re.compile(r"\s+")
VER_KEYS = frozenset((
    "versionStartIncluding",
    "versionStartExcluding",
    "versionEndIncluding",
    "versionEndExcluding",
))

VALID_BANDS = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}

def _fallback_band(rec: dict) -> str | None:
    metrics = rec.get("metrics") or {}
    if not isinstance(metrics, dict):
        return None
    for key in ("cvssMetricV31", "cvssMetricV40", "cvssMetricV30", "cvssMetricV2"):
        for m in metrics.get(key) or ():
            if isinstance(m, dict):
                band = str((m.get("cvssData") or {}).get("baseSeverity") or "").upper()
                if band in VALID_BANDS:
                    return band
    return None

def extract_features_like_step1(rec: dict) -> dict:
    en_val = next(
        (d["value"] for d in (rec.get("descriptions") or ()) if isinstance(d, dict) and d.get("lang") == "en" and d.get("value")),
        "",
    )
    desc = RE_WS.sub(" ", html.unescape(unicodedata.normalize("NFC", en_val))).strip()

    cpes, vendors, products, has_ver = set(), set(), set(), 0
    configs = rec.get("configurations") or ()
    for cfg in configs:
        if not isinstance(cfg, dict):
            continue
        for node in cfg.get("nodes") or ():
            if not isinstance(node, dict):
                continue
            for m in node.get("cpeMatch") or ():
                if not isinstance(m, dict):
                    continue
                if m.get("vulnerable", True):
                    uri = m.get("criteria") or ""
                    if uri:
                        cpes.add(uri)
                        parts = uri.split(":")
                        if len(parts) >= 5:
                            vendors.add(parts[3])
                            products.add(parts[4])
                    if not has_ver and VER_KEYS.intersection(m.keys()):
                        has_ver = 1

    for aff in rec.get("affected") or ():
        if not isinstance(aff, dict):
            continue
        for item in aff.get("affectedData") or ():
            if not isinstance(item, dict):
                continue
            if item.get("vendor"):
                vendors.add(str(item["vendor"]).lower())
            if item.get("product"):
                products.add(str(item["product"]).lower().replace(" ", "_"))
            for cpe_str in item.get("cpes") or ():
                if cpe_str:
                    cpes.add(str(cpe_str))

    p_cwe, s_cwe, all_cwes = None, None, set()
    for w in rec.get("weaknesses") or ():
        if not isinstance(w, dict):
            continue
        is_p = w.get("type") == "Primary"
        for d in w.get("description") or ():
            if isinstance(d, dict) and d.get("lang") == "en":
                v = str(d.get("value") or "").strip()
                if v.startswith("CWE-"):
                    all_cwes.add(v)
                    if is_p and not p_cwe:
                        p_cwe = v
                    elif not is_p and not s_cwe:
                        s_cwe = v

    refs = rec.get("references") or ()
    tags, r_srcs = set(), set()
    for r in refs:
        if not isinstance(r, dict):
            continue
        if r.get("source"):
            r_srcs.add(str(r["source"]))
        for t in r.get("tags") or ():
            tags.add(str(t).lower())

    src = str(rec.get("sourceIdentifier") or "unknown")
    words = desc.split()

    return {
        "id": rec.get("id", ""),
        "published": rec.get("published", ""),
        "lastModified": rec.get("lastModified", ""),
        "vulnStatus": rec.get("vulnStatus", ""),
        "target_severity": _fallback_band(rec),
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
        "audit_base_score": None,
        "audit_cna_disagreement": 0,
    }


def main(folder: str = ".") -> None:
    base = Path(folder)
    quarantine_path = base / "nvd_quarantine_log.jsonl"
    raw_path = base / "nvdcve_2026.jsonl"
    out_path = base / "nvd_quarantined_features.jsonl"

    quarantined_ids = set()
    with quarantine_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                cid = rec.get("id")
                if isinstance(cid, str) and cid.startswith("CVE-"):
                    quarantined_ids.add(cid)

    matched = 0
    with raw_path.open("r", encoding="utf-8", errors="replace") as src, out_path.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            raw = json.loads(line)
            if raw.get("id") in quarantined_ids:
                mapped = extract_features_like_step1(raw)
                dst.write(json.dumps(mapped, ensure_ascii=False) + "\n")
                matched += 1

    print(f"Quarantined CVE IDs: {len(quarantined_ids)} | Written: {matched} -> {out_path}")


if __name__ == "__main__":
    main("data")
    