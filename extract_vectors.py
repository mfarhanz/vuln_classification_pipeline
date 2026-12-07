"""Step 1: pull the NVD-primary CVSS v3.1 vector for every CVE in the feature store.

The vectors are used ONLY as training targets (never as model inputs).

Usage:
  git clone --depth 1 --filter=blob:none --sparse https://github.com/fkie-cad/nvd-json-data-feeds feeds
  git -C feeds sparse-checkout set CVE-2026
  python extract_vectors.py --feeds feeds --features data/nvd_clean_feature_store.jsonl --out data/vectors.csv
"""
import argparse, json, os
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feeds", required=True, help="root of the cloned nvd-json-data-feeds repo")
    ap.add_argument("--features", required=True, help="nvd_clean_feature_store.jsonl")
    ap.add_argument("--out", default="data/vectors.csv")
    a = ap.parse_args()

    ids = pd.read_json(a.features, lines=True)[["id", "target_severity", "audit_base_score"]]
    rows, missing = [], 0
    for r in ids.itertuples():
        _, year, num = r.id.split("-")
        path = os.path.join(a.feeds, f"CVE-{year}", f"CVE-{year}-{num[:-2].zfill(2)}xx", r.id + ".json")
        try:
            with open(path) as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            missing += 1
            continue
        vec = None
        for m in (d.get("metrics") or {}).get("cvssMetricV31", []):
            if m.get("type") == "Primary" and m.get("source") == "nvd@nist.gov":
                vec = (m["cvssData"]["vectorString"], m["cvssData"]["baseScore"])
        rows.append((r.id, vec[0] if vec else None, vec[1] if vec else None, r.target_severity, r.audit_base_score))
    out = pd.DataFrame(rows, columns=["id", "vector", "score", "target", "audit"])
    out.to_csv(a.out, index=False)
    print(f"files missing: {missing} | rows: {len(out)} | with primary v3.1 vector: {out.vector.notna().sum()} "
          f"| score == audit_base_score: {(out.score == out.audit).mean():.4f}")


if __name__ == "__main__":
    main()
