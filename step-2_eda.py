#!/usr/bin/env python3
import hashlib, json, math
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

NUM_COLS = (
    "desc_char_len", "desc_word_count", "num_vulnerable_cpe",
    "num_affected_vendors", "num_affected_products", "num_cwes",
    "num_references", "num_ref_sources"
)


def calc_robust_stats(vals: list[int]) -> dict:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return {}
    med = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0
    q25, q75 = s[int(n * 0.25)], s[int(n * 0.75)]
    iqr = float(q75 - q25)

    abs_devs = sorted(abs(x - med) for x in s)
    mad = abs_devs[n // 2] if n % 2 else (abs_devs[n // 2 - 1] + abs_devs[n // 2]) / 2.0

    iqr_fence = q75 + 1.5 * iqr
    out_iqr = sum(1 for x in s if x > iqr_fence)
    out_z = sum(1 for x in s if (0.6745 * abs(x - med) / mad if mad > 0 else abs(x - med)) > 3.5)

    return {"median": med, "IQR": iqr, "MAD": mad, "max": s[-1], "out_IQR": out_iqr, "out_modZ": out_z}


def spearman_high_pairs(col_data: dict[str, list[int]], threshold: float = 0.85) -> list[tuple]:
    """Computes pairwise Spearman rank correlation on numeric columns without numpy/pandas."""
    ranks = {}
    n = len(next(iter(col_data.values())))
    if n < 2:
        return []

    for col, vals in col_data.items():
        indexed = sorted(enumerate(vals), key=lambda x: x[1])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j < n - 1 and indexed[j][1] == indexed[j + 1][1]:
                j += 1
            avg_rank = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[indexed[k][0]] = avg_rank
            i = j + 1
        mean_r = (n + 1) / 2.0
        centered = [x - mean_r for x in r]
        norm = math.sqrt(sum(x * x for x in centered))
        ranks[col] = (centered, norm)

    pairs = []
    cols = list(col_data.keys())
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c1, n1 = ranks[cols[i]]
            c2, n2 = ranks[cols[j]]
            if n1 > 0 and n2 > 0:
                rho = abs(sum(a * b for a, b in zip(c1, c2)) / (n1 * n2))
                if rho > threshold:
                    pairs.append((cols[i], cols[j], round(rho, 3)))
    return pairs


def make_tracker() -> dict:
    return {
        "n": 0,
        "classes": Counter(),
        "flags": Counter(),
        "nums": {c: [] for c in NUM_COLS},
        "desc_hashes": Counter(),
    }


def update_tracker(t: dict, rec: dict) -> None:
    t["n"] += 1
    t["classes"][rec["target_severity"]] += 1
    if rec["cwe_primary"] == "CWE-MISSING":
        t["flags"]["missing_cwe"] += 1
    if rec["is_configurations_empty"]:
        t["flags"]["empty_cfg"] += 1
    if rec["flag_short_desc"]:
        t["flags"]["short_desc"] += 1
    if rec["audit_cna_disagreement"]:
        t["flags"]["cna_disagreed"] += 1

    for c in NUM_COLS:
        t["nums"][c].append(rec[c])

    # 8-byte digest keeps memory tiny while tracking exact duplicate descriptions
    h = hashlib.blake2b(rec["description_en"].lower().encode("utf-8"), digest_size=8).digest()
    t["desc_hashes"][h] += 1


def summarize_tracker(t: dict, title: str) -> dict:
    n = t["n"]
    print(f"\n{'='*62}\n{title} (N = {n:,})\n{'='*62}")

    print("\n[1] Target Class Distribution:")
    for b in ("LOW", "MEDIUM", "HIGH", "CRITICAL"):
        c = t["classes"][b]
        print(f"  {b:<10}: {c:>7,} ({c / n * 100 if n else 0:>5.2f}%)")

    print("\n[2] Missingness & Anomaly Flags:")
    for k in ("missing_cwe", "empty_cfg", "short_desc", "cna_disagreed"):
        c = t["flags"][k]
        print(f"  {k:<16}: {c:>7,} ({c / n * 100 if n else 0:>5.2f}%)")

    print("\n[3] Non-Parametric Profile (Median, IQR, MAD, Outliers):")
    print(f"  {'Feature':<22} {'Med':>6} {'IQR':>6} {'MAD':>6} {'Max':>7} {'Out_IQR':>8} {'Out_Z':>7}")
    stat_summary = {}
    for c in NUM_COLS:
        st = calc_robust_stats(t["nums"][c])
        stat_summary[c] = st
        print(f"  {c:<22} {st['median']:>6.1f} {st['IQR']:>6.1f} {st['MAD']:>6.1f} {st['max']:>7} {st['out_IQR']:>8,} {st['out_modZ']:>7,}")

    high_corr = spearman_high_pairs(t["nums"])
    dup_clusters = sum(1 for cnt in t["desc_hashes"].values() if cnt > 1)
    dup_rows = sum(cnt for cnt in t["desc_hashes"].values() if cnt > 1)
    print(f"\n[4] Redundancy & Duplicate Descriptions:")
    print(f"  High Spearman (>0.85) : {high_corr if high_corr else 'None'}")
    print(f"  Duplicate Desc Rows   : {dup_rows:,} across {dup_clusters:,} clusters")

    return {
        "n_rows": n,
        "classes": dict(t["classes"]),
        "flags": dict(t["flags"]),
        "robust_stats": stat_summary,
        "high_corr_pairs": high_corr,
        "duplicate_desc_rows": dup_rows,
        "duplicate_desc_clusters": dup_clusters,
    }


def run_eda(clean_path: Path, report_path: Path, train_ratio: float = 0.80, buffer_days: int = 60) -> None:
    # Lightweight scan of ISO timestamps only to establish chronological cutoff + buffer gap
    pub_dates = []
    with clean_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                pub_dates.append(json.loads(line)["published"])

    pub_dates.sort()
    cutoff_str = pub_dates[int(len(pub_dates) * train_ratio)]
    cutoff_dt = datetime.fromisoformat(cutoff_str.replace("Z", "+00:00"))
    test_start_str = (cutoff_dt + timedelta(days=buffer_days)).isoformat()

    global_t = make_tracker()
    train_t = make_tracker()
    test_count = 0
    buffer_count = 0

    # Single-pass streaming EDA (Pass 1: Global | Pass 2: Train-Only)
    with clean_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            update_tracker(global_t, rec)

            pub = rec["published"]
            if pub <= cutoff_str:
                update_tracker(train_t, rec)
            elif pub >= test_start_str:
                test_count += 1
            else:
                buffer_count += 1

    print(f"Date Span    : {pub_dates[0][:10]} -> {pub_dates[-1][:10]}")
    print(f"Train Cutoff : {cutoff_str[:10]} | Buffer ({buffer_days}d): {buffer_count:,} dropped | Test Start: {test_start_str[:10]} (N = {test_count:,})")

    report = {
        "date_min": pub_dates[0][:10],
        "date_max": pub_dates[-1][:10],
        "train_cutoff": cutoff_str[:10],
        "test_start": test_start_str[:10],
        "buffer_days": buffer_days,
        "buffer_dropped": buffer_count,
        "test_holdout_n": test_count,
        "pass_1_global": summarize_tracker(global_t, "PASS 1: GLOBAL AUDIT"),
        "pass_2_train_only": summarize_tracker(train_t, "PASS 2: TRAIN-ONLY FOLD"),
    }

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {report_path}")


if __name__ == "__main__":
    CLEAN_FILE = Path(r"C:\Users\Anand Raj\OneDrive\Desktop\Masters - Data Mining\project\nvd_clean_feature_store.jsonl")  # <-- Output from Step 1
    run_eda(CLEAN_FILE, Path("nvd_eda_report.json"), train_ratio=0.80, buffer_days=60)