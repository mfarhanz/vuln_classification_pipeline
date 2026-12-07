"""Deployment step: fit once, save a model bundle, score new CVE records.

  Train (all labelled data):
    python nvd_deploy.py train --features data/nvd_clean_feature_store.jsonl --vectors data/vectors.csv --model model.joblib
  Train with a held-out future slice, to check the saved model before trusting it:
    python nvd_deploy.py train ... --holdout           # also writes holdout_test.jsonl
    python nvd_deploy.py score --model model.joblib --input data/holdout_test.jsonl --out results/scored.csv
  Score new records (same columns as the feature store; no label needed):
    python nvd_deploy.py score --model model.joblib --input new_records.jsonl --out results/scored.csv

SECURITY: the bundle is a pickle (joblib). Only load bundles you created yourself.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

import nvd_pipeline as P

REQUIRED = ["description_en", "cwe_primary", "source_identifier"] + P.META


# ----------------------------------------------------------------------------- train
def train(a):
    df = P.load(a.features, a.vectors)
    P.check_formula(df)
    vals, bands, index = P.build_combos(df)
    if a.holdout:
        fit_df, held = P.time_split(df, a.test_frac, a.gap)
        held.drop(columns=["vector"]).to_json("data/holdout_test.jsonl", orient="records", lines=True)
        print(f"[train] holdout mode: fitting on {len(fit_df)} records, {len(held)} kept aside in holdout_test.jsonl")
    else:
        fit_df = df
        print(f"[train] fitting on all {len(fit_df)} labelled records")

    # out-of-fold predictions (strictly forward in time) -> stacker training data, blend weights, LOW threshold
    blocks = np.array_split(np.arange(len(fit_df)), a.blocks)
    F, B, Y, blk = [], [], [], []
    for i in range(1, a.blocks):
        ref, tgt = fit_df.iloc[np.concatenate(blocks[:i])], fit_df.iloc[blocks[i]]
        F.append(P.base_features(ref, tgt)); B.append(P.metric_route(ref, tgt, vals, bands, index))
        Y.append(np.asarray(tgt.target_severity.tolist())); blk.append(np.full(len(tgt), i))
        print(f"[train] out-of-fold block {i} done", flush=True)
    Ftr = {k: np.vstack([f[k] for f in F]) for k in F[0]}
    Y, Btr, blk = np.concatenate(Y), np.vstack(B), np.concatenate(blk)
    XC = np.hstack([Ftr[k] for k in "AMCN"])

    Coof = np.zeros((len(Y), 4))
    first_w = max(2, a.blocks - 2)
    for b in range(first_w, a.blocks):
        m = P.tree_stack().fit(XC[blk < b], Y[blk < b]); Coof[blk == b] = P.aligned(m, m.predict_proba(XC[blk == b]))
    wm = blk >= first_w
    Ps = [Ftr["A"][wm], Btr[wm], Coof[wm]]
    yi = np.array([list(P.CLS).index(c) for c in Y[wm]])
    grid = [(i / 10, j / 10, (10 - i - j) / 10) for i in range(11) for j in range(11 - i)]
    best = min(grid, key=lambda w: P.log_loss(yi, np.clip(sum(wi * p for wi, p in zip(w, Ps)), 1e-6, 1), labels=[0, 1, 2, 3]))
    w = 0.7 * np.array(best) + 0.3 / 3
    print(f"[train] blend weights A/B/C = {np.round(w, 2)}")

    # final models on ALL labelled data
    print("[train] fitting final models ...", flush=True)
    bundle = dict(
        bf=P.BaseFeatures().fit(fit_df),
        mr=P.MetricRoute(vals, bands, index).fit(fit_df),
        stack=P.tree_stack().fit(XC, Y),
        weights=w,
        low_threshold=float(np.quantile(Btr[:, 0], 1 - a.low_frac)),   # fixed cut on P(LOW), so single records can be scored
        auto_confidence=a.auto_confidence,
        meta=dict(n_fit=len(fit_df), first_date=str(fit_df.published.min()), last_date=str(fit_df.published.max()),
                  low_frac=a.low_frac, holdout=bool(a.holdout)),
    )
    joblib.dump(bundle, a.model, compress=3)
    print(f"[train] saved {a.model} | LOW threshold on P(LOW) = {bundle['low_threshold']:.4f}")


# ----------------------------------------------------------------------------- score
def score_records(bundle, d):
    missing = [c for c in REQUIRED if c not in d]
    if missing:
        raise ValueError(f"input is missing required columns: {missing}")
    d = d.reset_index(drop=True)
    F = bundle["bf"].transform(d)
    Bp = bundle["mr"].predict(d)
    XC = np.hstack([F[k] for k in "AMCN"])
    Cp = P.aligned(bundle["stack"], bundle["stack"].predict_proba(XC))
    w = bundle["weights"]
    P4 = w[0] * F["A"] + w[1] * Bp + w[2] * Cp
    p3 = np.column_stack([P4[:, 0] + P4[:, 1], P4[:, 2], P4[:, 3]])          # stage 1: LOW merged into MEDIUM
    stage1 = np.array(["MEDIUM", "HIGH", "CRITICAL"])[p3.argmax(1)]
    conf = p3.max(1)
    low_score = Bp[:, 0]
    flag = low_score >= bundle["low_threshold"]                                # stage 2: LOW check
    final = np.where(flag, "LOW", stage1)
    action = np.where(flag, "REVIEW: possible LOW",
                      np.where(conf >= bundle["auto_confidence"], "AUTO", "REVIEW: low confidence"))
    out = pd.DataFrame({"id": d["id"] if "id" in d else np.arange(len(d)),
                        "predicted_class": final, "stage1_class": stage1, "confidence": np.round(conf, 3),
                        "p_medium_or_below": np.round(p3[:, 0], 3), "p_high": np.round(p3[:, 1], 3),
                        "p_critical": np.round(p3[:, 2], 3), "p_low_check": np.round(low_score, 4), "action": action})
    return out

def _print_ascii_table(headers, rows):
    widths = [len(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(str(cell)))
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    fmt = "| " + " | ".join(f"{str(c):<{widths[i]}}" for i, c in enumerate(headers)) + " |"
    print(sep)
    print(fmt)
    print(sep)
    for r in rows:
        print("| " + " | ".join(f"{str(c):<{widths[i]}}" for i, c in enumerate(r)) + " |")
    print(sep)


def score(a):
    bundle = joblib.load(a.model)
    d = pd.read_json(a.input, lines=True)
    out = score_records(bundle, d)
    out.to_csv(a.out, index=False)
    print(f"[score] {len(out)} records -> {a.out}")

    action_counts = out["action"].value_counts().to_dict()
    _print_ascii_table(
        ["Action", "Count", "Share"],
        [
            [k, v, f"{v / max(len(out), 1):.1%}"]
            for k, v in action_counts.items()
        ],
    )

    eval_report = {
        "scored_records": int(len(out)),
        "output_csv": a.out,
        "action_counts": {k: int(v) for k, v in action_counts.items()},
        "labeled_eval": None,
    }

    if "target_severity" in d:
        valid = d["target_severity"].isin(["LOW", "MEDIUM", "HIGH", "CRITICAL"]).values
        if valid.any():
            y = d.loc[valid, "target_severity"].values
            pred = out.loc[valid, "predicted_class"].values
            s1_pred = out.loc[valid, "stage1_class"].values
            auto = (out.loc[valid, "action"] == "AUTO").values

            acc_4 = float(accuracy_score(y, pred))
            mf1_4 = float(f1_score(y, pred, average="macro", zero_division=0))
            y3 = np.where(y == "LOW", "MEDIUM", y)
            acc_3 = float(accuracy_score(y3, s1_pred))
            mf1_3 = float(f1_score(y3, s1_pred, average="macro", zero_division=0))
            auto_acc = float(accuracy_score(y3[auto], s1_pred[auto])) if auto.any() else None

            classes = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
            p_4 = precision_score(y, pred, labels=classes, average=None, zero_division=0)
            r_4 = recall_score(y, pred, labels=classes, average=None, zero_division=0)
            f1_4 = f1_score(y, pred, labels=classes, average=None, zero_division=0)

            classes_3 = ["MEDIUM", "HIGH", "CRITICAL"]
            p_3 = precision_score(y3, s1_pred, labels=classes_3, average=None, zero_division=0)
            r_3 = recall_score(y3, s1_pred, labels=classes_3, average=None, zero_division=0)
            f1_3 = f1_score(y3, s1_pred, labels=classes_3, average=None, zero_division=0)

            fl = (pred == "LOW")
            low_n = int((y == "LOW").sum())
            low_prec = float(np.mean(y[fl] == "LOW")) if fl.any() else None
            low_rec = float(fl[y == "LOW"].mean()) if low_n > 0 else None

            print("\n[eval] Overall Summary (labelled subset)")
            _print_ascii_table(
                ["Metric", "Value"],
                [
                    ["Labeled rows evaluated", f"{int(valid.sum())} / {len(out)}"],
                    ["4-class accuracy", f"{acc_4:.3f}"],
                    ["4-class macro-F1", f"{mf1_4:.3f}"],
                    ["3-class accuracy", f"{acc_3:.3f}"],
                    ["3-class macro-F1", f"{mf1_3:.3f}"],
                    ["AUTO share", f"{auto.mean():.1%}"],
                    ["AUTO accuracy (3-class)", f"{auto_acc:.3f}" if auto_acc is not None else "n/a"],
                    ["LOW flagged", int(fl.sum())],
                    ["LOW precision", f"{low_prec:.3f}" if low_prec is not None else "n/a"],
                    ["LOW recall", f"{low_rec:.3f} ({low_n} LOW)" if low_rec is not None else f"n/a (0 LOW)"],
                ],
            )

            print("\n[eval] 4-Class Breakdown (predicted_class vs target_severity)")
            _print_ascii_table(
                ["Class", "Support", "Pred Count", "Precision", "Recall", "F1"],
                [
                    [
                        c,
                        int((y == c).sum()),
                        int((pred == c).sum()),
                        f"{p_4[i]:.3f}",
                        f"{r_4[i]:.3f}",
                        f"{f1_4[i]:.3f}",
                    ]
                    for i, c in enumerate(classes)
                ],
            )

            print("\n[eval] Stage-1 3-Class Breakdown (LOW merged into MEDIUM)")
            _print_ascii_table(
                ["Class", "Support", "Pred Count", "Precision", "Recall", "F1"],
                [
                    [
                        c,
                        int((y3 == c).sum()),
                        int((s1_pred == c).sum()),
                        f"{p_3[i]:.3f}",
                        f"{r_3[i]:.3f}",
                        f"{f1_3[i]:.3f}",
                    ]
                    for i, c in enumerate(classes_3)
                ],
            )

            eval_report["labeled_eval"] = {
                "n_valid": int(valid.sum()),
                "overall": {
                    "acc_4class": round(acc_4, 4),
                    "macro_f1_4class": round(mf1_4, 4),
                    "acc_3class": round(acc_3, 4),
                    "macro_f1_3class": round(mf1_3, 4),
                    "auto_share": round(float(auto.mean()), 4),
                    "auto_acc_3class": round(auto_acc, 4) if auto_acc is not None else None,
                    "low_flagged": int(fl.sum()),
                    "low_precision": round(low_prec, 4) if low_prec is not None else None,
                    "low_recall": round(low_rec, 4) if low_rec is not None else None,
                    "low_support": low_n,
                },
                "per_class_4class": {
                    c: {
                        "support": int((y == c).sum()),
                        "pred_count": int((pred == c).sum()),
                        "precision": round(float(p_4[i]), 4),
                        "recall": round(float(r_4[i]), 4),
                        "f1": round(float(f1_4[i]), 4),
                    }
                    for i, c in enumerate(classes)
                },
                "per_class_3class": {
                    c: {
                        "support": int((y3 == c).sum()),
                        "pred_count": int((s1_pred == c).sum()),
                        "precision": round(float(p_3[i]), 4),
                        "recall": round(float(r_3[i]), 4),
                        "f1": round(float(f1_3[i]), 4),
                    }
                    for i, c in enumerate(classes_3)
                },
            }

    metrics_path = str(Path(a.out).with_suffix(".metrics.json"))
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(eval_report, fh, indent=2)
    print(f"[eval] wrote metrics -> {metrics_path}")

def score_0(a):
    bundle = joblib.load(a.model)
    d = pd.read_json(a.input, lines=True)
    out = score_records(bundle, d)
    out.to_csv(a.out, index=False)
    print(f"[score] {len(out)} records -> {a.out}")
    print(out.action.value_counts().to_string())
    classes = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    if "target_severity" in d:            # evaluation when labels are present
        valid = d["target_severity"].isin(classes)
        if valid.any():
            y = d.loc[valid, "target_severity"].values
            pred = out.loc[valid, "predicted_class"].values
            s1_pred = out.loc[valid, "stage1_class"].values
            auto = (out.loc[valid, "action"] == "AUTO").values
            classes = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
            p_cls = precision_score(y, pred, labels=classes, average=None, zero_division=0)
            r_cls = recall_score(y, pred, labels=classes, average=None, zero_division=0)
            per_cls = {
                c: {"precision": round(float(p), 3), "recall": round(float(r), 3)}
                for c, p, r in zip(classes, p_cls, r_cls)
            }
            print(f"[eval] per-class (4-class): {per_cls}")
            print(f"[eval] 4-class accuracy {accuracy_score(y, pred):.3f} | macro-F1 {f1_score(y, pred, average='macro'):.3f}")
            y3 = np.where(y == "LOW", "MEDIUM", y)
            print(f"[eval] 3-class accuracy {accuracy_score(y3, s1_pred):.3f}")
            if auto.any():
                print(f"[eval] AUTO-scored: {auto.mean():.0%} of records, accuracy {accuracy_score(y3[auto], s1_pred[auto]):.3f}")
            fl = (pred == "LOW")
            low_n = int((y == "LOW").sum())
            low_rec = f"{fl[y == 'LOW'].mean():.3f}" if low_n > 0 else "nan"
            print(f"[eval] LOW flagged {fl.sum()} | LOW precision {np.mean(y[fl] == 'LOW') if fl.any() else float('nan'):.3f} "
                f"| LOW recall {low_rec} ({low_n} LOW records)")


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--features", required=True); t.add_argument("--vectors", required=True)
    t.add_argument("--model", default="model.joblib"); t.add_argument("--holdout", action="store_true")
    t.add_argument("--test-frac", type=float, default=0.3); t.add_argument("--gap", type=int, default=300)
    t.add_argument("--blocks", type=int, default=5); t.add_argument("--low-frac", type=float, default=0.02)
    t.add_argument("--auto-confidence", type=float, default=0.8)
    s = sub.add_parser("score"); s.add_argument("--model", required=True); s.add_argument("--input", required=True)
    s.add_argument("--out", default="results/scored.csv")
    a = ap.parse_args()
    {"train": train, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
