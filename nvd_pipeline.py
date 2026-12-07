"""Two-stage NVD severity pipeline.

Stage 0  base models      A: text logistic regression (4 classes)
                          B: CVSS-metric route (8 metric classifiers -> CVSS 3.1 formula -> band probabilities)
                          C: boosted-tree stack on A + attributes + cues + CWE/source profiles + neighbour features
Stage 1  weighted blend   A, B, C -> MEDIUM-or-below / HIGH / CRITICAL (weights tuned on out-of-fold log-loss, shrunk)
Stage 2  LOW check        rank ALL records by the metric route's P(LOW); flag the top `--low-frac` as LOW (a review screen)

Leakage rules: audit_* columns never enter X; the eight CVSS metrics are training targets only; every encoder,
vectoriser and neighbour feature is fitted on the training side of each split; splits are time-ordered with a gap.

Usage:
  python nvd_pipeline.py --features data/nvd_clean_feature_store.jsonl --vectors data/vectors.csv --out-dir results
"""
import argparse
import itertools
import json
import math
import os
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score
from sklearn.preprocessing import normalize

warnings.filterwarnings("ignore")
CLS = np.array(["LOW", "MEDIUM", "HIGH", "CRITICAL"])
KEYS = ["AV", "AC", "PR", "UI", "S", "C", "I", "A"]
AUDIT_COLS = ["audit_base_score", "audit_cna_disagreement"]            # never used as inputs
META = ["desc_word_count", "is_vuldb_cna", "is_github_cna", "num_vulnerable_cpe", "num_affected_vendors",
        "num_affected_products", "has_cpe_version_range", "num_cwes", "has_primary_cwe", "num_references",
        "num_ref_sources"]
CUES = {"remote": r"remote", "local": r"launched locally|local attacker|local user",
        "unauth": r"unauthenticated|without authentication", "auth": r"authenticated|admin|privileged",
        "ui": r"user interaction|click|crafted file|victim", "rce": r"execute arbitrary|code execution|command injection",
        "dos": r"denial of service|crash|infinite loop", "info": r"disclos|sensitive|information leak",
        "sqli": r"sql injection", "xss": r"cross-site scripting|xss"}

# ----------------------------------------------------------------------------- CVSS 3.1 formula
_W = {"AV": {"N": .85, "A": .62, "L": .55, "P": .2}, "AC": {"L": .77, "H": .44},
      "UI": {"N": .85, "R": .62}, "CIA": {"H": .56, "L": .22, "N": 0.}}


def _roundup(x):
    i = round(x * 100000)
    return i / 100000 if i % 10000 == 0 else (math.floor(i / 10000) + 1) / 10


def cvss31_score(AV, AC, PR, UI, S, C, I, A):
    changed = S == "C"
    pr = {"N": .85, "L": .68 if changed else .62, "H": .5 if changed else .27}[PR]
    iss = 1 - (1 - _W["CIA"][C]) * (1 - _W["CIA"][I]) * (1 - _W["CIA"][A])
    impact = 7.52 * (iss - .029) - 3.25 * (iss - .02) ** 15 if changed else 6.42 * iss
    expl = 8.22 * _W["AV"][AV] * _W["AC"][AC] * pr * _W["UI"][UI]
    if impact <= 0:
        return 0.
    return _roundup(min(1.08 * (impact + expl), 10)) if changed else _roundup(min(impact + expl, 10))


def band(s):  # 0 LOW, 1 MEDIUM, 2 HIGH, 3 CRITICAL
    return 3 if s >= 9 else 2 if s >= 7 else 1 if s >= 4 else 0 if s > 0 else -1


# ----------------------------------------------------------------------------- data
def load(features, vectors):
    df = pd.read_json(features, lines=True)
    v = pd.read_csv(vectors)[["id", "vector", "score"]]
    df = df.merge(v, on="id")
    df = df[df.vector.notna()].sort_values("published").reset_index(drop=True)
    for k in KEYS:
        df[k] = df.vector.str.extract(rf"/{k}:(\w)")[0]
    return df


def build_combos(df):
    vals = {k: sorted(df[k].unique()) for k in KEYS}
    combos = list(itertools.product(*[vals[k] for k in KEYS]))
    bands = np.array([band(cvss31_score(*c)) for c in combos])
    index = np.array(list(itertools.product(*[range(len(vals[k])) for k in KEYS])))
    return vals, bands, index


def check_formula(df, n=3000):
    ok = np.mean([cvss31_score(*[r[k] for k in KEYS]) == s
                  for r, s in zip(df[KEYS].head(n).to_dict("records"), df.score.head(n))])
    print(f"[check] CVSS 3.1 formula reproduces NVD score on {n} rows: {ok:.4f}")
    assert ok > 0.99, "formula does not reproduce the NVD score"


def time_split(df, test_frac, gap):
    n = len(df)
    cut = int(n * (1 - test_frac))
    tr = df.iloc[:cut - gap].reset_index(drop=True)
    te = df.iloc[cut + gap:]
    te = te[~te.description_en.isin(set(tr.description_en))].reset_index(drop=True)  # exact duplicates never straddle
    return tr, te


# ----------------------------------------------------------------------------- features
def cue_matrix(d):
    t = d.description_en.str.lower()
    return np.column_stack([t.str.contains(p).values for p in CUES.values()]).astype(float)


def fit_encoder(ref, col, alpha=10):
    """Smoothed class share per category, from `ref` labels only."""
    g = pd.get_dummies(ref.target_severity).reindex(columns=CLS, fill_value=0).astype(float)
    g[col] = ref[col].values
    s = g.groupby(col)[list(CLS)].sum()
    n = s.sum(1)
    prior = g[list(CLS)].mean().values
    return pd.DataFrame((s.values + alpha * prior) / (n.values[:, None] + alpha), index=s.index), prior


def apply_encoder(enc, tgt, col):
    table, prior = enc
    out = np.array(table.reindex(tgt[col].tolist()).values, dtype=float)
    out[np.isnan(out[:, 0])] = prior                                  # unseen category -> overall class mix
    return out


def target_encode(ref, tgt, col, alpha=10):
    return apply_encoder(fit_encoder(ref, col, alpha), tgt, col)


class BaseFeatures:
    """Model A probabilities + neighbour features + CWE/source profiles + attributes/cues. fit() uses labelled `ref` only."""

    def fit(self, ref):
        self.tf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        Xr = self.tf.fit_transform(ref.description_en)
        self.yr = np.asarray(ref.target_severity.tolist())
        self.lr = LogisticRegression(max_iter=2000, C=3, class_weight="balanced").fit(Xr, self.yr)
        self.svd = TruncatedSVD(60, random_state=0)
        self.Zr = normalize(self.svd.fit_transform(Xr))
        self.enc = {c: fit_encoder(ref, c) for c in ("cwe_primary", "source_identifier")}
        self.cols = META + [c for c in ref if c.startswith("ref_tag")]
        return self

    def transform(self, tgt, k=25, chunk=2000):
        Xt = self.tf.transform(tgt.description_en)
        pa = self.lr.predict_proba(Xt)[:, [list(self.lr.classes_).index(c) for c in CLS]]
        Zt = normalize(self.svd.transform(Xt))
        nb, dist = [], []
        for s0 in range(0, len(tgt), chunk):
            S = Zt[s0:s0 + chunk] @ self.Zr.T
            idx = np.argpartition(-S, k, axis=1)[:, :k]
            nb.append(np.column_stack([(self.yr[idx] == c).mean(1) for c in CLS]))          # neighbour label mix
            dist.append(np.column_stack([1 - S[:, self.yr == c].max(1) for c in CLS]))     # distance to nearest record per class
        attrs = np.column_stack([np.log1p(tgt.reindex(columns=self.cols, fill_value=0).values.astype(float)),
                                 cue_matrix(tgt)])
        prof = np.column_stack([apply_encoder(self.enc[c], tgt, c) for c in ("cwe_primary", "source_identifier")])
        return dict(A=pa, N=np.column_stack([np.vstack(nb), np.vstack(dist)]), C=prof, M=attrs)


class MetricRoute:
    """Model B: eight metric classifiers -> product over metrics -> CVSS 3.1 band -> band probabilities."""

    def __init__(self, vals, bands, index):
        self.vals, self.bands, self.index = vals, bands, index

    def _x(self, d, fit=False):
        if fit:
            self.tf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
            self.tf2 = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, sublinear_tf=True, max_features=100000)
            self.cols = META + [c for c in d if c.startswith("ref_tag")]
            mu = np.log1p(d[self.cols].values.astype(float)); self.m0, self.s0 = mu.mean(0), mu.std(0) + 1e-9
            parts = [self.tf.fit_transform(d.description_en), self.tf2.fit_transform(d.description_en)]
        else:
            parts = [self.tf.transform(d.description_en), self.tf2.transform(d.description_en)]
        num = np.log1p(d.reindex(columns=self.cols, fill_value=0).values.astype(float))
        return sp.hstack(parts + [sp.csr_matrix((num - self.m0) / self.s0)]).tocsr()

    def fit(self, ref):
        Xr = self._x(ref, fit=True)
        self.models = {k: LogisticRegression(max_iter=3000, C=5).fit(Xr, ref[k]) for k in KEYS}
        return self

    def predict(self, tgt, chunk=2000):
        Xt = self._x(tgt)
        P = {}
        for k in KEYS:
            m = self.models[k]; p = m.predict_proba(Xt)
            full = np.zeros((len(tgt), len(self.vals[k])))
            for q, c in enumerate(m.classes_):
                full[:, self.vals[k].index(c)] = p[:, q]
            P[k] = full
        out = []
        for s0 in range(0, len(tgt), chunk):
            prob = np.ones((min(chunk, len(tgt) - s0), len(self.index)))
            for j, k in enumerate(KEYS):
                prob *= P[k][s0:s0 + chunk][:, self.index[:, j]]
            out.append(np.column_stack([prob[:, self.bands == b].sum(1) for b in range(4)]))
        out = np.vstack(out)
        return out / out.sum(1, keepdims=True)


def base_features(ref, tgt):
    return BaseFeatures().fit(ref).transform(tgt)


def metric_route(ref, tgt, vals, bands, index):
    return MetricRoute(vals, bands, index).fit(ref).predict(tgt)


def tree_stack():
    return HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=.05, l2_regularization=2,
                                          class_weight="balanced", random_state=0)


def aligned(model, p):
    return p[:, [list(model.classes_).index(c) for c in CLS]]


# ----------------------------------------------------------------------------- pipeline
def run(df, a):
    check_formula(df)
    vals, bands, index = build_combos(df)
    tr, te = time_split(df, a.test_frac, a.gap)
    print(f"[split] train {len(tr)} | test {len(te)} (after removing duplicate descriptions)")
    assert not set(AUDIT_COLS) & set(META)

    blocks = np.array_split(np.arange(len(tr)), a.blocks)
    F, Y, B, blk = [], [], [], []
    for i in range(1, a.blocks):                                       # out-of-fold, strictly forward in time
        ref, tgt = tr.iloc[np.concatenate(blocks[:i])], tr.iloc[blocks[i]]
        F.append(base_features(ref, tgt)); B.append(metric_route(ref, tgt, vals, bands, index))
        Y.append(np.asarray(tgt.target_severity.tolist())); blk.append(np.full(len(tgt), i))
        print(f"[oof] block {i} done", flush=True)
    Ftr = {k: np.vstack([f[k] for f in F]) for k in F[0]}
    Ytr, Btr, blk = np.concatenate(Y), np.vstack(B), np.concatenate(blk)
    Fte = base_features(tr, te); Bte = metric_route(tr, te, vals, bands, index)
    yte = np.asarray(te.target_severity.tolist())
    print("[fit] test-side features done", flush=True)

    XC = np.hstack([Ftr[k] for k in "AMCN"]); XCte = np.hstack([Fte[k] for k in "AMCN"])
    Coof = np.zeros((len(Ytr), 4))
    for b in range(max(2, a.blocks - 2), a.blocks):                     # stack OOF for the last two blocks
        m = tree_stack().fit(XC[blk < b], Ytr[blk < b]); Coof[blk == b] = aligned(m, m.predict_proba(XC[blk == b]))
    m = tree_stack().fit(XC, Ytr); Cte = aligned(m, m.predict_proba(XCte))

    # blend weights: simplex grid, minimise out-of-fold log-loss on the last two blocks, then shrink toward equal
    wm = blk >= max(2, a.blocks - 2)
    P = [Ftr["A"][wm], Btr[wm], Coof[wm]]; yi = np.array([list(CLS).index(c) for c in Ytr[wm]])
    grid = [(i / 10, j / 10, (10 - i - j) / 10) for i in range(11) for j in range(11 - i)]
    best = min(grid, key=lambda w: log_loss(yi, np.clip(sum(wi * p for wi, p in zip(w, P)), 1e-6, 1), labels=[0, 1, 2, 3]))
    w = 0.7 * np.array(best) + 0.3 / 3
    print(f"[blend] log-loss-optimal weights A/B/C = {best} -> shrunk {np.round(w, 2)}")
    Pte = w[0] * Fte["A"] + w[1] * Bte + w[2] * Cte

    report = {"n_train": len(tr), "n_test": len(te), "weights_ABC": [round(float(x), 3) for x in w]}

    def rep(name, pred, truth, classes):
        r = {"acc": round(accuracy_score(truth, pred), 3), "macro_f1": round(f1_score(truth, pred, average="macro"), 3),
             "recall": dict(zip([str(c) for c in classes], np.round(recall_score(truth, pred, labels=classes, average=None, zero_division=0), 2).tolist()))}
        print(f"[result] {name:<38} acc {r['acc']:.3f}  macro-F1 {r['macro_f1']:.3f}  recall {r['recall']}")
        report[name] = r
        return r

    for nm, p in (("A text LR (4-class)", Fte["A"]), ("B metric route (4-class)", Bte), ("C stack (4-class)", Cte),
                  ("blend (4-class, no LOW check)", Pte)):
        rep(nm, CLS[p.argmax(1)], yte, list(CLS))

    # Stage 1: three classes (LOW merged into MEDIUM)
    c3 = np.array(["MEDIUM", "HIGH", "CRITICAL"])
    p3 = np.column_stack([Pte[:, 0] + Pte[:, 1], Pte[:, 2], Pte[:, 3]])
    stage1 = c3[p3.argmax(1)]
    rep("stage 1 (3-class)", stage1, np.where(yte == "LOW", "MEDIUM", yte), list(c3))

    # Stage 2: global LOW check by the metric route's P(LOW)
    score = Bte[:, 0]
    flag = score >= np.quantile(score, 1 - a.low_frac)
    final = stage1.astype(object).copy(); final[flag] = "LOW"; final = np.array(final, dtype=str)
    r = rep(f"pipeline (LOW check top {a.low_frac:.0%})", final, yte, list(CLS))
    prec = precision_score(yte, final, labels=["LOW"], average=None, zero_division=0)[0]
    print(f"[result] LOW check flagged {flag.sum()} records | LOW precision {prec:.3f} | LOW test records {(yte == 'LOW').sum()}")
    report["low_check"] = {"flagged": int(flag.sum()), "low_precision": round(float(prec), 3)}

    conf = Pte.max(1); ok = CLS[Pte.argmax(1)] == yte
    report["coverage"] = {}
    for t in (.5, .6, .7, .8, .9):
        mk = conf >= t
        if mk.any():
            report["coverage"][str(t)] = {"covers": round(float(mk.mean()), 3), "acc": round(float(ok[mk].mean()), 3)}
            print(f"[coverage] confidence >= {t}: covers {mk.mean():.2f} of records, accuracy {ok[mk].mean():.3f}")

    os.makedirs(a.out_dir, exist_ok=True)
    out = te[["id", "published", "target_severity"]].copy()
    out["stage1"], out["final"], out["flag_low"], out["p_low_metric_route"] = stage1, final, flag, score
    for i, c in enumerate(CLS):
        out[f"p_{c.lower()}"] = Pte[:, i]
    out.to_csv(os.path.join(a.out_dir, "test_predictions.csv"), index=False)
    with open(os.path.join(a.out_dir, "report.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"[done] wrote {a.out_dir}/test_predictions.csv and report.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True); ap.add_argument("--vectors", required=True)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--test-frac", type=float, default=0.3); ap.add_argument("--gap", type=int, default=300)
    ap.add_argument("--blocks", type=int, default=5); ap.add_argument("--low-frac", type=float, default=0.02)
    run(load(ap.parse_args().features, ap.parse_args().vectors), ap.parse_args())


if __name__ == "__main__":
    main()
