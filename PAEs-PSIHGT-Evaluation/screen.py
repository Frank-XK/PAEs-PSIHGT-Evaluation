from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
FILE = ROOT / "35-descriptor-filtered.csv"
OUT = ROOT / "PAE_screen_V2"
TARGETS = ["SNT", "SMEM", "SED", "SBMP", "STMP"]
N, SEED, TOP = 500, 42, 10
LIMIT, MAX_KEEP = 0.90, 6

def unit(a):
    b = a - a.mean(axis=0)
    return b / np.maximum(np.linalg.norm(b, axis=0), 1e-15)

def prepare(a, y):
    # Flag columns in which a single value accounts for at least 90% of the observations.
    s = np.sort(a, axis=0)
    k = int(np.ceil(0.90 * len(a)))
    rare = (s[k-1:] == s[:len(a)-k+1]).any(axis=0)
    ok = (~rare) & (a.var(axis=0) > 1e-12)
    u = unit(a)
    v = unit(rankdata(a, axis=0))
    r = v.T @ unit(rankdata(y, axis=0))
    return ok, u, v, r

def prune(order, ok, u, v, count):
    # Keep higher-ranked descriptors when the absolute Pearson or Spearman correlation reaches LIMIT.
    free = ok.copy()
    kept = []
    for j in order:
        if not free[j]:
            continue
        kept.append(j)
        if len(kept) == count:
            break
        for z in (u, v):
            cor = np.einsum("ij,i->j", z, z[:, j])
            free[np.abs(cor) >= LIMIT] = False
    return kept

def main():
    df = pd.read_csv(FILE, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    df["Name"] = df["Name"].astype("string").str.strip()
    if len(df) != 35 or df.Name.fillna("").eq("").any() or not df.Name.is_unique:
        raise ValueError("Provide 35 training compounds with unique, nonempty names.")
    df = df.sort_values("Name").reset_index(drop=True)
    cols = sorted(set(df.columns) - set(TARGETS) - {"Name", "SMILES", "SMILESS"})
    if len(cols) != 990:
        raise ValueError("Expected 990 descriptor columns. Check for missing or extra columns.")
    a, y = df[cols].to_numpy(float), df[TARGETS].to_numpy(float)
    if not np.isfinite(a).all() or not np.isfinite(y).all() or (y.std(0)==0).any():
        raise ValueError("Check for missing or nonfinite values and constant response columns.")
    ok, u, v, full = prepare(a, y)
    rng = np.random.default_rng(SEED)
    hits = np.zeros(full.shape, int)
    loo = np.zeros_like(hits)
    signs = np.zeros_like(hits)
    rows = np.arange(len(df))
    for b in range(N + len(df)):
        idx = (rng.choice(rows, round(.8*len(df)), replace=False)
               if b < N else np.delete(rows, b-N))
        valid, p, q, r = prepare(a[idx], y[idx])
        if b < N:
            signs += valid[:, None] & (r * full > 0)
        counts = hits if b < N else loo
        for t in range(len(TARGETS)):
            order = np.argsort(-np.round(abs(r[:, t]), 12), kind="stable")
            chosen = prune(order, valid & (abs(r[:, t]) > 1e-12), p, q, TOP)
            counts[chosen, t] += 1

    OUT.mkdir(exist_ok=True)
    results = []
    for t, target in enumerate(TARGETS):
        freq = hits[:, t] / N
        direction = signs[:, t] / N
        leave = loo[:, t] / len(df)
        order = np.lexsort((-abs(full[:, t]), -leave, -freq))
        good = ok & (direction >= .95) & (freq >= .20) & (leave >= .30)
        keep = prune(order, good, u, v, MAX_KEEP)
        names = [cols[j] for j in keep]
        print(target, names)
        df[["Name", target] + names].to_csv(
            OUT / f"{target}.csv", index=False, encoding="utf-8-sig")
        for j in order:
            label = "Not selected"
            if j in keep:
                label = "Core" if freq[j] >= .50 and leave[j] >= .50 else "Supplementary"
            results.append([target, cols[j], freq[j], direction[j],
                            loo[j,t], full[j,t], label])

    table = pd.DataFrame(results, columns=[
        "Target","Descriptor","Top 10 selection frequency","Sign consistency","Leave-one-out selection count","Spearman","Selection status"])
    table.to_csv(OUT / "ranking.csv", index=False, encoding="utf-8-sig")
    table[table["Selection status"] != "Not selected"].to_csv(
        OUT / "selected.csv", index=False, encoding="utf-8-sig")
    print("Results saved to", OUT)

if __name__ == "__main__":
    main()