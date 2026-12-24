from pathlib import Path
from datetime import datetime
import base64
import csv
import hashlib
import json
import platform
import sys

import joblib
import numpy as np
import pandas as pd
import scipy
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
import sklearn
from sklearn.base import clone
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
import xgboost
from xgboost import XGBRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib import font_manager as fm
from matplotlib.ft2font import FT2Font
from matplotlib.text import Text

# 1. Configuration and paths relative to the script directory
ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
TRAIN = ROOT / "PAE_screen_V2"
SELECTED = TRAIN / "selected.csv"
EXTERNAL = ROOT / "9PAEs_Unique_Descriptors.csv"
OUTPUT = ROOT / "results_5fold_AD"
TARGETS = ["SNT", "SMEM", "SED", "SBMP", "STMP"]
SEED = 179
K = 5                 # Number of nearest neighbors for the applicability domain (AD), independent of the cross-validation fold count.
QUANTILE = 0.95       # Prespecified empirical quantile for the AD threshold.
N_TRAIN, N_EXT = 35, 9
# 1A. Shared figure settings, independent of model training, selection, and validation
FONT_NAME = "Times New Roman"        # Font family for upright bold text.
FONT_FILE = ROOT / "timesbd.ttf"     # Optional font file if the bold face is unavailable on the system.
P = dict(
    dpi=600,                         # PNG resolution in dots per inch. Use 150 for previews.
    formats=("pdf", "png"),          # Export vector PDF and raster PNG files.
    transparent=False,               # Set canvas transparency. Legends and metric annotations have transparent backgrounds.
    pad=.14,                         # Padding around the exported figure, in inches.
    base=14, title=14, label=14,     # Font sizes for base text, panel titles, and axis labels.
    tick=14, legend=14,          # Font sizes for tick labels and the shared legend.
    # Figure 1 uses points for font sizes and square points for scatter marker areas.
    cell=14,                         # Font size for out-of-fold (OOF) R² values from five-fold cross-validation in Figure 1a.
    metric=14,                       # Font size for external validation R² and RMSE in Figures 1b–f.
    cv_size=50,                      # Marker area for OOF predictions (blue circles).
    ext_size=80,                     # Marker area for external predictions (orange diamonds).
    fig1_legend=14,                  # Font size for the shared legend below Figure 1.
    fig1_legend_dot=7,               # Legend marker size in points, independent of the scatter marker area.
    fig1_target=14,                  # Font size for target labels in Figure 1a.
    fig1_method=14,                # Font size for algorithm labels in Figure 1a.
    fig1_title=14,                   # Panel title font size in Figures 1b–f.
    target_subscript=True,           # Render the letters following S as subscripts in target labels.
    ad_cell=14,                    # Font size for AD heatmap values in Figure 2.
    bee_xlabel=14,                   # Font size for the SHAP beeswarm x-axis label.
    bee_xtick=14,                  # Font size for the SHAP beeswarm x-axis tick labels.
    note=14, decimal=3,              # Annotation font size and decimal places for performance metrics.
    title_pad=10, label_pad=5,       # Padding for titles and axis labels, in points.
    ink="#000000", axis="#000000",   # Text and axis colors.
    grid="#DDE7EC", grid_lw=.5,      # Gridline color and width.
    axis_lw=1.8,                       # Axis spine width in points.
    cv="#216B9B", ext="#CB5026",     # Colors for OOF and external validation predictions.
    cv_marker="o", ext_marker="D",   # Marker shapes for the two prediction sets.
    cv_alpha=.80, ext_alpha=.98,     # Marker opacity for the two prediction sets.
    edge="white", edge_lw=.55,       # Marker edge color and width.
    point_legend=True,               # Show a frameless shared legend for the two sets of markers.
    fit="oof",                       # Fit a line to OOF predictions only ("oof"), to each set separately ("both"), or to neither set ("none").
    fit_color="#183C57", fit_lw=1.7, # OOF line color and width. The external fit uses the external marker color.
    fit_style="-",                   # Fitted line style. The legend omits fitted lines and the identity line.
    identity=True,                   # Show the y = x identity line in Figures 1b–f.
    identity_color="#85929E",        # Identity line color.
    identity_style="--", identity_lw=1.25,  # Identity line style and width.
    best_box=False,                  # Outline the best model for each target in Figure 1a.
    show_grid=False,                 # Show gridlines in Figures 1b–f.
    show_axes=True,                  # Show the left and bottom spines in Figures 1b–f.
    heatmap_frame=False,             # Draw a border around the heatmap in Figure 1a.
    metric_xy=(.035,.97),            # Metric label position in axes coordinates, measured from the lower left.
    metric_spacing=1.25,             # Line spacing for the two external validation metrics.
    model_size=(14.2,8.0),           # Width and height of Figure 1, in inches.
    model_layout=dict(left=.08,right=.98,top=.94,bottom=.13,wspace=.20,hspace=.30),
    compare_colors=("#F1F7FA","#1D5D81"),  # Low and high colors for the OOF R² heatmap in Figure 1a.
    selected="#D84C18", box_lw=2,     # Outline color and width for the selected models.
    ad_size=(12.2,5.9),              # Width and height of Figure 2, in inches.
    ad_layout=dict(wspace=.33,left=.08,right=.98,top=.88,bottom=.205),
    ad_widths=(1,1.25),              # Relative widths of the two AD panels.
    ad_fill="#EFF6FA", ad_line="#536676", ad_lw=1.25, ad_style="--", # Fill color for the AD region and styling for the threshold line.
    ad_colors=("#ECF6FA","#225E85"), ad_out="#AE411F",  # Color scale for values inside the AD and highlight color for values outside it.
    ad_point=29, ad_offset=.12, ad_jitter=.075,         # Marker area, group offset, and jitter amplitude in the AD scatter plot.
    # 1B. SHAP figures with a radial bar chart above a beeswarm plot for each model
    export_singles=True,             # Export individual panels to SHAP_main for separate layout.
    pair_preview=True,               # Combine the five models into a single overview with one column per model.
    pair_title=True,                 # Display the target and model name at the top of each column.
    panel_title=False,               # Show titles on individual panels.
    panel_size=(6.0,3.8),            # Width and height of each standalone panel, in inches.
    pair_title_xy=(.028,.952),       # Upper-left title anchor within the top panel of each column.
    pair_title_size=14,              # Font size for the target and model name.
    ring_center=(.49,.49),           # Ring center in normalized panel coordinates.
    ring_diameter=2.30,              # Outer diameter of the radial bar chart, in inches.
    ring_width=.73,                  # Fraction of each angular interval occupied by a bar. Smaller fractions widen the gaps.
    ring_hole=.53,                   # Inner radius relative to the maximum radial bar length.
    ring_track="#DFE9EE",            # Background color for the unfilled portion of each sector.
    ring_label_gap=.16,             # Label offset from the ring as a fraction of the outer radius.
    ring_name_size=12,             # Font size for descriptor names around the ring.
    ring_number_size=14,           # Font size for mean absolute SHAP values and relative contributions.
    ring_center_size=14,             # Font size for the text at the center of the ring.
    ring_center_text="Mean\n|SHAP|", # Center label. Descriptor statistics appear outside the ring.
    bar_digits=4,                    # Decimal places for mean absolute SHAP values.
    percent_digits=1,                # Decimal places for percentage contributions.
    shap_palette=("#235680","#247E91","#3CA998","#E3AD50","#DE744D","#B34362",
                  "#775D9B","#687D50"), # Assign colors clockwise from the top in descending order of descriptor importance.
    # Both panels use the same ranking. Beeswarm colors indicate relative values within each descriptor.
    bee_rect=(.218,.19,.647,.69),     # Axes bounds for the standalone beeswarm plot (left, bottom, width, height) in panel coordinates.
    shap_label=11.5,                 # Font size for descriptor names in the beeswarm plot.
    shap_gradient=("#2166AC","#59A8D4","#CFD9E7","#E47B74","#B21846"),
    shap_dot=26, shap_alpha=.92,     # Marker area and opacity for individual compounds.
    swarm_limit=.36,                 # Maximum vertical displacement as a fraction of row spacing. Horizontal positions remain fixed.
    colorbar_width=.015,             # Colorbar width as a fraction of panel width.
    colorbar_gap=.025,               # Gap between the beeswarm axes and the colorbar.
    # Optionally export a separate SHAP dependence plot for each descriptor.
    all_dependencies=False,
    dep_bounds=(.18,.95), panel_vertical=(.20,.87), # Horizontal and vertical axes bounds for dependence plots.
    dep_size=44, dep_color="#1C7191", dep_marker="o", dep_alpha=.85,
    zero_color="#697F8B", zero_style="--", zero_lw=1.05,  # Reference line at zero SHAP value in dependence plots.
)
# Compute exact SHAP values by enumerating descriptor subsets for small models. No external SHAP package is required.
EXACT_MAX = 10       # Above this descriptor count, use permutation sampling with a fixed random seed.
N_PERMUTATIONS = 128 # Pair each sampled permutation with its reverse. The minimum count is two.


MODELS = {
    "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "SVR": make_pipeline(StandardScaler(),
                         SVR(kernel="rbf", C=1.0, gamma="scale", epsilon=0.05)),
    "RF": RandomForestRegressor(
        n_estimators=300, max_depth=4, min_samples_leaf=2,
        max_features=0.7, random_state=SEED, n_jobs=1),
    "XGBoost": XGBRegressor(
        objective="reg:squarederror", n_estimators=100, max_depth=2,
        learning_rate=0.05, min_child_weight=2, reg_lambda=2.0,
        random_state=SEED, n_jobs=1)
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


# 2. Validate names, columns, missing values, and sample overlap without dropping compounds or imputing zeros.
def csv_encoding(path):
    try:
        path.read_text(encoding="utf-8-sig")
        return "utf-8-sig"
    except UnicodeDecodeError:
        return "gb18030"  # Fallback for CSV files exported by some Chinese editions of Excel.


def load_selected():
    """Read descriptors exclusively from the selection file, without inferring additional features from the data."""
    if not SELECTED.is_file():
        raise FileNotFoundError(f"Descriptor selection file not found at {SELECTED}")
    df = pd.read_csv(SELECTED, encoding=csv_encoding(SELECTED), dtype=str, keep_default_na=False)
    df.columns = df.columns.str.strip()
    check({"Target", "Descriptor"} <= set(df) and df.columns.is_unique,
          "selected.csv must contain the columns 'Target' and 'Descriptor', with one descriptor per row.")
    df = df[["Target", "Descriptor"]].copy()
    df["Target"] = df["Target"].str.strip().str.upper()
    df["Descriptor"] = df["Descriptor"].str.strip()
    check(not df.eq("").any().any(), "The Target and Descriptor columns in selected.csv must contain no blank entries.")
    unknown = set(df["Target"]) - set(TARGETS)
    check(not unknown, f"Unrecognized targets in selected.csv: {sorted(unknown)}")
    blocked = set(TARGETS + ["NAME", "SMILES", "SMILESS"])
    features = {}
    for t in TARGETS:
        cols = df.loc[df["Target"] == t, "Descriptor"].tolist()
        check(cols, f"No descriptors are listed for {t} in selected.csv.")
        repeats = sorted({c for c in cols if cols.count(c) > 1})
        check(not repeats, f"Duplicate descriptors for {t} in selected.csv: {repeats}")
        invalid = [c for c in cols if c.upper() in blocked]
        check(not invalid, f"The descriptor list for {t} includes response or identifier columns: {invalid}")
        features[t] = cols
    return features


def read_table(path, n):
    if not path.is_file():
        raise FileNotFoundError(f"File not found at {path}")
    if path.suffix.lower() == ".csv":
        enc = csv_encoding(path)
        with path.open("r", encoding=enc, newline="") as f:
            header = next(csv.reader(f), [])
        frame = pd.read_csv(path, encoding=enc)
    else:
        raw = pd.read_excel(path, sheet_name=0, engine="openpyxl", header=None)
        header = raw.iloc[0].fillna("").tolist()
        frame = raw.iloc[1:].copy()
    header = [str(c).strip() for c in header]
    check(all(header) and len(set(header)) == len(header) and "Name" in header,
          f"{path.name} must include a Name column and have unique, nonempty column headers.")
    frame.columns = header
    ids = frame["Name"].astype("string").str.strip()
    check(len(frame) == n, f"{path.name} must contain {n} rows, but contains {len(frame)}.")
    check(not ids.fillna("").eq("").any() and ids.str.casefold().is_unique,
          f"The Name column in {path.name} contains blank or duplicate entries.")
    frame["Name"] = ids
    return frame.set_index("Name")


def numeric(df, cols, label):
    missing = [c for c in cols if c not in df]
    check(not missing, f"Missing columns in {label}: {missing}. Check the descriptor version and capitalization.")
    result = df.loc[:, cols].apply(pd.to_numeric, errors="coerce").astype(float)
    bad = np.argwhere(~np.isfinite(result.to_numpy()))
    if len(bad):
        details = [f"{result.index[i]} / {cols[j]}" for i, j in bad[:10]]
        raise ValueError(f"Missing, nonnumeric, or nonfinite values in {label}: {details}")
    return result


def load_inputs():
    features = load_selected()
    frames = {t: read_table(TRAIN / f"{t}.csv", N_TRAIN).sort_index() for t in TARGETS}
    ext = read_table(EXTERNAL, N_EXT)
    issues = []
    for t in TARGETS:
        for file, frame in [(f"{t}.csv", frames[t]), (EXTERNAL.name, ext)]:
            missing = [c for c in features[t]+[t] if c not in frame]
            if missing:
                issues.append(f"{t} is missing the following columns in {file}: {', '.join(missing)}")
    if issues:
        raise ValueError("Columns required by selected.csv are missing. Restore the original values before rerunning.\n" + "\n".join(issues))
    data, ids, structures = {}, None, set()
    for t in TARGETS:
        df = frames[t]
        if ids is None:
            ids = df.index
        check(ids.equals(df.index), f"The training compounds for {t} differ from those for SNT.")
        for c in ("SMILES", "SMILESS"):
            if c in df:
                structures.update(df[c].dropna().astype(str).str.strip())
        cols = features[t]
        X = numeric(df, cols, t)
        y = numeric(df, [t], t)[t].to_numpy()
        check(np.ptp(y) > 0, f"All response values for {t} are identical.")
        check((X.nunique() > 1).all(), f"Constant descriptor columns for {t}: {X.columns[X.nunique() <= 1].tolist()}. Check the input data.")
        data[t] = X, y
        print(f"{t} uses {len(cols)} descriptors:", ", ".join(cols))
    # Validate the external data here. Exclude them from training, model selection, and AD estimation.
    overlap = set(ids.str.casefold()) & set(ext.index.str.casefold())
    check(not overlap, f"Compound names shared by the training and external validation sets: {sorted(overlap)}")
    if "SMILES" in ext:
        smi = ext.SMILES.astype("string").str.strip()
        check(not smi.fillna("").eq("").any() and smi.is_unique,
              "The external validation set contains missing or duplicate SMILES strings.")
        check(not structures.intersection(smi), "The training and external validation sets contain identical SMILES strings.")
    cols = list(dict.fromkeys(c for X, _ in data.values() for c in X))
    ext = numeric(ext, cols + TARGETS, EXTERNAL.name)
    check(1 <= K < N_TRAIN and 0 < QUANTILE < 1, "K must be at least 1 and less than N_TRAIN. QUANTILE must lie strictly between 0 and 1.")
    return data, ext


def metrics(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    check(y.shape == p.shape and np.isfinite([y, p]).all(), "Reference values and predictions must have the same shape and contain only finite values.")
    e = y - p
    total = np.sum((y - y.mean())**2)
    return dict(R2=1 - np.sum(e**2) / total if total > 0 else np.nan,
                RMSE=np.sqrt(np.mean(e**2)), MAE=np.mean(abs(e)),
                Spearman=spearmanr(y, p)[0] if np.ptp(y) and np.ptp(p) else np.nan)


def labeled_metrics(y, p, label):
    return {f"{k}_{label}": v for k, v in metrics(y, p).items()}


# 3. Evaluate all candidate models using the same five folds and retain the results for each model.
def train_select(data):
    names = data[TARGETS[0]][0].index
    splits = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(names))
    fold_id = np.zeros(len(names), int)
    for i, (_, test) in enumerate(splits, 1):
        fold_id[test] = i
    scores, folds, points, fitted = [], [], [], {}
    for t, (X, y) in data.items():
        print(f"Comparing four candidate models for {t}...", flush=True)
        for key, estimator in MODELS.items():
            oof = cross_val_predict(estimator, X, y, cv=splits, n_jobs=1)
            for i, (_, test) in enumerate(splits, 1):
                folds.append(dict(target=t, model=key, fold=i, **metrics(y[test], oof[test])))
            # Fit the full training set for model export and in-sample metrics. Select models by OOF RMSE alone.
            model = clone(estimator).fit(X, y)
            p = model.predict(X)
            filename = f"{t}_{key}.joblib"
            fitted[filename] = model
            scores.append(dict(target=t, model=key, file=filename, features=",".join(X.columns),
                               **labeled_metrics(y, oof, "CV"), **labeled_metrics(y, p, "Train")))
            points.append(pd.DataFrame(dict(Name=names, target=t, model=key, fold=fold_id,
                                             actual=y, OOF=oof, residual=y-oof, fitted=p)))
    summary = pd.DataFrame(scores)
    # Compute RMSE across all 35 OOF predictions. Resolve exact ties by the order of MODELS.
    best = summary.loc[summary.groupby("target", sort=False).RMSE_CV.idxmin()].reset_index(drop=True)
    tables = dict(summary=summary, final=best, folds=pd.DataFrame(folds),
                  predictions=pd.concat(points, ignore_index=True))
    tables["features_used"] = pd.DataFrame(
        [(t, i, c) for t, (X, _) in data.items() for i, c in enumerate(X.columns, 1)],
        columns=["Target", "Input order", "Descriptor"])
    return tables, fitted


# 4. Estimate a separate AD for each target using only the descriptors of the 35 training compounds.
def near_distances(Z, reference, k, training=False):
    distances = cdist(Z, reference, metric="euclidean")
    if training:
        # Exclude self-distances while retaining zero distances between distinct compounds.
        np.fill_diagonal(distances, np.inf)
    neighbors = np.argsort(distances, axis=1, kind="stable")[:, :k]
    means = np.take_along_axis(distances, neighbors, axis=1).mean(axis=1)
    return means, neighbors


def fit_ad(X):
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    d, _ = near_distances(Z, Z, K, training=True)
    threshold = float(np.quantile(d, QUANTILE))
    check(np.isfinite(threshold) and threshold > 0, "Invalid applicability domain threshold. Check the training descriptors.")
    return dict(scaler=scaler, reference=Z, names=X.index.tolist(),
                features=X.columns.tolist(), k=K, quantile=QUANTILE,
                threshold=threshold, training_distance=d)


def apply_ad(ad, X):
    Z = ad["scaler"].transform(X.loc[:, ad["features"]])
    d, idx = near_distances(Z, ad["reference"], ad["k"])
    neighbors = [", ".join(ad["names"][i] for i in row) for row in idx]
    return d, neighbors


# 5. Validate only the selected models externally. Include predictions outside the AD in the overall metrics.
def evaluate(data, ext, tables, fitted):
    rows, details, calibration, packages = [], [], [], {}
    for r in tables["final"].itertuples(index=False):
        t = r.target
        X, y = data[t]
        model = fitted[r.file]
        ad = fit_ad(X)
        packages[t] = dict(target=t, algorithm=r.model, model=model, ad=ad)
        cutoff = ad["threshold"]
        train_d = ad["training_distance"]
        calibration.append(pd.DataFrame(dict(target=t, model=r.model, Name=X.index,
            distance=train_d, threshold=cutoff, ratio=train_d/cutoff, in_AD=train_d <= cutoff)))
        Xext = ext.loc[:, X.columns]  # Match the descriptor names and column order used for training.
        p = np.asarray(model.predict(Xext), dtype=float).reshape(-1)
        d, neighbors = apply_ad(ad, Xext)
        inside = d <= cutoff
        obs = ext[t].to_numpy(float)
        den = np.sum((obs-y.mean())**2)
        ccc_den = obs.var()+p.var()+(obs.mean()-p.mean())**2
        rows.append(dict(target=t, model=r.model, **labeled_metrics(obs, p, "ext"),
            CCC_ext=2*np.mean((obs-obs.mean())*(p-p.mean()))/ccc_den if ccc_den else np.nan,
            Q2_F1=1-np.sum((obs-p)**2)/den if den else np.nan,
            n_ext=len(obs), n_in=int(inside.sum()), n_out=int((~inside).sum()),
            coverage=inside.mean(), k=K, quantile=QUANTILE, threshold=cutoff,
            out_names=", ".join(ext.index[~inside])))
        details.append(pd.DataFrame(dict(target=t, model=r.model, Name=ext.index,
            actual=obs, predicted=p, residual=obs-p, absolute_error=abs(obs-p),
            in_AD=inside, distance=d, threshold=cutoff, ratio=d/cutoff, nearest=neighbors)))
    tables["performance"] = tables["final"].merge(pd.DataFrame(rows), on=["target","model"],
                                                    validate="one_to_one")
    tables["external_AD"] = pd.concat(details, ignore_index=True)
    tables["AD_training"] = pd.concat(calibration, ignore_index=True)
    return packages


# 6. Explain each selected model after fitting it to all 35 training compounds.
# For each subset S, average model predictions over training rows, taking all features outside S from the same row.
# The interventional SHAP baseline is the mean model prediction over the training set.
def shap_values(model, X):
    from math import comb
    a = X.to_numpy(dtype=float)
    n, p = a.shape
    pred = np.asarray(model.predict(X), float)
    base = float(pred.mean())
    phi = np.zeros((n,p))
    full = (1 << p) - 1
    if p <= EXACT_MAX:
        masks = list(range(full+1))
        method = "exact_interventional"
    else:
        check(N_PERMUTATIONS >= 2, "N_PERMUTATIONS must be at least 2.")
        rng = np.random.default_rng(SEED)
        paths, used = [], {0, full}
        for _ in range(N_PERMUTATIONS//2):
            order = rng.permutation(p).tolist()
            for perm in (order, order[::-1]):
                path, mask = [], 0
                for j in perm:
                    nxt = mask | (1 << j)
                    path.append((mask,nxt,j))
                    used.add(nxt)
                    mask = nxt
                paths.append(path)
        masks = sorted(used)
        method = "permutation_interventional"
    # Batch predictions across feature subsets to reduce repeated model calls.
    values = {0:np.full(n,base), full:pred}
    other = masks[1:-1]
    batch = max(1, min(32, 1500000//(n*n*p)))
    for start in range(0,len(other),batch):
        chunk = other[start:start+batch]
        keep = np.array([[bool(m & (1 << j)) for j in range(p)] for m in chunk])
        hybrid = np.where(keep[:,None,None,:], a[None,:,None,:], a[None,None,:,:])
        frame = pd.DataFrame(hybrid.reshape(-1,p),columns=X.columns)
        v = np.asarray(model.predict(frame),float).reshape(len(chunk),n,n).mean(axis=2)
        values.update(zip(chunk,v))
    if p <= EXACT_MAX:
        for mask in masks[:-1]:
            size = bin(mask).count("1")
            weight = 1.0/(p*comb(p-1,size))
            for j in range(p):
                bit = 1 << j
                if not mask & bit:
                    phi[:,j] += weight*(values[mask | bit]-values[mask])
    else:
        for path in paths:
            for prev, nxt, j in path:
                phi[:,j] += (values[nxt]-values[prev])/len(paths)
    error = np.abs(base+phi.sum(axis=1)-pred)
    check(np.isfinite(phi).all() and error.max()<1e-6, "The SHAP additivity check failed. Check the contributions and model predictions.")
    return phi, base, pred, error, method


def explain(data, packages, tables):
    all_rows, ranks, checks = [], [], []
    for t in TARGETS:
        X = data[t][0]
        pack = packages[t]
        key = pack["algorithm"]
        check(list(X.columns)==pack["ad"]["features"], f"The feature order for {t} does not match the model input order.")
        print(f"Computing SHAP values for {t} using {key}...",flush=True)
        phi, base, pred, err, method = shap_values(pack["model"], X)
        ref = tables["predictions"]
        yfit = ref.loc[(ref.target==t)&(ref.model==key)].set_index("Name").loc[X.index,"fitted"]
        check(np.allclose(yfit,pred,atol=1e-6,rtol=1e-6), f"The recorded predictions for {t} differ from the model predictions.")
        strength = np.mean(np.abs(phi),axis=0)
        pct = 100*strength/strength.sum() if strength.sum() else np.zeros(len(strength))
        for rank,j in enumerate(np.argsort(-strength,kind="stable"),1):
            col = X.columns[j]
            ranks.append(dict(target=t,model=key,rank=rank,feature=col,
                              mean_abs_shap=strength[j],share_pct=pct[j],method=method))
            all_rows.append(pd.DataFrame(dict(target=t,model=key,Name=X.index,
                feature=col,feature_value=X.iloc[:,j].to_numpy(),shap_value=phi[:,j])))
        checks.append(pd.DataFrame(dict(target=t,model=key,Name=X.index,base=base,
            sum_SHAP=phi.sum(axis=1),predicted=pred,abs_error=err,method=method)))
    tables["SHAP_values"] = pd.concat(all_rows,ignore_index=True)
    tables["SHAP_importance"] = pd.DataFrame(ranks)
    tables["SHAP_check"] = pd.concat(checks,ignore_index=True)


def fit_lines(tables):
    """Fit descriptive ordinary least squares lines to predicted versus observed values without changing predictions or metrics."""
    check(P["fit"] in ("oof","both","none"), "Set fit to 'oof', 'both', or 'none'.")
    rows = []
    for r in tables["final"].itertuples(index=False):
        for group,src,col in [("oof","predictions","OOF"),("external","external_AD","predicted")]:
            if P["fit"]=="none" or (P["fit"]=="oof" and group=="external"):
                continue
            df = tables[src]
            sub = df.loc[(df.target==r.target)&(df.model==r.model)]
            x, y = sub.actual.to_numpy(), sub[col].to_numpy()
            if np.ptp(x)==0:
                continue
            slope, intercept = np.polyfit(x,y,1)
            rows.append(dict(target=r.target,group=group,n=len(x),slope=slope,
                             intercept=intercept,x_min=x.min(),x_max=x.max()))
    return pd.DataFrame(rows,columns=["target","group","n","slope","intercept","x_min","x_max"])


# 7. Font selection and figure export
def publication_font():
    """Locate the requested upright bold font face and prevent silent substitution of the font family or weight."""
    candidates = [FONT_FILE, ROOT / "Times New Roman Bold.ttf",
                  ROOT / "fonts" / "timesbd.ttf"]
    candidates += [Path(f.fname) for f in fm.fontManager.ttflist
                   if f.name.casefold() == FONT_NAME.casefold()]
    # Search standard font directories if the Matplotlib font cache is outdated.
    candidates += [Path(p) for p in fm.findSystemFonts()
                   if Path(p).name.lower() in ("timesbd.ttf", "times new roman bold.ttf")]
    for path in dict.fromkeys(candidates):
        if not path.is_file():
            continue
        try:
            font = FT2Font(str(path))
            if font.family_name.casefold() != FONT_NAME.casefold():
                continue
            style = font.style_name.casefold()
            if "bold" not in style or "italic" in style or "oblique" in style:
                continue
            fm.fontManager.addfont(str(path))
            print("Plot font:", font.family_name, font.style_name, path)
            return path
        except (RuntimeError, OSError, ValueError):
            continue
    raise FileNotFoundError(
        "Times New Roman Bold was not found. Install the font and restart Python, "
        "or place a licensed copy of Times New Roman Bold named timesbd.ttf in the script directory."
    )


def save_plot(fig, out, name, font_path, fixed=False, png_height=None):
    (out/name).parent.mkdir(parents=True,exist_ok=True)
    # Apply the same bold font file to all text while preserving individual font sizes.
    # Create tick labels explicitly so the font also applies to generated labels and axis offsets.
    for ax in fig.axes:
        ax.get_xticklabels()
        ax.get_yticklabels()
    for text in fig.findobj(match=Text):
        text.set_fontproperties(fm.FontProperties(
            family=FONT_NAME, fname=str(font_path), weight="bold", size=text.get_fontsize()))
    if fixed:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bounds = [ax.get_tightbbox(renderer) for ax in fig.axes]
        bounds.extend(text.get_window_extent(renderer) for text in fig.texts)
        if any(b is not None and (b.x0 < -1 or b.y0 < -1 or b.x1 > fig.bbox.width+1 or b.y1 > fig.bbox.height+1)
               for b in bounds):
            if png_height is not None:
                raise ValueError(f"{name} exceeds the vertical canvas bounds. Check the width of Figure 1 and the SHAP labels.")
            raise ValueError(f"Text in {name} extends beyond the canvas. Increase panel_size or reduce ring_diameter or label font sizes.")
    for suffix in P["formats"]:
        # PDF and PNG exports of Figure 1 are cropped separately. Font metrics may shift the bounds by a few pixels.
        original = fig.get_size_inches().copy()
        if png_height is not None and suffix.lower()=="png":
            fig.set_figheight(png_height)
        fig.savefig(out / f"{name}.{suffix}", dpi=P["dpi"], bbox_inches=None if fixed else "tight",
                    pad_inches=P["pad"], transparent=P["transparent"],
                    facecolor="none" if P["transparent"] else "white")
        if png_height is not None:
            fig.set_size_inches(original)
    plt.close(fig)


def cell_text_color(image, value):
    """Choose dark or white text for contrast based on the relative luminance of the cell background."""
    rgb = np.asarray(image.cmap(image.norm(value))[:3])
    linear = np.where(rgb <= 0.04045, rgb/12.92, ((rgb+0.055)/1.055)**2.4)
    luminance = linear @ np.array([0.2126, 0.7152, 0.0722])
    return "white" if luminance < .19 else "#081520"


def target_label(t):
    """Format target labels for display only, preserving identifiers in models, tables, variables, and filenames."""
    if P["target_subscript"] and t in TARGETS:
        return r"$\mathbf{S}_{\mathbf{" + t[1:] + "}}$"
    return t


def configure_plots(out):
    # Save the shared plotting configuration with the results.
    (out/"plot_settings.json").write_text(json.dumps(P,ensure_ascii=False,indent=2),encoding="utf-8")
    # Use Matplotlib MathText to render subscripts in the same bold typeface as the main text.
    bold = FONT_NAME + ":weight=bold"
    plt.rcParams.update({
        "mathtext.fontset":"custom", "mathtext.rm":bold, "mathtext.bf":bold,
        "mathtext.it":bold, "mathtext.sf":bold, "mathtext.tt":bold, "mathtext.cal":bold,
        "mathtext.fallback":None,
        "font.family":FONT_NAME, "font.weight":"bold", "font.size":P["base"],
        "axes.titleweight":"bold", "axes.titlesize":P["title"], "axes.titlepad":P["title_pad"],
        "axes.labelweight":"bold", "axes.labelsize":P["label"], "axes.labelpad":P["label_pad"],
        "xtick.labelsize":P["tick"], "ytick.labelsize":P["tick"], "legend.fontsize":P["legend"],
        "legend.frameon":False, "legend.framealpha":0, "legend.facecolor":"none",
        "savefig.bbox":None, "svg.fonttype":"path", "pdf.fonttype":42, "pdf.use14corefonts":False, "ps.fonttype":42, "text.usetex":False,
        "axes.linewidth":P["axis_lw"], "axes.spines.top":False, "axes.spines.right":False,
        "axes.edgecolor":P["axis"], "text.color":P["ink"], "axes.labelcolor":P["ink"],
        "xtick.color":P["ink"], "ytick.color":P["ink"]
    })


def plots(tables, out, font_path, fig1_only=False):
    configure_plots(out)
    labels = [target_label(t) for t in TARGETS]
    cv, ext = tables["predictions"], tables["external_AD"]
    perf = tables["performance"].set_index("target")
    cv = cv.merge(tables["final"][["target","model"]],on=["target","model"],validate="many_to_one")
    scores = tables["summary"].pivot(index="target",columns="model",values="R2_CV")
    scores = scores.loc[TARGETS,list(MODELS)]
    lines = fit_lines(tables)
    lines.to_csv(out/"fit_lines.csv",index=False,encoding="utf-8-sig")
    fig, axes = plt.subplots(2,3,figsize=P["model_size"])
    fig.subplots_adjust(**P["model_layout"])
    a = axes.flat[0]
    a.set_title("(a)  Model comparison: five-fold OOF R²",loc="left",fontsize=P["title"]-.8)
    a.set_box_aspect(None)  # Allow the heatmap to fill its subplot.
    im = a.imshow(scores.values,aspect="auto",
                  cmap=LinearSegmentedColormap.from_list("error",P["compare_colors"]))
    a.set_xticks(range(len(MODELS)),list(MODELS),fontsize=P["fig1_method"])
    a.set_yticks(range(len(TARGETS)),labels,fontsize=P["fig1_target"])
    a.tick_params(length=0,pad=P["label_pad"])
    digits = P["decimal"]
    for (i,j),v in np.ndenumerate(scores.values):
        a.text(j,i,f"{v:.{digits}f}",ha="center",va="center",fontsize=P["cell"],
               color=cell_text_color(im,v))
        if P["best_box"] and perf.loc[TARGETS[i],"model"]==scores.columns[j]:
            a.add_patch(plt.Rectangle((j-.46,i-.46),.92,.92,fill=False,
                                      ec=P["selected"],lw=P["box_lw"]))
    for spine in a.spines.values():
        spine.set_visible(P["heatmap_frame"])
    if P["best_box"]:
        a.set_xlabel("Outline = selected by CV RMSE",fontsize=P["note"])
    vals = np.r_[cv.actual,cv.OOF,ext.actual,ext.predicted]
    lo,hi = min(0,vals.min())-.04, max(1,vals.max())+.04
    for i,t in enumerate(TARGETS,1):
        a = axes.flat[i]
        r = perf.loc[t]
        a.set_title(f"({chr(97+i)})  {target_label(t)}   /   {r.model}",loc="left",fontsize=P["fig1_title"])
        a.set(xlim=(lo,hi),ylim=(lo,hi),xlabel="Reference score",ylabel="Predicted score")
        a.set_aspect("auto") # Let the panel shape determine the displayed aspect ratio.
        a.set_axisbelow(True)
        for side in ("left","bottom"):
            a.spines[side].set_visible(P["show_axes"])
        if P["show_grid"]:
            a.grid(True,color=P["grid"],lw=P["grid_lw"])
        else:
            a.grid(False)
        if P["identity"]:
            a.plot([lo,hi],[lo,hi],color=P["identity_color"],ls=P["identity_style"],
                   lw=P["identity_lw"],label="_nolegend_",zorder=.8)
        for line in lines[lines.target==t].itertuples(index=False):
            x = np.array([line.x_min,line.x_max])
            color = P["fit_color"] if line.group=="oof" else P["ext"]
            a.plot(x,line.slope*x+line.intercept,color=color,ls=P["fit_style"],
                   lw=P["fit_lw"],label="_nolegend_",zorder=1)
        for g,df,ycol in [("cv",cv,"OOF"),("ext",ext,"predicted")]:
            sub = df[df.target==t]
            a.scatter(sub.actual,sub[ycol],s=P[g+"_size"],marker=P[g+"_marker"],
                      color=P[g],alpha=P[g+"_alpha"],edgecolors=P["edge"],lw=P["edge_lw"],
                      zorder=2 if g=="cv" else 3)
        label = f"External R² = {r.R2_ext:.{digits}f}\nExternal RMSE = {r.RMSE_ext:.{digits}f}"
        a.text(*P["metric_xy"],label,transform=a.transAxes,va="top",ha="left",
               fontsize=P["metric"],linespacing=P["metric_spacing"],bbox=None)
    if P["point_legend"]:
        handles = [Line2D([],[],color=P[g],marker=P[g+"_marker"],ls="none",markersize=P["fig1_legend_dot"],label=label)
                   for g,label in [("cv",f"Five-fold OOF (n = {N_TRAIN})"),("ext",f"External (n = {N_EXT})")]]
        fig.legend(handles=handles,loc="lower center",ncol=2,frameon=False,framealpha=0,fontsize=P["fig1_legend"])
    save_plot(fig,out,"Fig1_models",font_path)
    if fig1_only:
        return

    # The threshold line in Figure 2 marks the boundary of the applicability domain.
    ratio = ext.pivot(index="Name",columns="target",values="ratio").loc[ext.Name.unique(),TARGETS]
    fig,(a,b) = plt.subplots(1,2,figsize=P["ad_size"],gridspec_kw={"width_ratios":P["ad_widths"]})
    fig.subplots_adjust(**P["ad_layout"])
    a.set_title("(a)  Distance to the training set",loc="left")
    a.axvspan(0,1,color=P["ad_fill"])
    a.axvline(1,ls=P["ad_style"],color=P["ad_line"],lw=P["ad_lw"])
    for i,t in enumerate(TARGETS):
        for g,df,sign in [("cv",tables["AD_training"],-1),("ext",ext,1)]:
            v = df.loc[df.target==t,"ratio"].to_numpy()
            y = i + sign*P["ad_offset"] + np.linspace(-1,1,len(v))*P["ad_jitter"]
            a.scatter(v,y,color=P[g],s=P["ad_point"],marker=P[g+"_marker"],
                      ec=P["edge"],lw=P["edge_lw"],alpha=P[g+"_alpha"])
    a.set_xlim(left=0,right=max(a.get_xlim()[1],1.08))
    a.set_yticks(range(len(TARGETS)),labels)
    a.set_ylim(len(TARGETS)-.5,-.5)
    a.set_xlabel("Mean neighbor distance / threshold")
    handles = [Line2D([],[],color=P[g],marker=P[g+"_marker"],ls="none",label=label)
               for g,label in [("cv","Training (self excluded)"),("ext","External")]]
    handles.append(Line2D([],[],color=P["ad_line"],ls=P["ad_style"],label="AD boundary (ratio = 1)"))
    fig.legend(handles=handles,ncol=3,loc="lower center",frameon=False)
    b.set_title("(b)  External distance ratios",loc="left")
    cmap = LinearSegmentedColormap.from_list("domain",P["ad_colors"])
    cmap.set_over(P["ad_out"])
    image = b.imshow(ratio.values,cmap=cmap,vmin=0,vmax=1,aspect="auto")
    b.set_xticks(range(len(TARGETS)),labels)
    b.set_yticks(range(len(ratio)),ratio.index)
    b.tick_params(length=0,pad=P["label_pad"])
    for (i,j),v in np.ndenumerate(ratio.values):
        b.text(j,i,f"{v:.{digits}f}"+(" *" if v>1 else ""),ha="center",va="center",
               fontsize=P["ad_cell"],color=cell_text_color(image,v))
    b.set_xlabel("Ratios above 1 are outside the domain (*)")
    save_plot(fig,out,"Fig2_AD",font_path)
    if "SHAP_values" in tables:
        draw_shap_figures(tables,out,font_path)


# 8. SHAP figures preserve the original horizontal positions and use vertical offsets to prevent overlap.
def beeswarm_y(x, span, width_pt, row_pt):
    # Stack points from the densest regions outward. Separate tied SHAP values vertically.
    gap = np.sqrt(P["shap_dot"])*1.10
    u = x/span*width_pt/gap
    levels = np.zeros(len(x))
    placed = []
    for j in np.argsort(u,kind="stable"):
        occupied = {levels[k] for k in placed if abs(u[j]-u[k])<1}
        for attempt in range(2*len(x)+1):
            z = ((attempt+1)//2) * (-1 if attempt%2 else 1)
            if z not in occupied:
                levels[j]=z
                placed.append(j)
                break
    return levels*min(gap/row_pt,P["swarm_limit"]/max(1,np.abs(levels).max()))


def draw_bees(fig,b,rank,raw,cmap,vertical=False):
    features = rank.feature.tolist()
    n = len(features)
    yy = np.arange(n)
    b.set_ylim(n-.5,-.5)
    b.spines["left"].set_visible(False)
    b.tick_params(axis="y",length=0,pad=P["label_pad"])
    b.set_yticks(yy,features,fontsize=P["shap_label"])
    b.axvline(0,color=P["axis"],lw=P["axis_lw"],zorder=1)
    lim = max(abs(raw.shap_value).max()*1.07,1e-8)
    b.set_xlim(-lim,lim)
    b.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6,symmetric=True))
    if vertical:
        # In narrow panels, place descriptor names above the points to accommodate long labels at the original font size.
        b.set_yticks([])
        b.set_ylim(n-.32,-.68)
    bbox = b.get_position()
    width = bbox.width*fig.get_figwidth()*72
    height = bbox.height*fig.get_figheight()*72/n
    for i,f in enumerate(features):
        d = raw[raw.feature==f]
        v = d.feature_value.to_numpy()
        x = d.shap_value.to_numpy()
        # Normalize colors within each descriptor to show its relative values across the training set.
        c = (v-v.min())/np.ptp(v) if np.ptp(v)>0 else np.full(len(v),.5)
        b.axhline(i,color=P["grid"],lw=P["grid_lw"],zorder=0)
        y = i+beeswarm_y(x,2*lim,width,height)
        if vertical:
            # Limit vertical stacking to leave room for the label while preserving all SHAP values.
            b.text(0,i-.49,f,transform=b.get_yaxis_transform(),ha="left",va="center",
                   fontsize=P["shap_label"],color=P["ink"])
            y = i+(y-i)*min(1,.255/max(1e-12,np.abs(y-i).max()))
        b.scatter(x,y,c=c,cmap=cmap,vmin=0,vmax=1,s=P["shap_dot"],alpha=P["shap_alpha"],
                  lw=P["edge_lw"]*.68,edgecolors=P["edge"],zorder=3)


def dependence(ax, rows, feature):
    x = rows.feature_value.to_numpy(float)
    y = rows.shap_value.to_numpy(float)
    ax.axhline(0, color=P["zero_color"], ls=P["zero_style"], lw=P["zero_lw"], zorder=1)
    ax.scatter(x,y,s=P["dep_size"],marker=P["dep_marker"],color=P["dep_color"],
               edgecolors=P["edge"],lw=P["edge_lw"],alpha=P["dep_alpha"],zorder=3)
    ax.margins(x=.075, y=.13)
    ax.set_xlabel(feature)
    ax.set_ylabel("SHAP value")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5))
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.grid(False)


def choose_panels(tables):
    """Check that both SHAP tables come from the same run and rank descriptors using unrounded values."""
    ranks = tables["SHAP_importance"].copy()
    raw = tables["SHAP_values"].copy()
    check(set(ranks.target)==set(raw.target)==set(TARGETS), "Both SHAP tables must contain the same five targets.")
    check(not ranks.duplicated(["target","feature"]).any(), "The SHAP rankings contain duplicate target and descriptor pairs.")
    check(not raw.duplicated(["target","Name","feature"]).any(), "The SHAP table contains duplicate records for the same target, compound, and descriptor.")
    check(np.isfinite(raw[["shap_value","feature_value"]].to_numpy(float)).all(), "SHAP values and descriptor values must be finite.")
    panels = {}
    for t in TARGETS:
        rank = ranks[ranks.target==t].sort_values("rank").reset_index(drop=True)
        values = raw[raw.target==t].copy()
        method = rank.model.iloc[0]
        check(set(rank.model)==set(values.model)=={method}, f"The SHAP tables identify different models for {t}.")
        check(set(rank.feature)==set(values.feature), f"The SHAP tables contain different descriptors for {t}.")
        check(rank["rank"].tolist()==list(range(1,len(rank)+1)), f"Descriptor ranks for {t} must be consecutive and start at 1.")
        check(values.Name.nunique()==N_TRAIN and len(values)==len(rank)*N_TRAIN,
              f"Incomplete SHAP data for {t}. Each descriptor must have values for {N_TRAIN} distinct compounds.")
        averages = values.shap_value.abs().groupby(values.feature).mean().loc[rank.feature]
        check(np.allclose(averages.to_numpy(),rank.mean_abs_shap,atol=1e-8,rtol=1e-6)
              and (np.diff(rank.mean_abs_shap)<=1e-10).all(), f"The recorded SHAP values and descriptor rankings disagree for {t}.")
        mean = rank.mean_abs_shap.to_numpy(float)
        expected = 100*mean/mean.sum() if mean.sum()>0 else np.zeros_like(mean)
        check(np.allclose(expected,rank.share_pct.to_numpy(float),atol=1e-6),f"Relative contributions for {t} are inconsistent with the mean absolute SHAP values.")
        panels[t] = (rank,values,method)
    return panels


# 8B. Use a common inner radius and scale bar lengths to the largest mean absolute SHAP value for the model.
# Place the descriptor name above its mean absolute SHAP value and relative contribution.
def draw_ring(fig, rect, rank, vertical=False):
    x0,y0,w,h = rect
    width,height = fig.get_size_inches()
    cx,cy = P["ring_center"]
    rw = P["ring_diameter"]/width
    rh = P["ring_diameter"]/height
    ax = fig.add_axes([x0+w*cx-rw/2,y0+h*cy-rh/2,rw,rh],projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_axis_off()
    n = len(rank)
    theta = np.arange(n)*2*np.pi/n
    inner = P["ring_hole"]
    outer = inner+1
    ax.set_ylim(0,outer)
    colors = [P["shap_palette"][j%len(P["shap_palette"])] for j in range(n)]
    ang_width = 2*np.pi/n*P["ring_width"]
    means = rank.mean_abs_shap.to_numpy(float)
    lengths = means/means.max() if means.max()>0 else np.zeros(n)
    ax.bar(theta,np.ones(n),width=ang_width,bottom=inner,color=P["ring_track"],edgecolor="none")
    ax.bar(theta,lengths,width=ang_width,bottom=inner,color=colors,edgecolor="none")
    ax.text(0,0,P["ring_center_text"],ha="center",va="center",
            fontsize=P["ring_center_size"],linespacing=1.03,color=P["ink"])
    if vertical:
        vertical_ring_labels(fig,rect,rank,theta)
        return
    for angle,row in zip(theta,rank.itertuples(index=False)):
        # Position labels in figure coordinates. Align side labels toward the ring and center the top and bottom labels.
        dx,dy = np.sin(angle),np.cos(angle)
        x = x0+w*cx+dx*rw*.5*(1+P["ring_label_gap"])
        y = y0+h*cy+dy*rh*.5*(1+P["ring_label_gap"])
        align = "center" if abs(dx)<.12 else ("left" if dx>0 else "right")
        if align=="center":
            y += np.sign(dy)*(P["ring_number_size"]*.96)/(72*height)
        label = f"{row.mean_abs_shap:.{P['bar_digits']}f} ({row.share_pct:.{P['percent_digits']}f}%)"
        fig.text(x,y,row.feature,ha=align,va="bottom",fontsize=P["ring_name_size"],color=P["ink"])
        fig.text(x,y,label,ha=align,va="top",fontsize=P["ring_number_size"],color=P["ink"])


def draw_swarm_panel(fig, rect, rank, values, cmap):
    x0,y0,w,h = rect
    x,y,width,height = P["bee_rect"]
    ax = fig.add_axes([x0+x*w,y0+y*h,width*w,height*h])
    draw_bees(fig,ax,rank,values,cmap)
    ax.set_xlabel("SHAP value",fontsize=P["bee_xlabel"])
    ax.tick_params(axis="x",labelsize=P["bee_xtick"])
    key = fig.add_axes([x0+(x+width+P["colorbar_gap"])*w, y0+(y+.07*height)*h,
                        w*P["colorbar_width"],h*height*.86])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0,1),cmap=cmap),
                      cax=key,ticks=[0,1])
    cb.ax.set_yticklabels(["Low","High"],fontsize=P["note"])
    cb.ax.tick_params(length=0)
    cb.outline.set_visible(False)
    cb.ax.set_ylabel("Feature value",fontsize=P["note"],labelpad=-9)



# 8C. Layout for vertical composite figures and the multi-model overview
def vertical_size(src):
    """Estimate the reference panel width and retrieve the full exported height of Figure 1 when available."""
    import re
    from PIL import Image
    # Derive the reference width from the Figure 1 layout using an equal aspect ratio.
    ref = plt.figure(figsize=P["model_size"])
    ref.subplots_adjust(**P["model_layout"])
    ax = ref.add_subplot(2,3,2)
    ax.set_aspect("equal")
    width = ax.get_position().width*ref.get_figwidth()
    height = ref.get_figheight()
    plt.close(ref)
    png_h = pdf_h = None
    pdf = src/"Fig1_models.pdf"
    png = src/"Fig1_models.png"
    if pdf.is_file():
        # Read the uncompressed MediaBox dimensions in points from the single-page Matplotlib PDF.
        m = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+[\d.]+\s+([\d.]+)\s*\]",pdf.read_bytes())
        if m:
            pdf_h = float(m.group(1))/72
    if png.is_file():
        with Image.open(png) as img:
            dpi = round(img.info.get("dpi",(P["dpi"],P["dpi"]))[1])
            # Add a small tolerance to prevent floating-point truncation from dropping a pixel row.
            png_h = (img.height+.0001)/dpi
    if not (pdf_h or png_h):
        print("No exported Figure 1 was found. Using the full figure height from model_size.")
    height = pdf_h or png_h or height
    print(f"Vertical SHAP figure dimensions: {width:.4f} by {height:.4f} inches.")
    return width,height,png_h or height


def vertical_ring_labels(fig,rect,rank,theta):
    """Route labels around the top and bottom of a narrow ring plot and connect them to their sectors with leader lines."""
    x0,y0,w,h = rect
    fw,fh = fig.get_size_inches()*72
    cx = x0+w*P["ring_center"][0]
    cy = y0+h*P["ring_center"][1]
    radius = P["ring_diameter"]*36
    step = (P["ring_name_size"]+P["ring_number_size"])*1.27
    sides = np.sin(theta)
    verticals = np.cos(theta)
    # Center the top and bottom labels and group the remaining labels by side.
    for j,row in enumerate(rank.itertuples(index=False)):
        dx,dy = sides[j],verticals[j]
        sign = 1 if dy>=-1e-8 else -1
        if abs(dx)<.12:
            x = cx
            off = radius+step+P["ring_label_gap"]*radius
        else:
            x = x0+w*(.845 if dx>0 else .255)
            off = radius+P["ring_label_gap"]*radius
            # Stagger additional labels on each side according to the polar angle of the corresponding sector.
            nearer = sum(a*dx>.001 and (b>=-1e-8)==(sign>0) and abs(b)<abs(dy)-1e-6
                         for a,b in zip(sides,verticals))
            off += step*nearer
            line_x = cx+dx*(radius+1.5)/fw
            line_end = x+np.sign(dx)*.045*w
            fig.add_artist(Line2D([line_x,line_end],
                           [cy+dy*(radius+1.5)/fh,cy+sign*(off-step*.49)/fh],
                           transform=fig.transFigure,lw=P["grid_lw"],color=P["axis"]))
        y = cy+sign*off/fh
        label = f"{row.mean_abs_shap:.{P['bar_digits']}f} ({row.share_pct:.{P['percent_digits']}f}%)"


        gap = 0.005  # Vertical gap between the descriptor name and its SHAP statistics.

        fig.text(x, y + gap, row.feature,
                 ha="center", va="bottom",
                 fontsize=P["ring_name_size"],
                 color=P["ink"])

        fig.text(x, y, label,
                 ha="center", va="top",
                 fontsize=P["ring_number_size"],
                 color=P["ink"])


def vertical_swarm(fig,rect,rank,values,cmap):
    """Draw a beeswarm plot across the column with the feature value colorbar on the right."""
    x0,y0,w,h = rect
    right = .84
    b = fig.add_axes([x0+.085*w,y0+.14*h,(right-.085)*w,.84*h])
    draw_bees(fig,b,rank,values,cmap,vertical=True)
    b.set_xlabel("SHAP value",fontsize=P["bee_xlabel"])
    b.tick_params(axis="x",labelsize=P["bee_xtick"])
    key = fig.add_axes([x0+(right+P["colorbar_gap"])*w,y0+.20*h,
                        w*P["colorbar_width"],.72*h])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0,1),cmap=cmap),
                      cax=key,ticks=[0,1])
    cb.ax.set_yticklabels(["Low","High"],fontsize=P["note"])
    cb.ax.tick_params(length=0)
    cb.outline.set_visible(False)
    cb.ax.set_ylabel("Feature value",fontsize=P["note"],labelpad=-9)


def draw_shap_figures(tables,out,font_path,fig1_dir=None):
    panels = choose_panels(tables)
    cmap = LinearSegmentedColormap.from_list("features",P["shap_gradient"])
    width,height = P["panel_size"]
    col_w = 4.5  # Width of each composite column, in inches.
    col_h = 8  # Height of each composite column, in inches.
    png_h = col_h  # Match the PNG height to the column height.
    num = len(panels)
    index = []
    if P["pair_preview"]:
        overview = plt.figure(figsize=(num*col_w,col_h))

    def draw_column(fig,col,count):
        x0,w = col/count,1/count
        draw_ring(fig,(x0,.478,w,.466),rank,vertical=True)
        vertical_swarm(fig,(x0,0,w,.47),rank,raw,cmap)
        if P["pair_title"]:
            x,y = P["pair_title_xy"]
            text = title if count==1 else f"({chr(97+col)})  {title}"
            fig.text(x0+x*w,1-(1-y)*.50,text,ha="left",va="top",fontsize=P["pair_title_size"])
        if col:
            fig.add_artist(Line2D([x0,x0],[.035,.965],transform=fig.transFigure,
                                  color=P["grid"],lw=P["grid_lw"]))

    for i,(t,(rank,raw,method)) in enumerate(panels.items(),1):
        title = f"{target_label(t)}   /   {method}"
        name = f"SHAP_composite/{i:02d}_{t}_Ring_Beeswarm"
        left = f"SHAP_main/{i:02d}_L_{t}_Ring"
        right = f"SHAP_main/{i:02d}_R_{t}_Beeswarm"
        fig = plt.figure(figsize=(col_w,col_h))
        draw_column(fig,0,1)
        save_plot(fig,out,name,font_path,fixed=True,png_height=png_h)
        if P["pair_preview"]:
            draw_column(overview,i-1,num)
        if P["export_singles"]:
            for filename in (left,right):
                single = plt.figure(figsize=(width,height))
                if filename==left:
                    draw_ring(single,(0,0,1,1),rank)
                else:
                    draw_swarm_panel(single,(0,0,1,1),rank,raw,cmap)
                if P["panel_title"]:
                    single.text(.035,.965,title,ha="left",va="top",fontsize=P["pair_title_size"])
                save_plot(single,out,filename,font_path,fixed=True)
        for item in rank.itertuples(index=False):
            depname = ""
            if P["all_dependencies"]:
                import re
                feat = item.feature
                safe = re.sub(r'[^a-zA-Z0-9_+.-]+','_',feat)
                depname = f"SHAP_other/{i:02d}_{t}_{item.rank:02d}_Dependence_{safe}"
                df = plt.figure(figsize=(width,height))
                l,r = P["dep_bounds"]
                b,u = P["panel_vertical"]
                dependence(df.add_axes([l,b,r-l,u-b]),raw[raw.feature==feat],feat)
                save_plot(df,out,depname,font_path,fixed=True)
            index.append(dict(target=t,model=method,rank=item.rank,feature=item.feature,
                mean_abs_shap=item.mean_abs_shap,share_pct=item.share_pct,combined=name,
                ring=left if P["export_singles"] else "",beeswarm=right if P["export_singles"] else "",
                dependence=depname))
        print(t,method,"Radial bar chart and beeswarm plot exported.",flush=True)
    if P["pair_preview"]:
        save_plot(overview,out,"Fig3_SHAP_pairs",font_path,fixed=True,png_height=png_h)
    pd.DataFrame(index).to_csv(out/"SHAP_plot_index.csv",index=False,encoding="utf-8-sig")


def shap_only(font_path, folder=None):
    """Redraw SHAP figures from saved tables, defaulting to the latest complete run without fitting or evaluating models."""
    keys = ("SHAP_values","SHAP_importance")
    def complete(d):
        return all((d/(name+".csv")).is_file() for name in keys)
    if folder is not None:
        src = Path(folder).expanduser().resolve()
    else:
        sources = [d for d in OUTPUT.glob("*") if d.is_dir() and complete(d)]
        if not sources and OUTPUT.exists():
            sources = [d for d in OUTPUT.glob("*/Figures_*") if d.is_dir() and complete(d)]
        if not sources and complete(ROOT):
            sources = [ROOT]
        check(bool(sources),"SHAP tables not found. Run the full analysis or specify a directory containing both tables after --shap-only.")
        src = max(sources,key=lambda d:d.name)
    check(complete(src),"The selected directory must contain both SHAP_values.csv and SHAP_importance.csv.")
    print("Loading saved SHAP tables from",src)
    tables = {k:pd.read_csv(src/(k+".csv"),encoding="utf-8-sig",float_precision="round_trip",
                            dtype={"Name":str,"feature":str}) for k in keys}
    out = src / datetime.now().strftime("SHAP_figures_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    configure_plots(out)
    draw_shap_figures(tables,out,font_path,fig1_dir=src)
    print("SHAP figures and index saved to",out)


# 9. Offline reporting and figure regeneration
def write_report(tables, out):
    perf = tables["performance"].copy()
    perf["inside"] = perf.n_in.astype(str) + "/" + perf.n_ext.astype(str)
    perf = perf[["target","model","R2_CV","RMSE_CV","R2_ext","RMSE_ext","MAE_ext",
                 "Spearman_ext","inside"]]
    perf.columns = ["Target","Selected model","Five-fold R²","Five-fold RMSE","External R²","External RMSE",
                    "External MAE","External ρ","Within AD / Total"]
    details = tables["external_AD"].copy()
    details["in_AD"] = details.in_AD.map({True:"Within AD",False:"Outside AD"})
    details.columns = ["Target","Selected model","Compound","Reference","Prediction","Residual","Absolute error",
                       "AD status","Mean neighbor distance","Threshold","Distance ratio","Nearest training compounds"]
    details.to_csv(out/"validation_details.csv",index=False,encoding="utf-8-sig")
    def table(frame):
        # Escape cell contents with pandas before formatting the designated target columns. Preserve the original names in CSV files.
        result = frame.to_html(index=False, border=0, float_format=lambda x:f"{x:.4f}",
                             na_rep="Undefined").replace("<td>Outside AD</td>",'<td class="warn">Outside AD</td>')
        if P["target_subscript"] and "Target" in frame.columns:
            for t in TARGETS:
                result = result.replace(f"<td>{t}</td>", f"<td>S<sub>{t[1:]}</sub></td>")
        return result
    def picture(name):
        if not (out/f"{name}.png").is_file():
            return f"<p>See the {name} figure in the same directory.</p>"
        raw = base64.b64encode((out/f"{name}.png").read_bytes()).decode("ascii")
        return f'<img alt="{name}" src="data:image/png;base64,{raw}">'
    fit_note = {"oof":"The least-squares line relates the 35 out-of-fold predictions to their reference values. The fit excludes external validation data.",
                "both":"Separate least-squares lines show the relationships between predicted and reference values for the cross-validation and external validation sets.",
                "none":"No fitted line is shown."}[P["fit"]]
    if P["identity"]:
        fit_note += " The identity line (y = x) indicates perfect agreement."
    shap_html = ""
    if "SHAP_importance" in tables:
        shap_html = """<h2>SHAP analysis of selected models</h2>
        <p>Each radial chart ranks descriptors clockwise from the top. Labels report the mean absolute SHAP value and its percentage of the model total.
        The longest colored bar represents the largest mean absolute SHAP value in that model. Gray indicates the unfilled portion of each bar.
        The beeswarm plot follows the same order. Each point represents one training compound. Its horizontal position gives the signed contribution relative to the model baseline. Blue and red indicate low and high descriptor values within each row.
        The same 35 training compounds serve as the background and the samples being explained. Correlated descriptors may share contributions. SHAP values do not establish causality.</p>"""
        if P["pair_preview"]:
            shap_html += picture("Fig3_SHAP_pairs")
        else:
            for i,t in enumerate(TARGETS,1):
                shap_html += picture(f"SHAP_composite/{i:02d}_{t}_Ring_Beeswarm")
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1"><title>PAE model validation</title>
    <style>
    body,body *{font-family:"Times New Roman","Songti SC","SimSun","Noto Serif CJK SC",serif;
                font-weight:700}
    body{font-size:16px;line-height:1.6;color:#193851;margin:3% auto;max-width:1100px;padding:1em}
    table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
    td,th{padding:7px 10px;text-align:right}th{background:#193851;color:white}
    tr:nth-child(even){background:#edf5f8}.warn{color:#a63c19;font-weight:bold}
    img{width:100%}section{overflow:auto}h2{margin-top:2em}</style><body>"""
    html += f"""<h1>PAE models and external validation</h1>
    <p>All models used the same five folds for the {N_TRAIN} training compounds. For each target, the selected model had the lowest pooled out-of-fold RMSE.
    External validation metrics include all {N_EXT} compounds. The symbol ρ denotes the Spearman rank correlation coefficient.</p>
    <section>{table(perf)}</section>
    <details><summary>Model descriptors in input order</summary>
    <section>{table(tables["features_used"])}</section></details>
    <h2>Model comparison and predictive performance</h2><p>{fit_note} All metrics use the original predictions. Figure 1a reports R² calculated from pooled out-of-fold predictions. Figures 1b–f show the external validation R² and RMSE of each selected model.</p>{picture('Fig1_models')}
    <h2>Applicability domain (AD)</h2><p>For each target, descriptors were standardized using training means and standard deviations. The AD distance is the mean Euclidean distance to the {K} nearest training compounds. Each training compound was excluded from its own neighbor search.
    The empirical threshold is the {QUANTILE:.0%} quantile of the training distances. A distance-to-threshold ratio above 1 indicates a prediction outside the AD.
    Proximity to training compounds in descriptor space does not guarantee accurate predictions.</p>{picture('Fig2_AD')}
    {shap_html}<h2>Results by compound</h2><p>Residuals equal reference values minus predictions. Positive residuals indicate underestimation. AD classifications use unrounded values.</p>
    <section>{table(details)}</section></body></html>"""
    (out/"report.html").write_text(html,encoding="utf-8")
    print(perf.round(4).to_string(index=False))


def replot(font_path, folder=None, from_models=False):
    """Redraw figures from saved tables and recompute SHAP values from trusted models only when --from-models is specified."""
    keys = ["summary", "final", "features_used", "predictions",
            "performance", "external_AD", "AD_training"]
    if folder is not None:
        source = Path(folder).expanduser().resolve()
    else:
        sources = [p for p in OUTPUT.glob("*") if p.is_dir() and
                   all((p / (k + ".csv")).is_file() for k in keys)]
        if not sources:
            raise FileNotFoundError("No complete results were found. Run the script once without --replot.")
        source = max(sources, key=lambda p: p.name)
    print("Regenerating figures from", source)
    tables = {k: pd.read_csv(source / (k+".csv"), encoding="utf-8-sig") for k in keys}
    config = source / "run.json"
    if config.is_file():
        settings = json.loads(config.read_text(encoding="utf-8"))
        check(settings.get("ad_k", K) == K and settings.get("ad_quantile", QUANTILE) == QUANTILE,
              "The saved AD settings differ from the current K and QUANTILE. Restore the original values before regenerating the figures.")
    check(len(tables["external_AD"]) == len(TARGETS)*N_EXT and
          len(tables["AD_training"]) == len(TARGETS)*N_TRAIN, "The sample counts in the saved tables do not match the current configuration.")
    names = ("SHAP_values","SHAP_importance","SHAP_check")
    if all((source/(name+".csv")).is_file() for name in names):
        for name in names:
            tables[name] = pd.read_csv(source/(name+".csv"), encoding="utf-8-sig")
    elif from_models:
        # Verify inputs and model compatibility for earlier runs. Load only trusted model files.
        data, packages = {}, {}
        for r in tables["final"].itertuples(index=False):
            t = r.target
            check(t in TARGETS,"Invalid target name.")
            pack = joblib.load(source/f"best_AD_{t}.joblib")
            check(pack["target"]==t and pack["algorithm"]==r.model, f"The saved model for {t} does not match the selected target or algorithm.")
            ad = pack["ad"]
            check(",".join(ad["features"])==r.features, f"The saved descriptors for {t} differ from those in the model.")
            frame = read_table(TRAIN/f"{t}.csv",N_TRAIN).loc[ad["names"]]
            X = numeric(frame,ad["features"],t)
            check(np.allclose(ad["scaler"].transform(X),ad["reference"],rtol=1e-8,atol=1e-9),
                  f"The current training data for {t} do not match the saved model. Use the original training data.")
            data[t],packages[t] = (X,None),pack
        explain(data,packages,tables)
    else:
        print("SHAP tables were unavailable. Only the model and AD figures were regenerated. Use --from-models to recompute SHAP values from trusted models.")
    out = source / datetime.now().strftime("Figures_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    for name in names:
        if name in tables:
            tables[name].to_csv(out/(name+".csv"),index=False,encoding="utf-8-sig")
    plots(tables, out, font_path)
    write_report(tables, out)
    print("Figures regenerated. Open", out / "report.html")


def fig1_replot(font_path,folder=None):
    """Regenerate Figure 1 from a single set of results without loading models, Excel files, or SHAP tables."""
    required = ("summary", "final", "performance", "predictions", "external_AD")
    def complete(d):
        return all((d/(key+".csv")).is_file() for key in required)
    if folder is None:
        candidates = [d for d in OUTPUT.glob("*") if d.is_dir() and complete(d)]
        check(bool(candidates), "No complete modeling results were found. Run the full analysis or specify an existing results directory.")
        src = max(candidates,key=lambda d:d.name)
    else:
        src = Path(folder).expanduser().resolve()
    check(complete(src), f"The results directory {src} must contain CSV files for {', '.join(required)}.")
    tables = {k:pd.read_csv(src/(k+".csv"),encoding="utf-8-sig",float_precision="round_trip")
              for k in required}
    final = tables["final"]
    check(len(final)==len(TARGETS) and set(final.target)==set(TARGETS),"The list of selected models is incomplete.")
    for r in final.itertuples(index=False):
        t = r.target
        row = tables["performance"].loc[tables["performance"].target==t]
        check(len(row)==1 and row.iloc[0].model==r.model,f"The selected model for {t} differs from the model in the summary table.")
        for key,col,n,suffix in [("predictions","OOF",N_TRAIN,"CV"),("external_AD","predicted",N_EXT,"ext")]:
            df = tables[key]
            d = df[(df.target==t) & (df.model==r.model)]
            check(len(d)==n and d.Name.nunique()==n,f"{t} has incomplete {key} data.")
            vals = metrics(d.actual.to_numpy(),d[col].to_numpy())
            for m in ("R2","RMSE"):
                check(np.isclose(vals[m],row.iloc[0][m+"_"+suffix],equal_nan=True),f"The metrics for {t} in {key} differ from the recorded values.")
    out = src / datetime.now().strftime("Fig1_%Y%m%d_%H%M%S_%f")
    out.mkdir()
    print("Regenerating Figure 1 from",src)
    plots(tables,out,font_path,fig1_only=True)
    print("Figure 1 saved to",out)


def main():
    font_path = publication_font()
    if sys.argv[1:2]==["--fig1-only"]:
        return fig1_replot(font_path,sys.argv[2] if len(sys.argv)>2 else None)
    if sys.argv[1:2]==["--shap-only"]:
        return shap_only(font_path, sys.argv[2] if len(sys.argv)>2 else None)
    if len(sys.argv)>1 and sys.argv[1] in ("--replot", "--from-models"):
        return replot(font_path, sys.argv[2] if len(sys.argv)>2 else None, sys.argv[1]=="--from-models")
    data, ext = load_inputs()
    tables, fitted = train_select(data)
    packages = evaluate(data, ext, tables, fitted)
    explain(data, packages, tables)
    # Create a separate directory for each run to keep model files and results together.
    out = OUTPUT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    for key, table in tables.items():
        table.to_csv(out/f"{key}.csv", index=False, encoding="utf-8-sig")
    for filename, model in fitted.items():
        joblib.dump(model, out/filename, compress=3)
    # Save the descriptor order, scaler, training coordinates, and AD threshold with each selected model.
    for t, package in packages.items():
        joblib.dump(package, out/f"best_AD_{t}.joblib", compress=3)
    inputs = [TRAIN/f"{t}.csv" for t in TARGETS] + [SELECTED, EXTERNAL]
    run = dict(plot_font=FONT_NAME+" Bold", plot_settings=P, shap_background="35 training molecules",
               exact_max=EXACT_MAX, permutations=N_PERMUTATIONS, seed=SEED, folds=5, ad_k=K, ad_quantile=QUANTILE, selection="min pooled RMSE_CV",
               python=platform.python_version(), versions={lib.__name__:lib.__version__ for lib in
               (np,pd,scipy,sklearn,xgboost,joblib,matplotlib)},
               sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs})
    (out/"run.json").write_text(json.dumps(run,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Models and numerical results saved to",out,flush=True)
    plots(tables, out, font_path)
    write_report(tables, out)
    print("Analysis complete. Open",out/"report.html")


if __name__ == "__main__":
    main()
