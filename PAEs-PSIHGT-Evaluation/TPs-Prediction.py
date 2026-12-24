from pathlib import Path
from datetime import datetime
from math import comb
import argparse
import csv
import hashlib
import html
import json
import platform
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import scipy
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

# Input files, model location, and output settings
ROOT = Path(__file__).resolve().parent
INPUTS = {
    "PAEs": "123-descriptor_20D.csv",
    "mPAEs-TPs": "mPAEs-TPs-descriptor_20D.csv",
    "TPs": "123-TPs-descriptor_20D_complete.csv",
}
DRAW_PAGES = False  # Export paginated heatmaps for individual compounds.
LOCAL_MODELS = ROOT                  # Directory containing the five fitted model packages.
OUTPUT = ROOT / "prediction_results"
DPI = 600
DO_SHAP = False                       # Compute SHAP values for the new predictions.
PAGE_SIZE = 24                        # Maximum number of compounds per heatmap page.
FONT_FILE = Path(r"C:\Windows\Fonts\timesbd.ttf")

# Check each model against the training specification. Use the feature order stored in the model package for prediction.
SPEC = {
    "SNT":  ("RF",    "AATSC0s LipinskiFailures minHaaCH AATS6s AATSC1s ATSC2i"),
    "SMEM": ("Ridge", "AATS6s AATS5v SpMax7_Bhs ETA_Eta_L MATS6m AATS4v"),
    "SED":  ("RF",    "AATSC6m MATS6v JGI4 GATS2m JGI3 LipinskiFailures"),
    "SBMP": ("RF",    "JGI3 JGI2 SpMin8_Bhi LipinskiFailures VR1_Dt"),
    "STMP": ("Ridge", "Kier1 AATSC6m AATS5v GATS2m LipinskiFailures SpMin8_Bhi"),
}
TARGETS = list(SPEC)
FEATURES = list(dict.fromkeys(c for _, s in SPEC.values() for c in s.split()))
FILES = {t: f"best_AD_{t}.joblib" for t in TARGETS}
INK, TEAL, OUT = "#17344c", "#087f83", "#bf481c"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_data(path):
    """Check original headers for duplicates and skip blank rows. Allow missing observations but require complete descriptors."""
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found at {path}")
    ext = path.suffix.lower()
    if ext == ".csv":
        try:
            data = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            data = path.read_text(encoding="gb18030")
        from io import StringIO
        rows = list(csv.reader(StringIO(data), strict=True))
        check(rows and rows[0], "The first row of the CSV file must contain the column headers.")
        for i, row in enumerate(rows[1:], 2):
            check(not row or len(row) == len(rows[0]), f"The number of columns in CSV row {i} differs from the header count.")
        raw = pd.DataFrame(rows)
    elif ext == ".xlsx":
        raw = pd.read_excel(path, sheet_name=0, header=None, dtype=object,
                            engine="openpyxl", keep_default_na=False)
    else:
        raise ValueError("Use an .xlsx workbook or a comma-delimited .csv file.")
    check(len(raw) > 0, "The input table is empty.")
    header = [str(x).strip() for x in raw.iloc[0].fillna("")]
    dup = sorted({c for c in header if header.count(c) > 1})
    check(all(header) and not dup, f"Column names must be unique and nonempty. Duplicate names: {dup}")
    missing = [c for c in ["Name"] + FEATURES if c not in header]
    check(not missing, f"Missing required columns. Check capitalization and underscores: {', '.join(missing)}")
    df = raw.iloc[1:].copy()
    df.columns = header
    df = df.apply(lambda s: s.map(lambda v: np.nan if isinstance(v, str) and not v.strip() else v))
    df = df.dropna(how="all")
    check(len(df) > 0, "The table contains only headers. Enter at least one compound starting in row 2.")
    names = df["Name"].fillna("").astype(str).str.strip()
    bad = names.eq("") | names.str.casefold().duplicated(keep=False)
    check(not bad.any(), f"Blank or duplicate compound names were found in rows {(df.index[bad]+1).tolist()[:15]}. Name matching ignores case.")
    result = pd.DataFrame(index=pd.Index(names.to_list(), name="Name"))
    errors = []
    for c in FEATURES + [t for t in TARGETS if t in df]:
        col = df[c]
        num = pd.to_numeric(col.astype(object), errors="coerce").astype(float)
        invalid = ~np.isfinite(num) | col.map(lambda v: isinstance(v, (bool, np.bool_)))
        if c in TARGETS:
            invalid &= col.notna()
        for i in df.index[invalid][:5]:
            errors.append(f"Row {i+1}, {names.loc[i]} / {c}")
        result[c] = num.to_numpy()
    check(not errors, "Check the following cells for missing, nonnumeric, or nonfinite values:\n" + "\n".join(errors[:15]))
    return result


def find_models(folder):
    if folder is None:
        folder = LOCAL_MODELS
    missing = [f for f in FILES.values() if not (folder / f).is_file()]
    if missing:
        raise FileNotFoundError(f"{folder} is missing {', '.join(missing)}\nCopy all five best_AD_*.joblib files from the same training run or specify the original directory with --models.")
    return folder


def load_models(folder):
    print("Loading models from", folder)
    info = folder / "run.json"
    if info.exists():
        old = json.loads(info.read_text(encoding="utf-8-sig")).get("versions", {})
        if old.get("sklearn", sklearn.__version__) != sklearn.__version__:
            raise ValueError(f"The models were trained with scikit-learn {old['sklearn']}. The current version is {sklearn.__version__}. Use the original training environment.")
    packs = {}
    for t, file in FILES.items():
        algo, text = SPEC[t]
        cols = text.split()
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message="Trying to unpickle estimator.*")
                p = joblib.load(folder / file)
        except Exception as exc:
            raise ValueError(f"Could not load {file}. Use the original training environment and check run.json.\n{exc}") from exc
        check(isinstance(p, dict) and p.get("target") == t and p.get("algorithm") == algo
              and "model" in p and "ad" in p, f"Unexpected package format, target, or algorithm in {file}.")
        ad, model = p["ad"], p["model"]
        check(set("features scaler reference names k threshold quantile".split()) <= set(ad),
              f"The applicability domain parameters are incomplete in {file}.")
        check(list(ad["features"]) == cols, f"The descriptor names or order in {file} differ from the training specification.")
        is_rf = isinstance(model, RandomForestRegressor)
        is_ridge = (isinstance(model, Pipeline) and len(model.steps) == 2
                    and isinstance(model[0], StandardScaler) and isinstance(model[-1], Ridge))
        check(is_rf if algo == "RF" else is_ridge, f"Unexpected estimator type in {file}.")
        for item in (model, ad["scaler"]):
            check(item.n_features_in_ == len(cols) and list(getattr(item, "feature_names_in_", cols)) == cols,
                  f"The input columns in {file} do not match the descriptor specification.")
        z = np.asarray(ad["reference"], float)
        check(z.shape == (len(ad["names"]), len(cols)) and np.isfinite(z).all()
              and 0 < ad["k"] < len(z) and np.isfinite(ad["threshold"]) and ad["threshold"] > 0,
              f"Invalid applicability domain parameters in {file}.")
        if packs:
            check(list(ad["names"]) == list(packs["SNT"]["ad"]["names"]),
                  f"The training compounds in {file} differ from those for SNT. Check that all models come from the same run.")
        packs[t] = p
    return packs


def predict(df, packs):
    wide = pd.DataFrame(index=df.index)
    details, stats = [], []
    for t, pack in packs.items():
        ad = pack["ad"]
        x = df.loc[:, ad["features"]]
        # Random forests use raw descriptors. The ridge regression pipeline applies the scaler fitted during training.
        y = np.asarray(pack["model"].predict(x), float).reshape(-1)
        # Use standardized coordinates for applicability domain (AD) checks. Retain zero-distance neighbors for new compounds.
        z = ad["scaler"].transform(x)
        dist = cdist(z, ad["reference"], metric="euclidean")
        idx = np.argsort(dist, axis=1, kind="stable")[:, :ad["k"]]
        d = np.take_along_axis(dist, idx, axis=1).mean(axis=1)
        cut = float(ad["threshold"])
        ratio = d / cut
        check(len(y) == len(x) and np.isfinite([y, ratio]).all(), f"Invalid prediction count, prediction value, or AD distance ratio for {t}.")
        inside = d <= cut
        nearest = [", ".join(str(ad["names"][i]) for i in row) for row in idx]
        actual = df[t].to_numpy() if t in df else np.full(len(x), np.nan)
        ok = np.isfinite(actual)
        a, b = actual[ok], y[ok]
        algo = pack["algorithm"]
        wide[t] = y
        wide[t + "_AD"] = np.where(inside, "IN", "OUT")
        wide[t + "_ratio"] = ratio
        details.append(pd.DataFrame(dict(Name=x.index, target=t, model=algo, predicted=y,
            in_AD=inside, distance=d, threshold=cut, ratio=ratio, nearest=nearest,
            actual=actual, residual=actual-y, absolute_error=np.abs(actual-y))))
        row = dict(target=t, model=algo, n_total=len(y), n_in=int(inside.sum()),
                   n_out=int((~inside).sum()), coverage=float(inside.mean()), threshold=cut,
                   k=ad["k"], quantile=ad["quantile"], n_actual=len(a))
        if len(a):
            e = a-b
            row.update(RMSE=np.sqrt(np.mean(e**2)), MAE=np.mean(abs(e)), R2=np.nan, Spearman=np.nan)
            if len(a) >= 2 and np.ptp(a) > 0:
                row["R2"] = 1 - np.sum(e**2)/np.sum((a-a.mean())**2)
                if np.ptp(b) > 0:
                    row["Spearman"] = spearmanr(a, b)[0]
        stats.append(row)
        print(f"{t:5s} {algo:5s}  Within AD: {inside.sum()}/{len(y)}. Observed values: {len(a)}.")
    wide["n_in_AD"] = sum((wide[t+"_AD"] == "IN").astype(int) for t in TARGETS)
    wide = wide[TARGETS + ["n_in_AD"] + [t+s for t in TARGETS for s in ("_AD", "_ratio")]]
    return wide, pd.concat(details, ignore_index=True), pd.DataFrame(stats)


def verify_old(details, path):
    """Match the nine validation compounds by name and target, then verify predictions and AD results against the saved data."""
    old = pd.read_csv(path, encoding="utf-8-sig", dtype={"Name":str}, keep_default_na=False)
    keys = ["target", "Name"]
    a, b = [f.set_index(keys, verify_integrity=True).sort_index() for f in (details, old)]
    check(a.index.equals(b.index), "Use the original external validation table for verification. Compound names and targets must match external_AD.csv.")
    check(a.model.equals(b.model), "Model identifiers differ from the saved validation results.")
    for col in ("predicted", "distance", "threshold", "ratio"):
        diff = np.abs(a[col].to_numpy(float)-b[col].to_numpy(float))
        print(f"Maximum absolute difference for {col}: {diff.max():.3g}")
        check(np.all(diff <= 1e-8), f"Values in {col} differ from the saved results. Check the model run, software versions, and input precision.")
    check(a.in_AD.astype(str).str.lower().equals(b.in_AD.astype(str).str.lower()), "The applicability domain classifications differ from the saved values.")
    print(f"Verification passed for all {len(a)} predictions.")


def explain(df, wide, packs):
    """Compute exact interventional SHAP values using a single background row for all excluded features in each evaluation."""
    contributions, checks = [], []
    for t, pack in packs.items():
        print("Computing SHAP values for new compounds. Target:", t, flush=True)
        ad, model = pack["ad"], pack["model"]
        cols = ad["features"]
        bg = ad["scaler"].inverse_transform(np.asarray(ad["reference"], float))
        base = float(np.mean(model.predict(pd.DataFrame(bg, columns=cols))))
        x = df[cols].to_numpy(float)
        n, p = x.shape
        full = (1 << p)-1
        masks = np.arange(1, full)[:, None]
        keep = (masks & (1 << np.arange(p))) != 0
        pred = wide[t].to_numpy()
        phi = np.zeros_like(x)
        size = max(1, 120000 // ((full-1)*len(bg)))
        for start in range(0, n, size):
            sl = slice(start, start+size)
            batch = x[sl]
            v = np.empty((full+1, len(batch)))
            v[0], v[-1] = base, pred[sl]
            hybrid = np.where(keep[:, None, None, :], batch[None, :, None, :], bg[None, None, :, :])
            frame = pd.DataFrame(hybrid.reshape(-1, p), columns=cols)
            v[1:-1] = model.predict(frame).reshape(full-1, len(batch), len(bg)).mean(axis=2)
            for mask in range(full):
                w = 1 / (p * comb(p-1, bin(mask).count("1")))
                for j in range(p):
                    bit = 1 << j
                    if not (mask & bit):
                        phi[sl, j] += w*(v[mask | bit]-v[mask])
        err = np.abs(base+phi.sum(axis=1)-pred)
        check(np.isfinite(err).all() and err.max() < 1e-6, f"The SHAP additivity check failed for {t}.")
        checks.append(pd.DataFrame(dict(Name=df.index, target=t, base=base, sum_SHAP=phi.sum(axis=1),
                                        predicted=pred, abs_error=err)))
        for j, c in enumerate(cols):
            contributions.append(pd.DataFrame(dict(Name=df.index, target=t, feature=c,
                feature_value=x[:, j], shap_value=phi[:, j], AD=wide[t+"_AD"].to_numpy())))
    return pd.concat(contributions, ignore_index=True), pd.concat(checks, ignore_index=True)

# Plotting conventions for English titles and original target identifiers
def configure_font():
    paths = [ROOT / "timesbd.ttf", FONT_FILE]
    try:
        paths.append(Path(fm.findfont(fm.FontProperties(family="Times New Roman", weight="bold"),
                                       fallback_to_default=False)))
    except ValueError:
        pass
    family = "DejaVu Serif"
    for path in paths:
        if path.is_file():
            fm.fontManager.addfont(str(path))
            family = fm.FontProperties(fname=str(path)).get_name()
            print("Plot font:", family, "Bold", path)
            break
    else:
        print("Could not locate timesbd.ttf. Using DejaVu Serif Bold.")
    mpl.rcParams.update({"font.family": family, "font.weight": "bold", "font.size": 11,
                         "axes.titleweight": "bold", "axes.labelweight": "bold",
                         "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#9db2bd",
                         "xtick.color": INK, "ytick.color": INK, "axes.unicode_minus": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white"})
    return family


def save_figure(fig, out, stem, dpi):
    try:
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{stem}.{ext}", bbox_inches="tight", pad_inches=.14,
                        dpi=dpi if ext == "png" else 150, facecolor="white")
    finally:
        plt.close(fig)


def valstr(v):
    if 0.0001 <= abs(v) < 1000 or v == 0:
        return f"{v:.4f}"
    return f"{v:.3g}"


def heatmaps(wide, out, dpi, pages):
    # Use a common range per target across pages. Map constant columns and single observations to the midpoint of the color scale.
    values = wide[TARGETS].to_numpy()
    ratio = wide[[t+"_ratio" for t in TARGETS]].to_numpy()
    span = np.ptp(values, axis=0)
    relative = np.divide(values-values.min(axis=0), span, where=span > 0,
                         out=np.full_like(values, .5))
    cmap = LinearSegmentedColormap.from_list("score", ["#edf5fa", "#acdcd9", "#42aaa9", "#134969"])
    # Use numeric IDs for names unsuitable for display. The file labels.csv maps each ID to its original name.
    labels = []
    for i, name in enumerate(wide.index, 1):
        if name.isascii() and name.isprintable() and len(name) <= 24 and "$" not in name:
            labels.append(name)
        else:
            labels.append(f"#{i:03d}")
    if len(set(labels)) != len(labels):
        labels = [f"#{i:03d}" for i in range(1, len(wide)+1)]
    pd.DataFrame({"sample_no":np.arange(1,len(wide)+1), "plot_label":labels, "Name":wide.index}).to_csv(
        out / "labels.csv", index=False, encoding="utf-8-sig")
    if not pages:
        return
    for start in range(0, len(wide), PAGE_SIZE):
        sl = slice(start, start+PAGE_SIZE)
        n = len(labels[sl])
        for ad_mode in (False, True):
            fig, ax = plt.subplots(figsize=(9.1, 1.65+.38*n))
            fig.subplots_adjust(top=1-.82/fig.get_figheight(), bottom=.54/fig.get_figheight(), left=.24, right=.99)
            if ad_mode:
                title = "Applicability domain"
                caption = "Mean neighbor distance / threshold       IN ≤ 1       OUT > 1 (*)"
                stem = "02_AD"
            else:
                title = "Predicted values"
                caption = "Darker shades indicate higher values within each column.     * Outside AD"
                stem = "01_predictions"
            ax.annotate(title, (0, 1), xycoords="axes fraction", xytext=(0, 27),
                        textcoords="offset points", fontsize=16, ha="left", va="bottom")
            ax.annotate(caption, (0, 0), xycoords="axes fraction", xytext=(0, -13),
                        textcoords="offset points", fontsize=10, ha="left", va="top")
            ax.set_xlim(0, 5)
            ax.set_ylim(n, 0)
            ax.set_xticks(np.arange(5)+.5)
            ax.set_xticklabels(TARGETS)
            ax.xaxis.tick_top()
            ax.set_yticks(np.arange(n)+.5)
            ax.set_yticklabels(labels[sl], fontsize=10)
            ax.tick_params(length=0, pad=5)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for i in range(n):
                for j in range(5):
                    r = ratio[start+i, j]
                    outside = r > 1
                    if ad_mode:
                        bg = "#ffdfc9" if outside else "#e0f2ef"
                        color = OUT if outside else "#075e60"
                        label = f"{r:.3f}" if r < 1000 else f"{r:.3g}"
                    else:
                        level = relative[start+i, j]
                        bg = cmap(level)
                        color = "white" if level > .71 else "#102f46"
                        label = valstr(values[start+i, j])
                    ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=bg, ec="white", lw=1.5))
                    ax.text(j+.5, i+.5, label + (" *" if outside else ""),
                            ha="center", va="center", color=color, fontsize=10.5)
            save_figure(fig, out, f"{stem}_{start//PAGE_SIZE+1:02d}", dpi)


def point_panels(detail, out, dpi, observed=False):
    """Plot each target on its own scale using one-based input indices or compare predictions with observations against the identity line."""
    fig, grid = plt.subplots(2, 3, figsize=(11.6, 6.8))
    fig.subplots_adjust(hspace=.50, wspace=.35, left=.085, right=.97, bottom=.11, top=.91)
    for ax, t in zip(grid.flat, TARGETS):
        rows = detail[detail.target == t].reset_index(drop=True)
        if observed:
            rows = rows[rows.actual.notna()]
        n = len(rows)
        if not n:
            ax.text(.5, .5, f"{t}\nNo observations", transform=ax.transAxes, ha="center")
            ax.set_axis_off()
            continue
        ax.set_title(f"{t}   {SPEC[t][0]}   (n = {n})", fontsize=12, loc="left", pad=9)
        x = rows.actual.to_numpy() if observed else np.arange(1, n+1)
        y = rows.predicted.to_numpy()
        inside = rows.in_AD.to_numpy()
        if observed:
            lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
            pad = .09*(hi-lo) if hi > lo else .05*(abs(hi) or 1)
            lim = (lo-pad, hi+pad)
            ax.plot(lim, lim, "--", lw=1.2, color="#78909c")
            ax.set(xlim=lim, ylim=lim, aspect="equal")
        else:
            ax.set_xlim(.5, n+.5)
            if n < 7:
                ax.set_xticks(x)
            else:
                ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        for mask, col, marker in [(inside, TEAL, "o"), (~inside, OUT, "^")]:
            ax.scatter(x[mask], y[mask], s=37 if n <= 100 else 13, color=col, marker=marker,
                       edgecolors="white", linewidths=.4, zorder=3, alpha=.9)
        ax.grid(axis="y", color="#e2ebef")
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9)
        ax.set_xlabel("Observed" if observed else "Sample number")
        ax.set_ylabel("Predicted")
    legend = grid.flat[5]
    legend.set_axis_off()
    legend.text(.03, .84, "Observed vs. predicted" if observed else "Model predictions",
                fontsize=14, transform=legend.transAxes)
    for y0, title, col, m in [(.63,"Inside AD",TEAL,"o"),(.47,"Outside AD",OUT,"^")]:
        legend.scatter([.065], [y0], s=54, color=col, marker=m, transform=legend.transAxes)
        legend.text(.14, y0, title, va="center", transform=legend.transAxes)
    legend.text(.03, .23, "Dashed line indicates equality." if observed else "Numbers follow input order.",
                transform=legend.transAxes, fontsize=10)
    save_figure(fig, out, "04_observed" if observed else "03_profiles", dpi)


def plot_shap(values, out, dpi):
    fig, grid = plt.subplots(2, 3, figsize=(12.2, 6.6))
    fig.subplots_adjust(hspace=.55, wspace=.78, left=.115, right=.96, bottom=.12, top=.92)
    for ax, t in zip(grid.flat, TARGETS):
        part = values[values.target == t]
        strength = part.shap_value.abs().groupby(part.feature).mean().sort_values()
        ax.barh(strength.index, strength.values, color=TEAL, height=.60)
        ax.tick_params(labelsize=9)
        ax.set_title(f"{t}   {SPEC[t][0]}", loc="left")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlabel("Mean absolute SHAP value", fontsize=10)
    ax = grid.flat[5]
    ax.set_axis_off()
    ax.text(0, .72, "Feature contributions", fontsize=14, transform=ax.transAxes)
    ax.text(0, .48, "Averaged over the input samples.\nTraining molecules form the background.",
            linespacing=1.6, fontsize=10, transform=ax.transAxes)
    save_figure(fig, out, "05_SHAP", dpi)


def write_report(out, wide, stats, font, verified, group):
    total = len(wide)
    inside = int((wide.n_in_AD == 5).sum())
    def table(df):
        return df.to_html(index=False, escape=True, border=0, na_rep="—",
                          float_format=lambda x: f"{x:.5g}")
    names = {"01":"Predicted values for the five indices", "02":"Applicability domain distance ratios", "03":"Compounds in input order",
             "04":"Observed and predicted values", "05":"Descriptor contributions for this group"}
    figures = []
    for p in sorted(out.glob("*.png")):
        label = names[p.name[:2]]
        figures.append(f'<h2>{label}</h2><a href="{p.stem}.pdf">Open vector PDF</a>'
                       f'<img loading="lazy" src="{p.name}" alt="{label}">')
    links = "&emsp;".join(f'<a href="{p.name}">{p.name}</a>' for p in sorted(out.glob("*.csv")))
    score = ""
    if stats.n_actual.sum():
        score = ("<h2>Comparison with observations</h2><p>Each metric uses all available observations for that target, including compounds outside the AD. A dash indicates an undefined metric. "
                 "Independent validation requires data excluded from both training and model selection.</p>" +
                 table(stats[["target","n_actual","R2","RMSE","MAE","Spearman"]]))
    preview = wide[TARGETS].copy()
    for c in TARGETS:
        preview[c] = [valstr(x)+(" *" if flag == "OUT" else "")
                      for x, flag in zip(preview[c], wide[c+"_AD"])]
    preview["Targets within AD"] = wide.n_in_AD
    status = "All records matched the saved external_AD.csv file." if verified else ""
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Predictions for five PAE indices</title>
<style>body{{font:16px/1.65 "Microsoft YaHei",sans-serif;color:#18374e;max-width:1050px;margin:40px auto;padding:0 20px}}
h1{{border-bottom:3px solid #087f83}}h2{{margin:30px 0 5px}}a{{color:#007174}}img{{width:100%;display:block;margin:12px 0 35px}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}tr:nth-child(even){{background:#f0f6f7}}
th,td{{text-align:right;padding:7px}}th{{background:#184258;color:white}}td:first-child,th:first-child{{text-align:left}}
section{{overflow:auto}}strong{{color:#b24522}}</style><a href="../report.html">Back to the summary report</a><h1>{html.escape(group)} predictions for five indices</h1>
<p>Of {total} compounds, {inside} fall within the applicability domain (AD) of all five models. <strong>Compounds outside at least one AD: {total-inside}.</strong> {status}</p>
<p>An asterisk marks a prediction outside the AD. The distance ratio is the mean distance to the nearest training neighbors divided by the training threshold. An unrounded ratio above 1 indicates a prediction outside the AD. Predictions within the AD may still contain errors.</p>
<p>{links}</p><section>{table(stats[["target","model","n_total","n_in","n_out","coverage","threshold"]])}</section>
<h2>Predictions by compound</h2><p>All {total} rows appear in input order. See predictions.csv for the full results and labels.csv for the correspondence between sample numbers and compound names.</p>
<section>{table(preview.reset_index())}{score}</section>
<p>Figures use {html.escape(font)} Bold and preserve the original prediction scale. In paginated heatmaps, compare colors only within the same target and group.</p>
{''.join(figures)}</html>"""
    (out / "report.html").write_text(page, encoding="utf-8")


def save_csv(out, name, data):
    data.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")


def inspect_inputs(paths):
    """Validate each group separately and report shared names or descriptor vectors across groups without removing records."""
    frames, errors, inventory = {}, [], []
    by_values, by_name, matches, aliases = {}, {}, [], []
    for group, path in paths.items():
        try:
            x = read_data(path)
        except (ValueError, OSError, csv.Error, ImportError) as exc:
            errors.append(f"{path.name}  {exc}")
            continue
        frames[group] = x
        print(f"{group}  {path.name}  {len(x)} rows, {len(FEATURES)} descriptors")
        inventory.append(dict(group=group, source=path.name, rows=len(x),
                              descriptors=len(FEATURES), unique_names=x.index.nunique(),
                              unique_vectors=len(x[FEATURES].drop_duplicates()), sha256=digest(path)))
        for item in x[FEATURES].itertuples(index=True, name=None):
            name, vector = item[0], item[1:]
            for prev, other in by_values.get(vector, []):
                if prev != group:
                    matches.append((prev, other, group, name))
            by_values.setdefault(vector, []).append((group, name))
            for prev, other, old_vector in by_name.get(name.casefold(), []):
                if prev != group:
                    aliases.append((prev, other, group, name, old_vector == vector))
            by_name.setdefault(name.casefold(), []).append((group, name, vector))
    check(not errors, "Check the following input files:\n" + "\n".join(errors))
    cols = ["group_A", "Name_A", "group_B", "Name_B"]
    audits = {
        "input_summary": pd.DataFrame(inventory),
        "matching_descriptors": pd.DataFrame(matches, columns=cols),
        "matching_names": pd.DataFrame(aliases, columns=cols+["same_descriptors"]),
    }
    print(f"Total records: {sum(map(len, frames.values()))}. Cross-group pairs with identical descriptor values: {len(matches)}. "
          f"Cross-group pairs with matching names (case-insensitive): {len(aliases)}. All records were retained.")
    return frames, audits


def group_comparison(wide, stats, out, dpi):
    """Compare groups on a common scale per target, including predictions inside and outside the AD in each box plot."""
    groups = list(wide.group.unique())
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.1))
    fig.subplots_adjust(wspace=.30, hspace=.54, left=.07, right=.98, top=.93, bottom=.10)
    rng = np.random.default_rng(179)
    for ax, t in zip(axes.flat, TARGETS):
        ax.set_title(f"{t}   {SPEC[t][0]}", loc="left", pad=9, fontsize=13)
        for j, group in enumerate(groups, 1):
            part = wide[wide.group == group]
            y = part[t].to_numpy()
            x = j + rng.uniform(-.23, .23, len(y))
            inside = part[t+"_AD"].to_numpy() == "IN"
            for flag, color, marker in [(inside, TEAL, "o"), (~inside, OUT, "^")]:
                ax.scatter(x[flag], y[flag], s=11, alpha=.50, marker=marker,
                           color=color, linewidths=0, zorder=2)
            ax.boxplot(y, positions=[j], widths=.54, manage_ticks=False, showfliers=False,
                       boxprops=dict(color=INK, linewidth=1.2),
                       whiskerprops=dict(color=INK), capprops=dict(color=INK),
                       medianprops=dict(color=INK, linewidth=2.1), zorder=3)
        ax.set_xlim(.5, len(groups)+.5)
        ax.set_xticks(range(1, len(groups)+1))
        ax.set_xticklabels(groups, fontsize=9)
        ax.set_ylabel("Predicted value", fontsize=10)
        ax.grid(axis="y", color="#e6edef", lw=.8)
        ax.tick_params(axis="y", labelsize=9)
        ax.yaxis.set_major_locator(MaxNLocator(5))
    legend = axes.flat[5]
    legend.set_axis_off()
    legend.text(.02,.9,"Applicability domain",fontsize=13,transform=legend.transAxes)
    for y0, col, marker, label in [(.74,TEAL,"o","Inside AD"),(.60,OUT,"^","Outside AD")]:
        legend.scatter([.05],[y0],color=col,marker=marker,s=42,transform=legend.transAxes)
        legend.text(.12,y0,label,va="center",transform=legend.transAxes)
    legend.text(.02,.41,"Boxes include all predictions.",fontsize=10,transform=legend.transAxes)
    for i, g in enumerate(groups):
        legend.text(.02,.27-i*.12,f"{g}   n = {(wide.group==g).sum()}",fontsize=10,
                    transform=legend.transAxes)
    save_figure(fig,out,"group_distributions",dpi)

    cols = TARGETS + ["All five"]
    counts = []
    totals = []
    for group in groups:
        s = stats[stats.group == group].set_index("target").loc[TARGETS]
        sub = wide[wide.group == group]
        counts.append(s.n_in.tolist()+[int((sub.n_in_AD == 5).sum())])
        totals.append(len(sub))
    pct = np.array(counts) / np.array(totals)[:,None]
    cmap = LinearSegmentedColormap.from_list("domain",["#f4f7fa","#b4e1db","#409b9d","#0e425d"])
    fig, ax = plt.subplots(figsize=(10.5, 1.55+.87*len(groups)))
    ax.imshow(pct, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(groups)
    ax.tick_params(length=0, pad=8)
    ax.set_title("Applicability domain coverage", loc="left", fontsize=15, pad=16)
    for i, j in np.ndindex(pct.shape):
        ax.text(j, i, f"{pct[i,j]:.1%}\n{counts[i][j]} / {totals[i]}",
                color="white" if pct[i,j] > .68 else INK, ha="center",va="center",fontsize=10)
    for j in range(1,len(cols)):
        ax.axvline(j-.5, color="white", lw=4 if j == 5 else 1.5)
    for i in range(1,len(groups)):
        ax.axhline(i-.5, color="white", lw=1.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save_figure(fig,out,"group_AD_coverage",dpi)


def compact_map(wide, out, dpi):
    """Plot all groups side by side using the minimum and maximum across groups for each target."""
    all_pred = wide[TARGETS].to_numpy()
    low = all_pred.min(axis=0)
    span = np.ptp(all_pred,axis=0)
    cmap = LinearSegmentedColormap.from_list("prediction", ["#f0f6fa","#84cec4","#0b4568"])
    ad_cmap = mpl.colors.ListedColormap(["#bce3dd","#be451b"])
    groups = list(wide.group.unique())
    fig, axes = plt.subplots(2, len(groups), figsize=(max(5.9,4.2*len(groups)+.35), 8.3),
                             squeeze=False, gridspec_kw={"height_ratios":[1,1]})
    fig.subplots_adjust(left=.08, right=.985, bottom=.11, top=.91, wspace=.25, hspace=.35)
    for i, group in enumerate(groups):
        part = wide[wide.group == group]
        y = part[TARGETS].to_numpy()
        scaled = np.divide(y-low, span, out=np.full_like(y,.5), where=span>0)
        outside = (part[[t+"_AD" for t in TARGETS]] == "OUT").to_numpy()
        for j,(vals, palette) in enumerate([(scaled,cmap),(outside,ad_cmap)]):
            ax = axes[j,i]
            n = len(y)
            ax.imshow(vals, aspect="auto", interpolation="none", vmin=0,vmax=1,cmap=palette)
            ax.set_xticks(range(5))
            ax.set_xticklabels(TARGETS,fontsize=9)
            ax.set_yticks(np.unique(np.linspace(0,n-1,5).astype(int)))
            ax.set_yticklabels([str(int(k)+1) for k in ax.get_yticks()],fontsize=9)
            ax.tick_params(length=0,pad=5)
            for k in range(1,5):
                ax.axvline(k-.5,color="white",lw=1)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_ylabel("Sample number",fontsize=10)
            title = f"{group}   (n = {n})" if j == 0 else f"{group}   AD"
            ax.set_title(title,loc="left",pad=9)
    fig.text(.08,.966,"Predictions",fontsize=15)
    fig.text(.08,.516,"Applicability domain",fontsize=15)
    fig.text(.08,.046,"Darker blue = higher value per target",fontsize=10)
    fig.text(.08,.021,"Green = inside AD     Orange = outside AD",fontsize=10)
    save_figure(fig,out,"group_maps",dpi)


def batch_report(out, paths, wide, totals, audits, font, verified):
    groups = list(paths)
    options = "".join(f'<option>{g}</option>' for g in groups)
    links = "".join(f'<li><a href="{g}/report.html">{g} report</a>&emsp;'
                    f'{html.escape(path.name)}</li>' for g, path in paths.items())
    files = "&emsp;".join(f'<a href="{p.name}">{p.name}</a>' for p in sorted(out.glob("*.csv")))
    charts = [("group_AD_coverage","Applicability domain coverage by target","The final column shows the percentage of records within the applicability domains of all five models."),
              ("group_distributions","Prediction distributions by group","Boxes span the 25th to 75th percentiles. The central line marks the median. The summaries include predictions outside the AD. Horizontal offsets separate overlapping points."),
              ("group_maps","Predictions and applicability domain status","Each column uses the range of values across all groups. Darker colors indicate higher predictions. Constant columns use the midpoint color. Rows follow the original input order within each group.")]
    plots = "".join(f'<h2>{title}</h2><p>{desc} <a href="{stem}.pdf">Vector PDF</a></p>'
                    f'<img src="{stem}.png" alt="{title}" loading="lazy">' for stem,title,desc in charts)
    head = "".join(f"<th>{t}</th>" for t in TARGETS)
    rows = []
    for _, r in wide.iterrows():
        cells = []
        for t in TARGETS:
            star = r[t+"_AD"] == "OUT"
            cells.append(f'<td class="{"out" if star else "in"}" title="AD distance ratio {r[t+"_ratio"]:.8g}">'
                         f'{valstr(r[t])}{" *" if star else ""}</td>')
        rows.append(f'<tr data-group="{r.group}" data-count="{r.n_in_AD}"><td>{r.group}</td>'
                    f'<td>{r.sample_no}</td><td>{html.escape(r.Name)}</td>{"".join(cells)}'
                    f'<td>{r.n_in_AD}/5</td></tr>')
    overview = totals.rename(columns={"group":"Group","records":"Records","all_in":"Within all five ADs",
                                      "any_out":"Outside at least one AD","none_in":"Outside all five ADs",
                                      "training_name_hits":"Training name matches"}).to_html(index=False,border=0)
    status = "All records matched the saved external validation results." if verified else ""
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Batch predictions for five PAE indices</title>
<style>
body{{font:16px/1.65 'Microsoft YaHei',sans-serif;color:#193850;max-width:1120px;margin:32px auto;padding:0 18px}}
h1{{border-bottom:3px solid #147878}}h2{{margin:30px 0 5px}}a{{color:#006f70}}img{{width:100%;display:block;margin:14px 0 26px}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}tr:nth-child(even){{background:#eff6f7}}
th,td{{text-align:right;padding:7px 10px;white-space:nowrap}}th{{background:#193e58;color:white;position:sticky;top:0}}
td:first-child,th:first-child,#lookup td:nth-child(3){{text-align:left}}
section{{overflow:auto;max-height:65vh}}.out{{color:#a13914;background:#fff1e7;font-weight:bold}}
input,select{{font:inherit;padding:5px;margin:4px 6px 10px 0;max-width:90%}}
</style><body>
<h1>Batch predictions for five PAE indices</h1>
<p>Groups: {len(groups)}. Total records: {len(wide)}. Each group retains its original compound names and row order. {status}
An asterisk marks an applicability domain (AD) distance ratio above 1. Interpret these predictions with caution. AD coverage does not measure prediction accuracy.</p>
<section>{overview}</section>
<p>Across groups, {len(audits["matching_descriptors"])} pairs of records share identical values for all 20 descriptors.
The number of pairs with matching names, ignoring case, is {len(audits["matching_names"])}. All records were retained. Identical descriptor values alone cannot establish structural identity.
Check compounds with names matching the training set before treating them as independent validation samples.</p>
<ul>{links}</ul><p>{files}</p>
<h2>Search predictions</h2>
<p>Values appear on the original prediction scale. Hover over a value to see its AD distance ratio. The file all_predictions.csv contains full-precision results.</p>
<input id="search" type="search" aria-label="Compound name" placeholder="Search by compound name">
<select id="grp" aria-label="Select group"><option value="">All groups</option>{options}</select>
<select id="scope" aria-label="Filter by AD status"><option value="">All records</option>
<option value="in">Within all five ADs</option><option value="out">Outside at least one AD</option>
<option value="none">Outside all five ADs</option></select> <span id="count">{len(wide)} shown</span>
<section><table id="lookup"><thead><tr><th>Group</th><th>Sample no.</th><th>Name</th>{head}<th>Within AD</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></section>
{plots}
<p>Figures use {html.escape(font)} Bold. Each group directory contains the corresponding report and data tables.</p>
"""
    page += """<script>
const el=id=>document.getElementById(id);
const rows=Array.from(document.querySelectorAll('#lookup tbody tr'));
function filterRows(){
  const q=el('search').value.trim().toLowerCase(), g=el('grp').value, mode=el('scope').value;
  let shown=0;
  for(const row of rows){
    const n=Number(row.dataset.count);
    const ok=(!g || g===row.dataset.group) && row.cells[2].textContent.toLowerCase().includes(q)
      && (!mode || (mode==='in' && n===5) || (mode==='out' && n<5) || (mode==='none' && n===0));
    row.hidden=!ok;
    if(ok) shown++;
  }
  el('count').textContent=shown+' shown';
}
for (const id of ['search','grp','scope']) el(id).addEventListener('input',filterRows);
</script></body></html>"""
    (out/"report.html").write_text(page,encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Predict five PAE indices for three input tables and generate individual and combined reports.")
    parser.add_argument("--input",type=Path,help="Process a single CSV or XLSX file instead of the three default tables.")
    parser.add_argument("--models",type=Path,help="Directory containing five trusted model files. Defaults to the script directory.")
    parser.add_argument("--out",type=Path,default=OUTPUT,help="Root directory for prediction results.")
    parser.add_argument("--dpi",type=int,default=DPI,help="PNG resolution in dots per inch (default: 600).")
    parser.add_argument("--pages",action="store_true",default=DRAW_PAGES,help="Export paginated heatmaps for individual compounds.")
    parser.add_argument("--shap",action="store_true",default=DO_SHAP,help="Compute SHAP values separately for each group.")
    parser.add_argument("--verify",type=Path,help="Path to the saved external_AD.csv file. Supply the original validation table with --input.")
    parser.add_argument("--check-only",action="store_true",help="Validate the input tables without loading models.")
    args = parser.parse_args()
    check(args.dpi>0 and PAGE_SIZE>0,"DPI and PAGE_SIZE must both be positive.")
    check(not args.verify or (args.input and not args.check_only),"Verification requires the original validation table via --input. Omit --check-only.")
    paths = {"Single":args.input} if args.input else {g:ROOT/f for g,f in INPUTS.items()}
    frames, audits = inspect_inputs(paths)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = args.out / (("check_" if args.check_only else "") + stamp)
    if not args.check_only:
        folder = find_models(args.models)
        packs = load_models(folder)
    out.mkdir(parents=True,exist_ok=False)
    for name, frame in audits.items():
        save_csv(out,name,frame)
    if args.check_only:
        print("Input validation complete. Results saved to",out)
        return

    print("Output directory:",out,flush=True)
    results, totals = {}, []
    train_names = {str(k).strip().casefold() for k in packs["SNT"]["ad"]["names"]}
    for group, df in frames.items():
        print(f"\n{group} contains {len(df)} records.",flush=True)
        dest = out/group
        dest.mkdir()
        wide, detail, stats = predict(df,packs)
        if args.verify:
            verify_old(detail,args.verify)
        summary = wide.reset_index()
        summary.insert(0,"sample_no",np.arange(1,len(summary)+1))
        summary["training_name_match"] = [s.casefold() in train_names for s in df.index]
        same = summary.loc[summary.training_name_match,"Name"].tolist()
        if same:
            print("These names also occur in the training set. Check whether they refer to the same compounds:",same[:10])
        detail.insert(0,"sample_no",detail.Name.map(dict(zip(summary.Name,summary.sample_no))))
        stats["predicted_median"] = stats.target.map({t:wide[t].median() for t in TARGETS})
        stats["predicted_mean"] = stats.target.map({t:wide[t].mean() for t in TARGETS})
        stats["in_AD_median"] = stats.target.map({t:wide.loc[wide[t+"_AD"]=="IN",t].median()
                                                  if (wide[t+"_AD"]=="IN").any() else np.nan for t in TARGETS})
        for filename, frame in [("predictions",summary),("details_AD",detail),("summary",stats)]:
            frame.insert(0,"group",group)
            save_csv(dest,filename,frame)
        totals.append(dict(group=group,records=len(wide),all_in=int((wide.n_in_AD==5).sum()),
                           any_out=int((wide.n_in_AD<5).sum()),none_in=int((wide.n_in_AD==0).sum()),
                           training_name_hits=len(same)))
        results[group] = (summary,detail,stats,wide)

    combined, detailed, stats_all = [
        pd.concat([v[j] for v in results.values()],ignore_index=True) for j in range(3)]
    totals = pd.DataFrame(totals)
    check(not combined.duplicated(["group","Name"]).any() and len(detailed)==len(combined)*5,
          "The combined results contain duplicate group and name pairs or an unexpected number of predictions.")
    save_csv(out,"all_predictions",combined)
    save_csv(out,"all_details_AD",detailed)
    save_csv(out,"group_summary",stats_all)
    save_csv(out,"group_counts",totals)
    print(f"Saved results for {len(combined)} records and {len(detailed)} predictions. Generating figures...",flush=True)
    font = configure_font()
    info = dict(inputs=audits["input_summary"].to_dict("records"),
                models={t:dict(file=f,sha256=digest(folder/f),algorithm=SPEC[t][0],
                               features=SPEC[t][1].split()) for t,f in FILES.items()},
                python=platform.python_version(), versions={m.__name__:m.__version__
                    for m in (np,pd,scipy,sklearn,joblib,mpl)},
                font=font, dpi=args.dpi, shap=args.shap, pages=args.pages, verified=bool(args.verify))
    (out/"prediction_run.json").write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding="utf-8")
    group_comparison(combined,stats_all,out,args.dpi)
    compact_map(combined,out,args.dpi)
    for group,(_,detail,stats,wide) in results.items():
        print("Generating figures for",group,flush=True)
        dest = out/group
        heatmaps(wide,dest,args.dpi,args.pages)
        point_panels(detail,dest,args.dpi)
        if stats.n_actual.sum():
            point_panels(detail,dest,args.dpi,observed=True)
        write_report(dest,wide,stats,font,args.verify,group)
    batch_report(out,paths,combined,totals,audits,font,args.verify)
    if args.shap:
        for group,(_,detail,stats,wide) in results.items():
            print("SHAP",group,flush=True)
            dest = out/group
            values, checks = explain(frames[group],wide,packs)
            save_csv(dest,"SHAP_values",values)
            save_csv(dest,"SHAP_check",checks)
            plot_shap(values,dest,args.dpi)
            write_report(dest,wide,stats,font,args.verify,group)
    print("\nAnalysis complete. Open",out/"report.html")


if __name__ == "__main__":
    try:
        main()
    except (ValueError,OSError,KeyError,csv.Error,ImportError) as error:
        sys.exit(f"Processing stopped. {error}")

