"""Entregables de la comparativa de modelos (cuaderno 05), sin reejecutar modelos.

    python experiments/figuras_comparativa.py

Ejecuta el fuente del cuaderno (`experiments/nb05_comparativa.py`, ~40 s, solo desde las cachés de
`experiments/cache/`) para usar exactamente sus mismas tablas, y escribe:

- `docs/export/comparativa_modelos.csv`: una fila por modelo, variante y percentil;
- `docs/img/comparativa/*.pdf` (vectorial, para LaTeX) y `*.png` (para el README): figuras (a)-(f), con
  los textos en inglés para el artículo.

La sección 2 del cuaderno carga los modelos publicados del registro de MLflow si no están en la caché.
Paleta por tipo de modelo (Okabe-Ito, con un gris para las reglas): todas las parejas se distinguen con
protanopía, deuteranopía y tritanopía (ΔE OKLab × 100 ≥ 8,6) y cada tipo lleva además su marcador.
"""
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "docs" / "export" / "comparativa_modelos.csv"
IMG = ROOT / "docs" / "img" / "comparativa"
PRODUCTION = ROOT / "docs" / "export" / "batch_costs.csv"

# Tipo de modelo: (nombre en el CSV, nombre en las figuras, color, marcador)
TYPES = {
    "regla": ("regla", "Rule", "#555555", "s"),
    "clasico": ("clásico", "Classical", "#E69F00", "v"),
    "tabular": ("ML tabular", "Tabular ML", "#0072B2", "o"),
    "zeroshot": ("preentrenado zero-shot", "Pretrained, zero-shot", "#009E73", "D"),
    "cabeza": ("preentrenado con cabeza entrenada", "Pretrained, trained head", "#D55E00", "^"),
}

# Nombre interno (sin el percentil) → (modelo, empresa u origen, tipo, etiqueta en inglés). Los clásicos llevan
# la referencia del método, no la del software (statsforecast, de Nixtla); el híbrido es el de este trabajo,
# que se indica una vez en el pie de cada figura.
MODELS = {
    "benchmark (3 semanas)": ("benchmark calibrado (3 semanas de cobertura)", "SupChains (VN2)", "regla",
                              "VN2 benchmark · 3-week cover (SupChains)"),
    "benchmark + percentil": ("benchmark + percentil", "SupChains (VN2)", "regla",
                              "VN2 benchmark + percentile (SupChains)"),
    "benchmark": ("benchmark publicado (4 semanas de cobertura)", "SupChains (VN2)", "regla",
                  "VN2 benchmark · 4-week cover (SupChains)"),
    "benchmark (t-3)": ("benchmark publicado con información hasta t-3", "SupChains (VN2)", "regla",
                        "VN2 benchmark · data to t-3 (SupChains)"),
    "croston_sba": ("Croston SBA", "Syntetos & Boylan (2005)", "clasico", "Croston SBA (Syntetos & Boylan, 2005)"),
    "tsb": ("TSB", "Teunter et al. (2011)", "clasico", "TSB (Teunter et al., 2011)"),
    "ets": ("AutoETS", "Hyndman et al. (2002)", "clasico", "AutoETS (Hyndman et al., 2002)"),
    "seasonal_naive": ("estacional ingenua", "", "clasico", "Seasonal naive"),
    "chronos2": ("Chronos-2", "Amazon", "zeroshot", "Chronos-2 (Amazon)"),
    "chronos2_cov": ("Chronos-2 con covariables", "Amazon", "zeroshot", "Chronos-2 + covariates (Amazon)"),
    "tirex": ("TiRex", "NXAI", "zeroshot", "TiRex (NXAI)"),
    "timesfm25": ("TimesFM 2.5", "Google", "zeroshot", "TimesFM 2.5 (Google)"),
    "kumo congelado": ("Kumo (cabeza fija)", "NVIDIA", "cabeza", "Kumo · fixed head (NVIDIA)"),
    "kumo sistema": ("Kumo (cabeza reentrenada por lote)", "NVIDIA", "cabeza", "Kumo · retrained head (NVIDIA)"),
}
for lag, extra, en in (("retardo 3", "", " · lag 3"), ("retardo 1", "", " · lag 1"),
                       ("retardo 3, pico", ", semanas desde el pico", " · lag 3 · weeks since peak")):
    lag_es = "retardo 3" if "pico" in lag else lag
    MODELS[f"sistema ({lag})"] = (f"híbrido (reentreno por lote), {lag_es}{extra}", "este trabajo", "tabular",
                                  f"Hybrid · retrained{en}")
    MODELS[f"congelado ({lag})"] = (f"híbrido (sin reentreno), {lag_es}{extra}", "este trabajo", "tabular",
                                    f"Hybrid · no retraining{en}")
MODELS["sistema (publicado)"] = ("híbrido (reentreno por lote), publicado", "este trabajo", "tabular",
                                 "Hybrid · retrained · published")
MODELS["congelado (publicado)"] = ("híbrido (sin reentreno), publicado", "este trabajo", "tabular",
                                   "Hybrid · no retraining · published")
HYBRID_NOTE = "Hybrid = Prophet + XGBoost model of this work."

# Arquitectura de cada modelo, por nombre interno (o por su prefijo: híbrido, benchmark, Kumo)
ARCHITECTURE = {
    "benchmark": "media móvil × factor estacional",
    "croston_sba": "suavizado exponencial (demanda intermitente)",
    "tsb": "suavizado exponencial (demanda intermitente)",
    "ets": "suavizado exponencial (espacio de estados)",
    "seasonal_naive": "ingenuo estacional",
    "sistema": "árboles de gradiente (XGBoost) + Prophet",
    "congelado": "árboles de gradiente (XGBoost) + Prophet",
    "chronos2": "transformer (encoder)",
    "chronos2_cov": "transformer (encoder)",
    "tirex": "xLSTM",
    "timesfm25": "transformer (decoder)",
    "kumo": "transformer (encoder MOMENT, congelado) + cabeza",
}


def architecture(base: str) -> str:
    return ARCHITECTURE.get(base) or ARCHITECTURE[base.split()[0]]

BEST_HYBRID = "sistema (retardo 3) (p validación)"
CALIBRATED = "benchmark (3 semanas)"


# --------------------------------------------------------------------------------------------- datos
def notebook_namespace() -> dict:
    """Ejecuta el fuente del cuaderno 05 y devuelve sus variables (tablas, decisiones de validación)."""
    cwd = Path.cwd()
    os.chdir(ROOT)
    try:
        ns = {"__name__": "nb05_comparativa", "display": lambda *a, **k: None}
        src = (ROOT / "experiments" / "nb05_comparativa.py").read_text()
        exec(compile(src, "nb05_comparativa.py", "exec"), ns)
    finally:
        os.chdir(cwd)
    return ns


def split_name(name: str) -> tuple[str, str]:
    """'tsb (p validación)' → ('tsb', 'validación'); referencias sin percentil → (nombre, '')."""
    m = re.fullmatch(r"(.*) \(p (0,83|validación)\)", name)
    return (m.group(1), m.group(2)) if m else (name, "")


def validation_percentile(ns: dict, base: str) -> float:
    if base in ns["dec"]:
        return ns["dec"][base]["p_star"]
    if base in ns["pt_dec"]:
        return ns["pt_dec"][base]["p_star"]
    if base.startswith("kumo "):
        return ns["kumo_dec"][base.split()[1]]["p_star"]
    if base == "benchmark + percentil":
        return ns["bdec"]["p_star"]
    if "pico" in base:
        return ns["p_pico"]
    if "retardo 1" in base:
        return ns["p_star"]["híbrido retardo 1"]
    return hybrid_lag3_percentile(ns)


def hybrid_lag3_percentile(ns: dict) -> float:
    return ns["V"].choose_percentile(ns["hv3"])


def build_table(ns: dict) -> pd.DataFrame:
    C = ns["C"]
    full, early, late = ns["table_all"](), ns["table_all"](1, 13), ns["table_all"](14, 17)
    rows = []
    for name, r in full.iterrows():
        base, crit = split_name(name)
        modelo, empresa, tipo, _ = MODELS[base]
        if crit == "validación":
            criterio, p = "validación 2022", validation_percentile(ns, base)
        elif crit == "0,83" or base.endswith("(publicado)"):
            criterio, p = "0,833 (ratio crítico)" if crit else "0,833 (publicado)", C.CRITICAL_RATIO
        else:
            criterio = {"benchmark (3 semanas)": "sin percentil (3 semanas de cobertura, validación 2022)"}.get(
                base, "sin percentil (4 semanas de cobertura, VN2)")
            p = np.nan
        seeded = not np.isnan(r["± (semillas)"])
        rows.append({
            "modelo": modelo, "empresa_u_origen": empresa, "tipo": TYPES[tipo][0],
            "arquitectura": architecture(base), "percentil_criterio": criterio,
            "percentil": round(p, 4) if not np.isnan(p) else np.nan,
            "coste_lotes_1_17": r["coste"], "coste_sd_semillas": r["± (semillas)"],
            "coste_lotes_1_13": early.loc[name, "coste"], "coste_lotes_14_17": late.loc[name, "coste"],
            "frente_al_benchmark_calibrado": r["frente al benchmark 3 semanas"],
            "wape": r["wape"], "wape_sd_semillas": r["± wape (semillas)"],
            "cobertura": r["cobertura"], "s_sobre_y3": r["S_y3"], "n_semillas": 10 if seeded else 1,
            "_id": name, "_base": base, "_tipo": tipo,
        })
    tab = pd.DataFrame(rows)
    assert tab["_id"].is_unique and len(tab) == len(full)
    assert np.isclose(tab.set_index("_id").loc[CALIBRATED, "coste_lotes_1_17"], 51823.0)
    assert np.isclose(tab.set_index("_id").loc[BEST_HYBRID, "coste_lotes_1_17"].round(1), 52227.4)
    return tab


def write_csv(tab: pd.DataFrame) -> None:
    out = tab.drop(columns=[c for c in tab if c.startswith("_")]).copy()
    for c in ("coste_lotes_1_17", "coste_sd_semillas", "coste_lotes_1_13", "coste_lotes_14_17",
              "frente_al_benchmark_calibrado"):
        out[c] = out[c].round(2)
    for c in ("wape", "wape_sd_semillas"):        # 3 decimales, como en el README y el artículo
        out[c] = out[c].round(3)
    for c in ("cobertura", "s_sobre_y3"):
        out[c] = out[c].round(4)
    CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(CSV, index=False)


# ------------------------------------------------------------------------------------------- figuras
def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": 8.5, "axes.edgecolor": "#888888",
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": "#444444", "ytick.color": "#444444", "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "legend.frameon": False, "legend.fontsize": 8, "pdf.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.05, "text.color": "#191919",
        "axes.labelcolor": "#191919",
    })


def euros(x, _=None) -> str:
    return f"€{x / 1000:,.0f}k"


def type_legend(ax, types, **kw) -> None:
    handles = [plt.Line2D([], [], color=TYPES[t][2], marker=TYPES[t][3], linestyle="", markersize=6,
                          label=TYPES[t][1]) for t in TYPES if t in types]
    ax.legend(handles=handles, **kw)


def save(fig, name: str) -> list[Path]:
    """PNG con título (README) y PDF sin título (LaTeX: el título va en el pie de la figura)."""
    IMG.mkdir(parents=True, exist_ok=True)
    paths = [IMG / f"{name}.pdf", IMG / f"{name}.png"]
    fig.savefig(paths[1], dpi=200)
    for ax in fig.axes:
        if ax.get_title(loc="left").startswith("("):
            ax.set_title("", loc="left")
    if fig._suptitle is not None:
        fig._suptitle.set_text("")
    fig.savefig(paths[0], metadata={"CreationDate": None})   # sin fecha: mismo PDF si no cambian los datos
    plt.close(fig)
    return paths


def footnote(ax, text: str, y: float) -> None:
    ax.text(0, y, text, transform=ax.transAxes, fontsize=7, color="#666666", ha="left", va="top")


def label(row) -> str:
    return MODELS[row["_base"]][3]


def fig_a(tab: pd.DataFrame) -> list[Path]:
    """(a) Coste en los 17 lotes con el percentil de validación de cada modelo (puntos con barras de error)."""
    d = tab[(tab["percentil_criterio"] == "validación 2022") | (tab["_id"] == CALIBRATED)]
    d = d.sort_values("coste_lotes_1_17", ascending=False)
    bench = tab.set_index("_id").loc[CALIBRATED, "coste_lotes_1_17"]
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    y = np.arange(len(d))
    for yi, (_, r) in zip(y, d.iterrows(), strict=True):
        col, mk = TYPES[r["_tipo"]][2], TYPES[r["_tipo"]][3]
        sd = r["coste_sd_semillas"] if r["n_semillas"] > 1 else 0
        if sd:
            ax.errorbar(r["coste_lotes_1_17"], yi, xerr=sd, fmt="none", ecolor="#191919", elinewidth=1, capsize=3)
        ax.plot(r["coste_lotes_1_17"], yi, marker=mk, color=col, markersize=7.5, markeredgecolor="white",
                markeredgewidth=0.8, linestyle="")
        txt = f"{r['coste_lotes_1_17']:,.0f}" + (f" ± {sd:,.0f}" if sd else "")
        ax.annotate(txt, (r["coste_lotes_1_17"] + sd, yi), xytext=(7, 0), textcoords="offset points",
                    va="center", fontsize=7, color="#444444")
    ax.axvline(bench, color="#191919", linewidth=1, linestyle="--")
    ax.text(bench, -0.75, f" calibrated benchmark €{bench:,.0f}", fontsize=7, va="top", ha="left")
    ax.set_ylim(-1.2, len(d) - 0.4)
    ax.set_yticks(y, [label(r) for _, r in d.iterrows()])
    ax.set_xlim(49000, d["coste_lotes_1_17"].max() * 1.07)
    ax.xaxis.set_major_formatter(euros)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Total cost, 17 batches (Jan 2023 – Apr 2024)")
    ax.set_title("(a) Cost with the percentile chosen on 2022 validation")
    type_legend(ax, set(d["_tipo"]), loc="upper right", fontsize=7.5)
    footnote(ax, "Error bars: ±1 s.d. over 10 seeds (seeded models only). " + HYBRID_NOTE, -0.1)
    return save(fig, "a_coste_por_modelo")


def fig_b(tab: pd.DataFrame) -> list[Path]:
    """(b) Coste con 0,833 frente al percentil de validación, para cada modelo (pesas)."""
    t = tab.set_index("_id")
    bases = [b for b in dict.fromkeys(tab["_base"]) if f"{b} (p validación)" in t.index and f"{b} (p 0,83)" in t.index]
    d = pd.DataFrame([{"base": b, "tipo": t.loc[f"{b} (p validación)", "_tipo"],
                       "val": t.loc[f"{b} (p validación)", "coste_lotes_1_17"],
                       "p": t.loc[f"{b} (p validación)", "percentil"],
                       "c83": t.loc[f"{b} (p 0,83)", "coste_lotes_1_17"]} for b in bases]).sort_values("val",
                                                                                                    ascending=False)
    bench = t.loc[CALIBRATED, "coste_lotes_1_17"]
    # La regla: cobertura publicada (4 semanas) frente a la elegida en la validación (3 semanas).
    rule = pd.DataFrame([{"base": "benchmark (cobertura)", "tipo": "regla", "val": bench, "p": np.nan,
                          "c83": t.loc["benchmark", "coste_lotes_1_17"]}])
    d = pd.concat([d, rule]).sort_values("val", ascending=False)
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    y = np.arange(len(d))
    for yi, (_, r) in zip(y, d.iterrows(), strict=True):
        col, mk = TYPES[r["tipo"]][2], TYPES[r["tipo"]][3]
        ax.plot([r["val"], r["c83"]], [yi, yi], color=col, linewidth=2, alpha=0.45, solid_capstyle="round")
        ax.plot(r["c83"], yi, marker=mk, markersize=7, markerfacecolor="white", markeredgecolor=col,
                markeredgewidth=1.5, linestyle="")
        ax.plot(r["val"], yi, marker=mk, markersize=7, color=col, markeredgecolor="white", markeredgewidth=0.8,
                linestyle="")
        tag = "3 wk" if np.isnan(r["p"]) else f"p={r['p']:.2f}"
        ax.annotate(tag, (r["val"], yi), xytext=(-7, 0), textcoords="offset points", ha="right",
                    va="center", fontsize=6.3, color="#444444",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.axvline(bench, color="#191919", linewidth=1, linestyle="--")
    ax.text(bench, -0.75, f" calibrated benchmark €{bench:,.0f}", fontsize=7, va="top")
    ax.set_ylim(-1.2, len(d) - 0.3)
    ax.set_yticks(y, ["VN2 benchmark · 4 → 3-week cover (SupChains)" if b == "benchmark (cobertura)"
                      else MODELS[b][3] for b in d["base"]])
    ax.xaxis.set_major_formatter(euros)
    ax.set_xlim(42000, d["c83"].max() * 1.03)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Total cost, 17 batches")
    ax.set_title("(b) The ordering policy weighs more than the model")
    handles = [plt.Line2D([], [], marker="o", color="#555555", markerfacecolor="white", linestyle="",
                          markersize=6, label="p = 0.833 · rule: 4-week cover"),
               plt.Line2D([], [], marker="o", color="#555555", linestyle="", markersize=6,
                          label="validated p · rule: 3-week cover")]
    leg = ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.1), fontsize=7.5)
    ax.add_artist(leg)
    type_legend(ax, set(d["tipo"]), loc="upper left", bbox_to_anchor=(0.48, -0.1), fontsize=7.5, ncol=2)
    footnote(ax, HYBRID_NOTE + " Hybrid with seeds: mean of 10.", -0.29)
    return save(fig, "b_politica_frente_a_modelo")


def fig_c(tab: pd.DataFrame) -> list[Path]:
    """(c) WAPE de la previsión media frente al coste (percentil de validación)."""
    d = tab[(tab["percentil_criterio"] == "validación 2022") | (tab["_id"] == CALIBRATED)]
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    for _, r in d.iterrows():
        col, mk = TYPES[r["_tipo"]][2], TYPES[r["_tipo"]][3]
        if r["n_semillas"] > 1:
            ax.errorbar(r["wape"], r["coste_lotes_1_17"], xerr=r["wape_sd_semillas"], yerr=r["coste_sd_semillas"],
                        fmt="none", ecolor=col, elinewidth=1, capsize=2)
        ax.plot(r["wape"], r["coste_lotes_1_17"], marker=mk, color=col, markersize=7, markeredgecolor="white",
                markeredgewidth=0.8, linestyle="")
    short = {"benchmark (3 semanas)": ("VN2 benchmark · 3-week cover", (7, -2)),
             "benchmark + percentil": ("VN2 benchmark + percentile", (6, 2)),
             "sistema (retardo 3)": ("Hybrid · retrained · lag 3", (0, -13)),
             "sistema (retardo 1)": ("Hybrid · retrained · lag 1", (-8, 0)),
             "chronos2_cov": ("Chronos-2 + covariates", (6, -3)), "chronos2": ("Chronos-2", (6, -3)),
             "timesfm25": ("TimesFM 2.5", (-6, 6)), "tirex": ("TiRex", (6, -6)),
             "croston_sba": ("Croston SBA (Syntetos & Boylan, 2005)", (6, -3)),
             "tsb": ("TSB (Teunter et al., 2011)", (6, -3)), "ets": ("AutoETS (Hyndman et al., 2002)", (6, -3)),
             "seasonal_naive": ("Seasonal naive", (-6, 5)), "kumo congelado": ("Kumo · fixed head", (6, -3)),
             "kumo sistema": ("Kumo · retrained head", (6, -3))}
    for _, r in d.iterrows():
        if r["_base"] in short:
            txt, off = short[r["_base"]]
            ax.annotate(txt, (r["wape"], r["coste_lotes_1_17"]), xytext=off, textcoords="offset points",
                        fontsize=7, color="#444444", va="center",
                        ha="right" if off[0] < 0 else "left" if off[0] > 0 else "center")
    ax.set_ylim(50000, None)
    ax.yaxis.set_major_formatter(euros)
    ax.set_xlabel("WAPE of the weekly mean forecast (lower is better)")
    ax.set_ylabel("Total cost, 17 batches")
    ax.set_title("(c) Forecast accuracy does not decide the cost")
    type_legend(ax, set(d["_tipo"]), loc="lower right", fontsize=7.5)
    footnote(ax, "Percentile chosen on 2022 validation. Error bars: ±1 s.d. over 10 seeds. Unlabelled blue points: "
             "other hybrid variants.\n" + HYBRID_NOTE, -0.13)
    return save(fig, "c_wape_frente_a_coste")


def fig_d(ns: dict, tab: pd.DataFrame) -> list[Path]:
    """(d) Diferencia por lote frente al benchmark calibrado."""
    bench = ns["bench_cal"]
    hy = ns["hy3"]
    hy = hy[hy["model"] == BEST_HYBRID].pivot_table(index="batch", columns="seed", values="cost").sub(bench, axis=0)
    zs = tab[(tab["_tipo"] == "zeroshot") & (tab["percentil_criterio"] == "validación 2022")]
    best_zs = zs.sort_values("coste_lotes_1_17").iloc[0]
    series = {}
    series[best_zs["_id"]] = ns["pt_res"][ns["pt_res"]["model"] == best_zs["_id"]].set_index("batch")["cost"] - bench
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.4), sharey=True, gridspec_kw={"width_ratios": [13, 4.6],
                                                                                "wspace": 0.06})
    periods = ((1, 13, "2023 (batches 1–13)"), (14, 17, "Jan–Apr 2024 (batches 14–17)"))
    for ax, (lo, hi, title) in zip(axes, periods, strict=True):
        b = np.arange(lo, hi + 1)
        h = hy.loc[lo:hi]
        ax.fill_between(b, h.min(axis=1), h.max(axis=1), color=TYPES["tabular"][2], alpha=0.18, linewidth=0)
        ax.plot(b, h.mean(axis=1), color=TYPES["tabular"][2], marker="o", markersize=4.5, linewidth=2,
                label="Hybrid · retrained · lag 3: mean and range of 10 seeds")
        for _id, s in series.items():
            base = split_name(_id)[0]
            ax.plot(b, s.loc[lo:hi], color=TYPES["zeroshot"][2], marker=TYPES["zeroshot"][3], markersize=4.5,
                    linewidth=2, label=MODELS[base][3] + " — lowest-cost zero-shot model over the 17 batches")
        ax.axhline(0, color="#191919", linewidth=1, linestyle="--")
        ax.set_xticks(b)
        ax.set_title(title, fontsize=8.5, fontweight="normal")
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("Batch (4 weeks)")
    axes[0].set_ylabel("Cost − calibrated benchmark (€ per batch)")
    axes[0].yaxis.set_major_formatter(lambda x, _: f"{x:+,.0f}")
    axes[0].text(0.01, 0.02, "below 0 = cheaper than the calibrated benchmark", transform=axes[0].transAxes,
                 fontsize=7, color="#666666")
    fig.suptitle("(d) Cost difference per batch vs the calibrated VN2 benchmark", x=0.125, ha="left",
                 fontsize=9.5, fontweight="bold", y=1.0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.11, -0.16), fontsize=7.3, ncol=1)
    fig.text(0.125, -0.19, HYBRID_NOTE + " Percentile chosen on 2022 validation.", fontsize=7, color="#666666",
             va="top")
    return save(fig, "d_diferencia_por_lote")


def fig_e(ns: dict) -> list[Path]:
    """(e) Coste en la validación de 2022 frente al percentil."""
    C = ns["C"]
    hv = pd.read_csv(ROOT / "experiments" / "cache" / "phase1" / "hibrido_val_costes_lag3.csv")
    g = hv.groupby("p")["cost"]
    p_h = hybrid_lag3_percentile(ns)
    bv = ns["bdec"]["validation"]["cost"].sort_index()
    p_b = ns["bdec"]["p_star"]
    cov3 = ns["cov_val"].loc[ns["cov_star"], "cost"]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    col_h, col_b = TYPES["tabular"][2], TYPES["regla"][2]
    ax.fill_between(g.mean().index, g.min(), g.max(), color=col_h, alpha=0.18, linewidth=0)
    ax.plot(g.mean().index, g.mean(), color=col_h, marker="o", markersize=4.5, linewidth=2,
            label="Hybrid · lag 3: mean and range of 10 seeds")
    ax.plot(bv.index, bv.values, color=col_b, marker="s", markersize=4.5, linewidth=2,
            label="VN2 benchmark + percentile (SupChains)")
    ax.axhline(cov3, color=col_b, linewidth=1, linestyle=":",
               label=f"VN2 benchmark · {ns['cov_star']}-week cover, no percentile (SupChains)")
    for p, y, txt in ((p_h, g.mean().loc[p_h], f"chosen p={p_h:.2f}"),
                           (p_b, bv.loc[p_b], f"chosen p={p_b:.2f}")):
        ax.plot(p, y, marker="o", markersize=11, markerfacecolor="none", markeredgecolor="#191919",
                markeredgewidth=1.2)
        ax.annotate(txt, (p, y), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=7)
    ax.set_ylim(9300, None)
    ax.axvline(C.CRITICAL_RATIO, color="#191919", linewidth=1, linestyle="--")
    ax.text(C.CRITICAL_RATIO, ax.get_ylim()[1], " 0.833 (critical ratio)", fontsize=7, va="top")
    ax.yaxis.set_major_formatter(lambda x, _: f"€{x:,.0f}")
    ax.set_xlabel("Target percentile of 3-week demand")
    ax.set_ylabel("Cost, 12 validation weeks (Oct–Dec 2022)")
    ax.set_title("(e) Choosing the percentile on 2022 validation")
    ax.legend(loc="upper left", fontsize=7.3)
    footnote(ax, HYBRID_NOTE + " 12 order weeks, 10 Oct – 26 Dec 2022.", -0.17)
    return save(fig, "e_validacion_percentil")


def fig_f(ns: dict, tab: pd.DataFrame) -> list[Path]:
    """(f) Cascada: publicado → entorno y promociones propias → percentil calibrado → producción nueva."""
    published = ns["res_pub"].query("model == 'sistema'")["cost"].sum()
    linux83 = ns["prod3"].query("model == 'sistema (retardo 3)' and seed == 42")["cost"].sum()
    hy = ns["hy3"]
    new_seed42 = hy[(hy["model"] == BEST_HYBRID) & (hy["seed"] == 42)]["cost"].sum()
    prod = pd.read_csv(PRODUCTION)
    production = prod.loc[prod["policy"] == "sistema", "cost"].sum()
    assert round(production, 2) == round(new_seed42, 2), (production, new_seed42)
    bench = tab.set_index("_id").loc[CALIBRATED, "coste_lotes_1_17"]
    steps = [("Published\n(p 0.833)", published, "total"),
             ("Single environment\n(Linux container),\nown promotions", linux83 - published, "delta"),
             ("Percentile\n0.833 → 0.65\n(2022 validation)", new_seed42 - linux83, "delta"),
             ("New production\n(p 0.65)", production, "total"),
             ("Calibrated VN2\nbenchmark", bench, "ref")]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    level = 0
    for i, (_, v, kind) in enumerate(steps):
        if kind == "delta":
            bottom, height = (level, v) if v > 0 else (level + v, -v)
            ax.bar(i, height, bottom=bottom, color="#d9d9d9", width=0.6, edgecolor="#555555", linewidth=0.8,
                   hatch="////" if v > 0 else None)
            ax.text(i, level + v / 2, f"{v:+,.0f}", ha="center", va="center", fontsize=7.5, color="#191919",
                    fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
            ax.plot([i - 1 + 0.3, i - 0.3], [level, level], color="#888888", linewidth=0.8)
            level += v
        else:
            col = TYPES["regla"][2] if kind == "ref" else TYPES["tabular"][2]
            ax.bar(i, v, color=col, width=0.6, edgecolor="white")
            ax.text(i, v + 250, f"€{v:,.0f}", ha="center", va="bottom", fontsize=7.5)
            if kind == "total" and i > 0:
                ax.plot([i - 1 + 0.3, i - 0.3], [level, level], color="#888888", linewidth=0.8)
            level = v
    gap = production - bench
    ax.text(4, bench + 1500, f"€{gap:,.0f} ({100 * gap / bench:.1f}%) cheaper\nthan new production", ha="center",
            va="bottom", fontsize=7, color="#444444")
    ax.set_xticks(range(len(steps)), [s[0] for s in steps], fontsize=7.5)
    ax.set_ylim(45000, published * 1.05)
    ax.yaxis.set_major_formatter(euros)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Total cost, 17 batches")
    ax.set_title("(f) From the published run to the new production run")
    footnote(ax, "Hybrid · retrained · lag 3, seed 42 (production seed). Hatched: cost increase. Axis starts at "
             "€45k.\n" + HYBRID_NOTE,
             -0.28)
    return save(fig, "f_cascada_produccion")


def readme_table(tab: pd.DataFrame) -> str:
    """Tabla resumida para el README (percentil de validación y referencias publicadas)."""
    keep = ["benchmark (3 semanas)", BEST_HYBRID, "sistema (retardo 1) (p validación)",
            "congelado (retardo 3) (p validación)", "benchmark + percentil (p validación)",
            "chronos2_cov (p validación)", "benchmark", "sistema (publicado)", "chronos2 (p validación)",
            "timesfm25 (p validación)", "tirex (p validación)", "croston_sba (p validación)",
            "kumo congelado (p validación)", "kumo sistema (p validación)"]
    t = tab.set_index("_id").loc[keep]
    lines = ["| Modelo | Empresa u origen | Tipo | Arquitectura | Percentil | Coste 17 lotes (€) | Lotes 1–13 "
             "| Lotes 14–17 | WAPE |",
             "|---|---|---|---|---|---:|---:|---:|---:|"]
    def es(x, fmt=",.0f"):
        return format(x, fmt).replace(",", "X").replace(".", ",").replace("X", ".")

    for _id, r in t.iterrows():
        p = "—" if np.isnan(r["percentil"]) else es(r["percentil"], ".3f" if r["percentil"] > 0.83 else ".2f")
        cost = es(r["coste_lotes_1_17"])
        if r["n_semillas"] > 1:
            cost += f" ± {es(r['coste_sd_semillas'])}"
        lines.append(f"| {r['modelo']} | {r['empresa_u_origen']} | {r['tipo']} | {r['arquitectura']} | {p} | "
                     f"{cost} | "
                     f"{es(r['coste_lotes_1_13'])} | {es(r['coste_lotes_14_17'])} | {es(r['wape'], '.3f')} |")
    return "\n".join(lines)


def main() -> None:
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    ns = notebook_namespace()
    tab = build_table(ns)
    write_csv(tab)
    style()
    paths = fig_a(tab) + fig_b(tab) + fig_c(tab) + fig_d(ns, tab) + fig_e(ns) + fig_f(ns, tab)
    print(CSV.relative_to(ROOT), f"({len(tab)} filas)")
    for p in paths:
        print(p.relative_to(ROOT))
    print()
    print(readme_table(tab))


if __name__ == "__main__":
    main()
