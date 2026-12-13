"""Figuras y cifras de resultados de la memoria, a partir de la monitorización de la ejecución en Airflow.

Exporta antes las tablas de Postgres a docs/export/ (ver README de la memoria) y ejecuta, desde la raíz del repo:
    python docs/memoria/figuras_resultados.py
Genera fig/wape_lotes.pdf, fig/costes.pdf y resultados.tex (las cifras que usa memoria.tex).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
EXPORT = HERE.parents[0] / "export"
COLORS = {"sistema": "#4C72B0", "congelado": "#8C8C8C", "benchmark": "#DD8452"}
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})


def es(x: float, dec: int = 0) -> str:
    """Número con formato español: 57.000 / 0,560."""
    s = f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return s


def main() -> None:
    m = pd.read_csv(EXPORT / "batch_metrics.csv").sort_values("batch")
    c = pd.read_csv(EXPORT / "batch_costs.csv").sort_values(["policy", "batch"])
    ev = pd.read_csv(EXPORT / "model_events.csv")

    promoted = ev[ev["event"].str.contains("promot", case=False, na=False)]
    promo_batches = sorted(promoted["batch"].dropna().astype(int).unique())
    retrains = int(m["decision"].str.startswith("retrain").sum())

    # --- WAPE por lote
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    ax.plot(m["batch"], m["wape"], "-o", ms=3.5, color=COLORS["sistema"], label="Sistema (con reentrenamiento)")
    ax.plot(m["batch"], m["wape_frozen"], "-o", ms=3.5, color=COLORS["congelado"], label="Modelo congelado")
    for i, b in enumerate(promo_batches):
        ax.axvline(b, color="#55A868", lw=0.8, ls=":", label="Promoción de un modelo" if i == 0 else None)
    ax.set_xlabel("Lote (4 semanas, de enero de 2023 a abril de 2024)")
    ax.set_ylabel("WAPE")
    ax.set_xticks(m["batch"])
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=3)
    fig.tight_layout()
    fig.savefig(HERE / "fig" / "wape_lotes.pdf")

    # --- Coste acumulado
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    for pol, g in c.groupby("policy"):
        ax.plot(g["batch"], g["cost"].cumsum() / 1000, "-o", ms=3.5, color=COLORS.get(pol), label=pol.capitalize())
    ax.set_xlabel("Lote")
    ax.set_ylabel("Coste acumulado (miles de €)")
    ax.set_xticks(sorted(c["batch"].unique()))
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "fig" / "costes.pdf")

    # --- Diferencia de coste frente al benchmark, lote a lote
    piv = c.pivot(index="batch", columns="policy", values="cost")
    diff = piv["sistema"] - piv["benchmark"]
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    ax.bar(diff.index, diff.values, color=["#55A868" if v < 0 else "#C44E52" for v in diff.values])
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_xlabel("Lote")
    ax.set_ylabel("Sistema − benchmark (€)")
    ax.set_xticks(diff.index)
    fig.tight_layout()
    fig.savefig(HERE / "fig" / "dif_benchmark.pdf")
    first_2024 = int(m.loc[pd.to_datetime(m["batch_start"]) >= "2024-01-01", "batch"].min())
    gana_2023 = -diff[diff.index < first_2024].sum()
    pierde_2024 = diff[diff.index >= first_2024].sum()
    hold = c.pivot(index="batch", columns="policy", values="holding")
    exceso_2024 = (hold["sistema"] - hold["benchmark"])[hold.index >= first_2024].sum()

    # --- Cifras
    tot = c.groupby("policy")[["cost", "lost", "holding", "demand", "sales"]].sum()
    tot["servicio"] = tot["sales"] / tot["demand"]
    wins = int((m["wape"] < m["wape_frozen"]).sum())
    wape_s = (m["wape"] * 1).mean()
    wape_f = m["wape_frozen"].mean()
    ahorro = tot.loc["congelado", "cost"] - tot.loc["sistema", "cost"]
    dif = tot.loc["sistema", "cost"] / tot.loc["benchmark", "cost"] - 1
    filas = []
    for pol in ["sistema", "congelado", "benchmark"]:
        r = tot.loc[pol]
        filas.append(f"{pol.capitalize()} & {es(r['cost'])}~€ & {es(r['lost'])}~€ & "
                     f"{es(r['holding'])}~€ & {es(r['servicio'] * 100, 1)}~\\% \\\\")
    tex = [
        "% Generado por figuras_resultados.py: no editar a mano",
        f"\\newcommand{{\\wapeSis}}{{{es(wape_s, 3)}}}",
        f"\\newcommand{{\\wapeCong}}{{{es(wape_f, 3)}}}",
        f"\\newcommand{{\\lotesGanados}}{{{wins}}}",
        f"\\newcommand{{\\reentrenos}}{{{retrains}}}",
        f"\\newcommand{{\\promociones}}{{{len(promo_batches)}}}",
        f"\\newcommand{{\\ahorroCong}}{{{es(ahorro)}~€}}",
        f"\\newcommand{{\\difBench}}{{un {es(dif * 100, 1)}~\\%}}",
        f"\\newcommand{{\\ganaBench}}{{{es(gana_2023)}~€}}",
        f"\\newcommand{{\\pierdeBench}}{{{es(pierde_2024)}~€}}",
        f"\\newcommand{{\\excesoStock}}{{{es(exceso_2024)}~€}}",
        f"\\newcommand{{\\servSis}}{{{es(tot.loc['sistema', 'servicio'] * 100, 1)}~\\%}}",
        f"\\newcommand{{\\servBench}}{{{es(tot.loc['benchmark', 'servicio'] * 100, 1)}~\\%}}",
        "\\newcommand{\\filaCostes}{" + "\n".join(filas) + "}",
    ]
    (HERE / "resultados.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print("\n".join(tex))
    print("\nTotales por política:\n", tot.round(1))


if __name__ == "__main__":
    main()
