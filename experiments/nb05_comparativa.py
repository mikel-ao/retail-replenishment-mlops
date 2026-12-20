# %% [markdown]
# # 05 · Comparativa de modelos de previsión
#
# **Pregunta.** Con exactamente el mismo protocolo que el sistema (misma información al pedir, misma
# política de nivel objetivo, mismo simulador y mismos 17 lotes), ¿cuánto cuestan otros modelos de
# previsión? En concreto:
#
# 1. ¿Un modelo preentrenado que nunca se reentrena se comporta como nuestro **congelado** o como el
#    **sistema** con reentrenamiento?
# 2. ¿Alguno gana al **benchmark** de VN2?
#
# El cuaderno se construye por fases. Esta primera parte (fase 0) fija el protocolo y comprueba que el
# arnés de evaluación reproduce al céntimo los costes publicados.
#
# El código está en `experiments/zoo/` y no en `src/retail/`: `src/` se monta en los contenedores de
# Airflow y de la API, y `registry.log_hybrid` empaqueta `src/retail` entero dentro de cada modelo que
# registra en MLflow. Así los experimentos y sus dependencias no llegan a producción.

# %%
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
warnings.filterwarnings("ignore")
import logging  # noqa: E402

logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").disabled = True

from experiments.zoo import harness  # noqa: E402
from experiments.zoo import hybrid_replay as hr  # noqa: E402
from experiments.zoo import protocol as P  # noqa: E402
from retail import config as C  # noqa: E402

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
df, fe = harness.dataset()
print(f"{df.groupby(C.ID_COLS).ngroups} series, semanas de {df['week'].min().date()} a {df['week'].max().date()}")

# %% [markdown]
# ## 1. Qué se sabe al pedir y qué usa cada política
#
# **Reglas de VN2** (`vendor/vn2/README.md`, tabla de rondas, y `vendor/vn2/vn2_simulate.py`): el
# pedido *k* se hace antes de la semana *k*, conociendo las ventas hasta la semana *k-1* («Round 1: you
# know the sales up to Week 0, you order before Week 1»), y está en la estantería al empezar *k+2*.
# `policy.simulate` aplica la misma regla: en la semana *k* se pide `máx(0, S_k − stock − en tránsito)`
# con el stock del final de *k-1*.
#
# **Qué cubre el pedido.** El siguiente pedido llega en *k+3*, así que lo que hay tras pedir (stock y
# tránsito) tiene que cubrir la demanda de *k*, *k+1* y *k+2* (plazo de 2 semanas + 1 de revisión).
# Por eso `S_k` es el percentil 0,83 de `y3_k = d_k + d_{k+1} + d_{k+2}` (`features.build_features`).
#
# **Información de cada política para el pedido de la semana *k*** (la celda siguiente lo comprueba en el
# código y los datos):
#
# | | Última semana de ventas que puede usar | Variables por fila | Parámetros del modelo entrenados hasta | Factores estacionales |
# |---|---|---|---|---|
# | **Reglas de VN2** | *k-1* | — | — | — |
# | **Sistema** | *k-1* (solo vía parámetros) | hasta *k-3* (`MIN_LAG = 3`) | inicio de su lote − 1: entre *k-1* y *k-12* | Prophet, con los mismos datos que los parámetros |
# | **Congelado** | 26-12-2022 (parámetros); *k-3* (variables) | hasta *k-3* | 26-12-2022 | Prophet hasta 26-12-2022 |
# | **Benchmark publicado** | *k-1* | media de *k-13* a *k-1* | — | histórico anterior a 2023 |
# | **Modelos de las fases 1-3** | *k-1* | contexto hasta *k-1*, horizontes 1, 2 y 3 (referencia: *k-3*, horizontes 3, 4 y 5) | — (zero-shot) o el propio contexto | — |
#
# **Conclusión: el sistema está limitado por diseño.** Las reglas permiten usar las ventas hasta *k-1*,
# pero todas las variables por fila del híbrido (retardos, medias móviles, cuota de roturas) acaban en
# *k-3*: cada nivel objetivo se calcula con dos semanas de ventas menos de las disponibles. El comentario
# de `features.py` («al pedir en la semana t solo se conocen las ventas hasta t-1 y el pedido tiene que
# cubrir hasta t+2») aplica el retardo de 3 respecto a la primera semana cubierta (*t*), cuando bastaba
# con 1. Solo los parámetros del champion (reentrenados al cerrar cada lote) llegan a veces a *k-1*.
#
# **Regla de la comparación.** Lo que permite VN2: contexto hasta *k-1* y horizontes 1, 2 y 3 para los
# modelos de series, y variables con retardo 1 para el híbrido (sección 6). El híbrido publicado
# (retardo 3) y el benchmark restringido a *k-3* (sección 4) quedan como referencia de lo publicado.

# %%
# (a) Las variables de la fila k usan como mucho k-3
s = fe[(fe["Store"] == fe["Store"].iloc[0]) & (fe["Product"] == fe["Product"].iloc[0])].set_index("week")
k = pd.Timestamp("2023-06-05")
assert s.loc[k, "lag_3"] == s.loc[k - pd.Timedelta(weeks=3), "demand_obs"]
assert np.isclose(s.loc[k, "ma_4"], s.loc[k - pd.Timedelta(weeks=6): k - pd.Timedelta(weeks=3), "demand_obs"].mean())
assert min(int(c.split("_")[1]) for c in fe.columns if c.startswith("lag_")) == C.MIN_LAG == 3
# (b) y3 de la fila k = demanda de k, k+1 y k+2
assert s.loc[k, "y3"] == s.loc[k: k + pd.Timedelta(weeks=2), "demand_obs"].sum()
# (c) El benchmark publicado usa la media de k-13 a k-1: cambiar solo la venta de k-1 cambia S_k
from retail import policy  # noqa: E402

probe = df.copy()
i = probe.index[(probe["Store"] == s["Store"].iloc[0]) & (probe["Product"] == s["Product"].iloc[0])
                & (probe["week"] == k - pd.Timedelta(weeks=1))]
probe.loc[i, "demand_obs"] += 100
before = policy.benchmark_order_up_to(df, [k]).iloc[:, 0]
after = policy.benchmark_order_up_to(probe, [k]).iloc[:, 0]
print("El benchmark de la semana", k.date(), "cambia si cambia la venta de k-1:", bool((after != before).any()))
# (d) Modelos de series
for lag in (1, 3):
    print(f"con t-{lag}: contexto hasta", P.context_end(k, lag).date(), "→ prevé",
          [w.date() for w in P.target_weeks(k)], "= horizontes", P.horizons(lag))

# (e) Hasta dónde llegan los parámetros del champion de cada semana de pedido
prom = hr.promotions().set_index("version")["cutoff"]
week_batch = {w: b.number for b in hr.pipeline.batches() for w in b.weeks}
champ = hr.champion_of_batch()
gap = pd.Series({w: int((w - prom[champ[b]]) / pd.Timedelta(weeks=1)) + 1 for w, b in week_batch.items()})
print(f"Sistema: los parámetros acaban entre k-{gap.min()} y k-{gap.max()} (mediana k-{int(gap.median())})")
pd.DataFrame({"lote": week_batch, "versión": {w: champ[b] for w, b in week_batch.items()},
              "parámetros hasta k-": gap}).groupby("lote").agg(
    versión=("versión", "first"), desde=("parámetros hasta k-", "min"), hasta=("parámetros hasta k-", "max")).T

# %% [markdown]
# **Demanda censurada.** `demand_obs` es la venta solo en semanas con stock; las roturas son NaN
# (demanda desconocida), no cero. El híbrido entrena con las filas observadas. Los modelos de series
# reciben el contexto con NaN (`protocol.context_panel`); si un modelo no los acepta se documenta en su
# fase qué alternativa se usa.

# %% [markdown]
# ## 2. Reproducción de las tres políticas publicadas
#
# Antes de evaluar nada nuevo, el arnés (`experiments/zoo/harness.py`) tiene que dar los mismos euros
# que `pipeline.costs_batch` (`docs/export/batch_costs.csv`). El arnés simula una sola vez las 67 semanas
# y reparte el coste por lotes; `costs_batch` simula desde el primer lote cada vez, pero como la
# simulación es causal da lo mismo.
#
# - **Benchmark**: `policy.benchmark_order_up_to`, tal cual.
# - **Congelado**: la versión 1 en todos los lotes.
# - **Sistema**: en cada lote, el champion que tuvo (`docs/export/batch_metrics.csv`). Los duelos no se
#   repiten: se toman las promociones publicadas (`model_events.csv`).
#
# Los modelos se cargan del registro de MLflow (stack levantado: `postgres`, `minio` y `mlflow`), con la
# misma llamada que `costs_batch` (`predict(..., params={"kind": "q83"})`). Las previsiones quedan en
# `experiments/cache/` para no depender del stack al volver a ejecutar.

# %%
weeks = P.stream_weeks()
published = [harness.forecast_target_levels(m, fe, weeks) for m in hr.all_published(df, source="registry")]
res_pub = pd.concat([harness.evaluate(fc, df, fe) for fc in published], ignore_index=True)
cmp = harness.check_reproduction(res_pub, {p: p for p in ("sistema", "congelado", "benchmark")})
print("¿Reproduce al céntimo?", cmp.attrs["ok_by_policy"], "· mayor diferencia (€):", cmp.attrs["max_abs_diff"])
assert cmp.attrs["ok"], cmp.attrs["bad_batches"]
cmp.xs("dif", axis=1, level=1).round(2).T

# %%
harness.summary(res_pub).round(3)

# %% [markdown]
# La comprobación redondea a céntimos antes de comparar: los costes son sumas de múltiplos de 0,2 € y
# 1 €, y las diferencias de ~1e-13 que deja la coma flotante no son descuadres. Además dice qué política
# y qué lotes fallan (`tests/test_zoo_protocol.py` lo prueba).
#
# Las tres políticas cuadran al céntimo en los 17 lotes: **59.453 €** el sistema, **62.003 €** el
# congelado y **57.870 €** el benchmark (sin las 2 semanas de arranque).
#
# Columnas: `coverage` es la fracción de filas con `y3` conocido en las que `S ≥ y3` (objetivo 0,83) y
# `s_over_y3` es ΣS / Σy3. El sistema está calibrado (0,833). Para el benchmark no son comparables:
# su nivel cubre 4 semanas de previsión, no 3. `wape` es el de la previsión media de la semana
# (en el benchmark, su media móvil desestacionalizada × el factor de la semana).

# %% [markdown]
# ## 3. Sensibilidad al entorno de entrenamiento
#
# Al reentrenar en el Mac las versiones 2-10 con el mismo código, los mismos cortes y la misma semilla,
# los costes del sistema no cuadran, aunque la versión 1 sí. La causa es la **plataforma** en la que se
# entrena XGBoost (macOS frente a Linux), no la semilla ni los datos:
#
# - v1 la entrenó `train_initial.py` en el Mac; v2-v10, el DAG de despliegue dentro de la imagen de
#   Airflow (Linux aarch64, xgboost 3.2.0).
# - Reentrenadas en la imagen de Airflow, v2-v10 dan exactamente los niveles registrados (ΔS = 0), y v1
#   no (hasta 343 unidades de diferencia en una fila).
# - Reentrenada en el Mac (xgboost 3.4.2), v1 da exactamente los niveles registrados, y v2-v10 no.
# - Los componentes de Prophet son idénticos en ambos entornos, y el número de hilos de XGBoost no
#   cambia nada. Que v1 cuadre en el Mac con 3.4.2 aunque se registró con 3.2.0 indica que el cambio de
#   versión no es lo que importa.
#
# Por eso la caché del arnés guarda el entorno en la clave (`hybrid_replay.local_env()`) y
# `Hybrid(envs=...)` permite combinar versiones entrenadas en entornos distintos, como en producción.

# %%
import contextlib  # noqa: E402
import io  # noqa: E402

with contextlib.redirect_stderr(io.StringIO()):   # avisos de Prophet («less than 730 days»): ver cuaderno 03
    res_mac = pd.concat([harness.evaluate(harness.forecast_target_levels(m, fe, weeks), df, fe)
                         for m in hr.all_published(df, source="retrain")[:2]], ignore_index=True)
res_mac["model"] += " (todo en el Mac)"
seeds_linux = pd.read_csv(ROOT / "experiments" / "cache" / "seeds_linux-xgb3.2.0.csv")
res_linux = seeds_linux[seeds_linux["seed"] == 42].drop(columns="seed").assign(
    model=lambda d: d["model"] + " (todo en Linux)")
env = harness.summary(pd.concat([res_pub, res_mac, res_linux]))[["cost", "holding", "shortage", "coverage", "wape"]]
env.round(3)

# %% [markdown]
# Con la misma semilla, los mismos datos y las mismas promociones, solo cambiando dónde se entrena:
#
# - el **sistema** va de unos 56.975 € (todo en el Mac) a unos 60.076 € (todo en Linux), frente a los
#   59.453 € publicados (v1 en el Mac y el resto en Linux);
# - el **congelado** (solo v1) va de 62.003 € en el Mac a unos 66.655 € en Linux.
#
# Son diferencias de miles de euros, del orden de la distancia entre el sistema y el benchmark
# (1.583 €). El coste de la política es muy sensible a pequeños cambios en los árboles del modelo
# cuantílico, así que una comparación solo es válida si los dos modelos se entrenan en las mismas
# condiciones. Las tres políticas de referencia son las **publicadas** (modelos registrados).

# %% [markdown]
# ## 4. El benchmark con la misma información que los modelos
#
# El benchmark publicado ve las ventas hasta *k-1*; el híbrido y los modelos de series, hasta *k-3*.
# Para separar «mejor modelo» de «más información», se evalúa también el benchmark con su ventana de
# 13 semanas desplazada a *k-15 … k-3* (`hybrid_replay.benchmark_levels(info_lag=3)`; con `info_lag=1`
# coincide bit a bit con `policy.benchmark_order_up_to`). El resto no cambia: mismos factores
# estacionales y nivel de 4 semanas.

# %%
w1, _ = hr.benchmark_levels(df, weeks, info_lag=1)
assert np.array_equal(w1.values, policy.benchmark_order_up_to(df, weeks).reindex(w1.index).values)
res_b3 = harness.evaluate(harness.forecast_target_levels(hr.Benchmark(df, info_lag=3), fe, weeks), df, fe)
res_info = pd.concat([res_pub, res_b3], ignore_index=True)
period = np.where(res_info["batch"] <= 13, "lotes 1-13 (2023)", "lotes 14-17 (ene-abr 2024)")
by_period = res_info.pivot_table(index="model", columns=period, values="cost", aggfunc="sum")
by_period["total"] = by_period.sum(axis=1)
by_period.round(1)

# %% [markdown]
# Quitarle al benchmark las dos semanas más recientes le cuesta poco: unos **200 €** en total (58.069 €
# frente a 57.870 €), y sigue por delante del sistema publicado (59.453 €). Una media móvil de 13
# semanas cambia despacio, así que dos semanas de retraso apenas la mueven. La ventaja del benchmark
# sobre el sistema no se explica por la información extra; está sobre todo en enero-abril de 2024.

# %% [markdown]
# ## 5. Variabilidad por la semilla de XGBoost
#
# ¿Qué diferencias son reales? Se reentrena el sistema completo (v1-v10 con las promociones publicadas)
# y el congelado (v1) con 10 semillas (`experiments/seeds.py`), con el mismo reparto de entornos que
# producción: v2-v10 dentro de la imagen de Airflow (Linux, xgboost 3.2.0) y v1 en el Mac. La semilla
# cambia el submuestreo de filas y columnas de los dos XGBoost (media y cuantílico); Prophet no depende
# de ella. La semilla 42 es la de producción y tiene que dar las cifras publicadas.

# %%
def seed_stats(seeds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    tot = seeds.pivot_table(index="seed", columns="model", values="cost", aggfunc="sum")
    bench, bench3 = res_pub.query("model == 'benchmark'")["cost"].sum(), res_b3["cost"].sum()
    st = tot.agg(["mean", "std", "min", "max"]).T
    st["rango"] = st["max"] - st["min"]
    st["gana al benchmark (t-1)"] = tot.lt(bench).mean()
    st["gana al benchmark (t-3)"] = tot.lt(bench3).mean()
    st.loc["sistema", "gana al congelado (misma semilla)"] = (tot["sistema"] < tot["congelado"]).mean()
    st.loc["sistema", "gana al congelado (100 pares)"] = np.mean([a < b for a in tot["sistema"] for b in tot["congelado"]])
    return tot, st


seeds = pd.read_csv(ROOT / "experiments" / "cache" / "seeds_produccion.csv")
tot, st = seed_stats(seeds)
assert tot.loc[42].round(1).to_dict() == res_pub.groupby("model")["cost"].sum().round(1)[["congelado", "sistema"]].to_dict()
print("Semilla 42 = publicado ✓")
st.round(3)

# %%
for per, lo, hi in [("lotes 1-13", 1, 13), ("lotes 14-17", 14, 17)]:
    t = seeds[seeds["batch"].between(lo, hi)].pivot_table(index="seed", columns="model", values="cost", aggfunc="sum")
    b = res_pub[(res_pub["model"] == "benchmark") & res_pub["batch"].between(lo, hi)]["cost"].sum()
    print(f"{per}: benchmark {b:,.0f} € · " + " · ".join(
        f"{m} {t[m].mean():,.0f} ± {t[m].std():,.0f} € (gana al benchmark en {(t[m] < b).mean():.0%})" for m in t))
tot.round(1)

# %% [markdown]
# Como comparación, las mismas 10 semillas con todo entrenado en Linux:

# %%
seed_stats(seeds_linux)[1].round(3)

# %% [markdown]
# **Lectura** (reparto de entornos de producción, 10 semillas):
#
# - **Sistema**: 59.598 ± 238 € (de 59.290 a 60.002 €). **Congelado**: 61.740 ± 281 € (de 61.411 a
#   62.234 €).
# - El sistema gana al congelado con las 10 semillas y en los 100 pares: la mejora del reentrenamiento
#   (~2.100 €) es real.
# - El sistema no gana al benchmark con ninguna semilla, ni al publicado (t-1) ni al de información
#   t-3. La distancia (~1.700 €, unas 7 desviaciones) es real. Gana en todos los casos en los lotes 1-13
#   y pierde en todos en los lotes 14-17.
# - Dentro de un mismo entorno, la semilla mueve el coste total unos ±250 € (1 desviación). Entre dos
#   variantes del híbrido entrenadas en las mismas condiciones, diferencias de menos de ~500 € no son
#   concluyentes. Cambiar de plataforma lo mueve mucho más (§3), y con todo entrenado en Linux el
#   congelado sale bastante peor y más disperso (67.222 ± 1.103 €).

# %% [markdown]
# ## 6. El híbrido con la información real de VN2 (retardo 1)
#
# El mismo híbrido, con todas las variables por fila desplazadas 1 semana en vez de 3
# (`experiments/zoo/lagged.py`: sustituye `MIN_LAG` y `LAGS` mientras se calculan las variables, así
# que el código es exactamente el de `features.py` e `hybrid.py`). Retardos `[1, 2, 3, 6, 13, 52]`,
# medias móviles hasta *t-1* y las variables de Prophet referidas a la misma ventana.
#
# **Mismo protocolo que el sistema, sin copiar sus decisiones.** `experiments/zoo/production.py` repite
# las reglas de `pipeline.py` lote a lote: WAPE frente al de referencia, drift de Evidently frente a las
# 52 semanas anteriores al corte del champion, `monitor.decide`, duelo en las 2 últimas semanas y
# promoción si mejora más de un 1 %. El WAPE de referencia inicial es el de validación en 2022, como en
# `train_initial.py`. Cada variante toma sus propias decisiones.
#
# **Entorno.** Todo se entrena en la imagen de Airflow (Linux, xgboost 3.2.0), v1 incluido, con 10
# semillas (`experiments/production_runs.py`). El sistema publicado (retardo 3) se reentrena igual, para
# compararlos en las mismas condiciones.
#
# **Validación del simulador.** Con retardo 3, semilla 42 y el v1 registrado (el único entrenado en el
# Mac), tiene que repetir producción: mismo WAPE, drift y decisión en cada lote, mismos duelos y los
# mismos euros.

# %%
PROD = ROOT / "experiments" / "cache" / "production"
val = "validacion_lag3_s42_v1registrado"
vm = pd.read_csv(PROD / f"{val}_monitorizacion.csv").merge(
    pd.read_csv(ROOT / "docs" / "export" / "batch_metrics.csv"), on="batch", suffixes=("", "_pub"))
ve = pd.read_csv(PROD / f"{val}_eventos.csv").merge(
    pd.read_csv(ROOT / "docs" / "export" / "model_events.csv"), on="batch", suffixes=("", "_pub"))
vc = pd.read_csv(PROD / f"{val}_costes.csv")
check = {
    "WAPE (máx. |Δ|)": (vm["wape"] - vm["wape_pub"]).abs().max(),
    "WAPE de referencia (máx. |Δ|)": (vm["wape_ref"] - vm["wape_ref_pub"]).abs().max(),
    "drift (máx. |Δ|)": (vm["drift_share"] - vm["drift_share_pub"]).abs().max(),
    "decisiones iguales": bool((vm["decision"] == vm["decision_pub"]).all()),
    "versiones iguales": bool((vm["model_version"].astype(str) == vm["model_version_pub"].astype(str)).all()),
    "eventos iguales": bool(len(ve) == 11 and (ve["event"] == ve["event_pub"]).all()),
    "WAPE de los duelos (máx. |Δ|)": (ve["wape_candidate"] - ve["wape_candidate_pub"]).abs().max(),
}
vc["model"] = vc["model"].str.replace(" (retardo 3)", "", regex=False)
cmpv = harness.check_reproduction(vc, {"sistema": "sistema", "congelado": "congelado"})
check["costes al céntimo"] = cmpv.attrs["ok_by_policy"]
pd.Series(check, dtype=object).to_frame("validación")

# %%
def load_runs(pattern: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    costs = pd.concat([pd.read_csv(f) for f in sorted(PROD.glob(f"{pattern}_costes.csv"))], ignore_index=True)
    mon = pd.concat([pd.read_csv(f) for f in sorted(PROD.glob(f"{pattern}_monitorizacion.csv"))], ignore_index=True)
    ev = pd.concat([pd.read_csv(f) for f in sorted(PROD.glob(f"{pattern}_eventos.csv"))], ignore_index=True)
    return costs, mon, ev


runs, mon, ev = load_runs("lag[13]_s*_linux-xgb3.2.0")
bench, bench3 = res_pub.query("model == 'benchmark'")["cost"].sum(), res_b3["cost"].sum()
tot = runs.pivot_table(index="seed", columns="model", values="cost", aggfunc="sum")
order = ["sistema (retardo 1)", "congelado (retardo 1)", "sistema (retardo 3)", "congelado (retardo 3)"]
tot = tot[order]
st = tot.agg(["mean", "std", "min", "max"]).T
st["gana al benchmark (t-1)"] = tot.lt(bench).mean()
st["gana al benchmark (t-3)"] = tot.lt(bench3).mean()
st["gana al sistema publicado"] = tot.lt(pub_tot := res_pub.query("model == 'sistema'")["cost"].sum()).mean()
st["promociones (media)"] = ev[ev["event"] == "promoted"].groupby(["lag", "seed"]).size().groupby("lag").mean().rename(
    lambda k: f"sistema (retardo {k})")
print(f"Referencias: sistema publicado {pub_tot:,.1f} € · benchmark {bench:,.1f} € · benchmark (t-3) {bench3:,.1f} €")
st.round(3)

# %%
pairs = {
    "sistema r1 < sistema r3 (misma semilla)": (tot["sistema (retardo 1)"] < tot["sistema (retardo 3)"]).mean(),
    "sistema r1 < congelado r1 (misma semilla)": (tot["sistema (retardo 1)"] < tot["congelado (retardo 1)"]).mean(),
    "congelado r1 < congelado r3 (misma semilla)": (tot["congelado (retardo 1)"] < tot["congelado (retardo 3)"]).mean(),
    "mejora media del retardo 1 en el sistema (€)": (tot["sistema (retardo 3)"] - tot["sistema (retardo 1)"]).mean(),
    "mejora media del retardo 1 en el congelado (€)": (tot["congelado (retardo 3)"] - tot["congelado (retardo 1)"]).mean(),
}
pd.Series(pairs).round(3).to_frame("valor")

# %% [markdown]
# ### Enero-abril de 2024 (lotes 14-17): ¿el exceso de stock era por el retardo?

# %%
def period_table(lo: int, hi: int) -> pd.DataFrame:
    r = runs[runs["batch"].between(lo, hi)]
    g = r.groupby(["model", "seed"])[["cost", "holding", "shortage"]].sum()
    g["coverage"] = r.groupby(["model", "seed"])["coverage"].mean()
    g["s_over_y3"] = r.groupby(["model", "seed"])["s_over_y3"].mean()
    t = g.groupby("model").agg(["mean", "std"])
    t.columns = [f"{a} {b}" for a, b in t.columns]
    ref = pd.concat([res_pub, res_b3])
    ref = ref[ref["batch"].between(lo, hi)].groupby("model")[["cost", "holding", "shortage", "coverage", "s_over_y3"]].agg(
        {"cost": "sum", "holding": "sum", "shortage": "sum", "coverage": "mean", "s_over_y3": "mean"})
    ref.columns = [f"{c} mean" for c in ref.columns]
    ref.index = [f"{m} (publicado)" if m in ("sistema", "congelado") else m for m in ref.index]
    return pd.concat([t.reindex(order), ref])[["cost mean", "cost std", "holding mean", "shortage mean",
                                                "coverage mean", "s_over_y3 mean"]]


print("Lotes 14-17"); display(period_table(14, 17).round(3))  # noqa: F821
print("Lotes 1-13"); display(period_table(1, 13).round(3))  # noqa: F821

# %% [markdown]
# **Lectura** (10 semillas, todo en Linux, cada variante con sus propias promociones):
#
# - **El retardo 1 no mejora el sistema.** Con retardo 1 cuesta 61.488 ± 740 € y con retardo 3,
#   60.859 ± 609 €: el de retardo 1 sale ~630 € *peor* de media y solo gana en 3 de las 10 semillas.
#   La diferencia está dentro del ruido (~1 desviación), así que la conclusión honesta es «no mejora».
#   El congelado tampoco cambia (67.003 frente a 67.222 €).
# - **La previsión media sí mejora**, como era de esperar con 2 semanas más de información: WAPE 0,551
#   frente a 0,563. Pero eso no se traduce en euros: el coste lo decide el cuantil de 3 semanas.
# - **Enero-abril de 2024 no se explica por el retardo.** En los lotes 14-17 el retardo 1 baja el coste
#   ~250 € (14.569 frente a 14.819 €, dentro del ruido), y los dos siguen ~2.700 € por encima del
#   benchmark (11.868 €). El stock sigue siendo el problema: el nivel objetivo es ~1,57-1,59 veces la
#   demanda real de 3 semanas y cubre el 85-87 % de las filas, por encima del 83 % buscado. El exceso de
#   enero viene del modelo cuantílico (sobreestima tras la Navidad) y no de ver la demanda dos semanas tarde.
# - **Con retardo 1 se promociona menos y de forma más irregular** (6,6 ± 1,7 promociones frente a
#   8,3 ± 0,5): el WAPE de referencia inicial es más bajo (0,58 frente a 0,60) y los challengers lo tienen
#   más difícil para ganar el duelo por más de un 1 %.
# - **Ninguna de las 40 ejecuciones gana al benchmark**, ni al publicado ni al restringido a *t-3*, ni al
#   sistema publicado (59.453 €). Entrenado entero en Linux, el sistema de retardo 3 sale ~1.400 € peor
#   que el publicado: el v1 entrenado en el Mac fue un punto de partida favorable (§3).

# %% [markdown]
# ## 7. Fase 1 · Decisiones en la validación de 2022
#
# Protocolo principal desde aquí: información hasta *t-1* (regla de VN2). Todo se calcula en la imagen
# de Airflow (`experiments/phase1_runs.py`; statsforecast 2.1.1 se instala aparte, sin tocar la imagen).
# Cada decisión se toma con las 12 semanas de validación (10-10-2022 a 26-12-2022), jugadas con el mismo
# simulador y estado inicial que los lotes (`experiments/zoo/validation.py`), y se fija antes de evaluar
# los 17 lotes.
#
# **Modelos** (`experiments/zoo/classical.py`), reajustados cada semana de pedido con el contexto hasta
# *t-1*: Croston SBA, TSB (α = 0,1 para demanda y probabilidad, el mismo suavizado que Croston, sin
# ajustar), ETS automático (`AutoETS(season_length=52)`: statsforecast no admite estacionalidad con
# periodo > 24, así que es un ETS sin estacionalidad) y estacional ingenua (52 semanas; sin dato un año
# antes, media de 13 semanas, como `baselines.seasonal_naive`).
#
# ### 7.1 Demanda censurada
#
# statsforecast no admite huecos. Las semanas sin stock se imputan con la media de las 8 semanas con
# stock anteriores (solo pasado). Comparación con pasar las ventas tal cual (rotura = venta), con
# Croston SBA en la validación:

# %%
from experiments.zoo import classical as K  # noqa: E402
from experiments.zoo import lagged  # noqa: E402
from experiments.zoo import phase1 as F  # noqa: E402
from experiments.zoo import validation as V  # noqa: E402
from retail.metrics import bias, wape  # noqa: E402

P1 = ROOT / "experiments" / "cache" / "phase1"
ENV = "linux-xgb3.2.0"
fe1 = lagged.build_features(df, 1)
vweeks = P.validation_weeks()
rows = {}
for f, label in (("croston_sba", "roturas imputadas"), ("croston_sba_ventas", "ventas tal cual")):
    a = F.load_classical(f, fe1, P1 / f"{f}_{ENV}.parquet")
    v = a[a["week"].isin(vweeks)]
    rows[label] = {"WAPE": wape(v["d1"], v["f1"]), "sesgo": bias(v["d1"], v["f1"])}
print(f"Semanas sin stock en la validación: {(~fe1[fe1['week'].isin(vweeks)]['in_stock'].astype(bool)).mean():.1%}")
pd.DataFrame(rows).T.round(3)

# %% [markdown]
# Con solo un 2,7 % de semanas sin stock en la validación, la diferencia es pequeña, pero va en la
# dirección esperada: tratar la rotura como venta hace la previsión más baja (sesgo −26,5 % frente a
# −23,6 %). Se usa la imputación. El sesgo negativo de los dos es de la época: octubre-diciembre es una
# subida de demanda.
#
# ### 7.2 Método de agregación del percentil de 3 semanas
#
# Percentil por residuos empíricos recientes (26 semanas de pedido cuyo y3 ya se conoce al pedir),
# escalados por la demanda media de la serie. Tres métodos: (a) muestreo independiente por paso,
# (b) suma de cuantiles por paso, (c) residuos directos de la suma de 3 semanas. Se elige el de
# cobertura más cercana al 83,3 % con p = 0,833 en la validación.

# %%
CLASSICAL = ["croston_sba", "tsb", "ets", "seasonal_naive"]
cl, dec = {}, {}
for name in CLASSICAL:
    cl[name] = F.load_classical(name, fe1, P1 / f"{name}_{ENV}.parquet")
    dec[name] = F.classical_decisions(cl[name], df, fe1)
calib = pd.DataFrame({n: {**{f"cobertura ({m})": c for m, c in d["calibration"].items()}, "método": d["method"]}
                      for n, d in dec.items()}).T
calib

# %% [markdown]
# Los tres métodos cubren menos del 83 % en la validación, porque los residuos de primavera y verano se
# quedan cortos en la subida de octubre-diciembre. Gana (b) en los cuatro modelos, justamente porque
# sobreestima: es una elección hecha por el periodo de validación más que por el método (se vuelve
# sobre esto en la sección 8).
#
# ### 7.3 Percentil por coste de validación
#
# Rejilla 0,60-0,85 (de 0,05 en 0,05, más 0,833). Para el híbrido de retardo 1, en cada ventana de
# validación se reentrena el cuantílico con lo anterior a su inicio (como `backtest.py`) en cada
# percentil, con 10 semillas, y se elige el percentil de menor coste **medio**.

# %%
hv = pd.read_csv(P1 / "hibrido_val_costes.csv")
hv_mean = hv.groupby("p")[["cost", "coverage", "s_over_y3", "W", "censored_share"]].mean()
val_cost = pd.DataFrame({n: d["validation"]["cost"] for n, d in dec.items()})
val_cost["híbrido retardo 1 (media de 10 semillas)"] = hv_mean["cost"]
val_cost.index = [f"{p:.3f}" for p in val_cost.index]
p_star = {n: d["p_star"] for n, d in dec.items()} | {"híbrido retardo 1": V.choose_percentile(hv_mean["cost"])}
print("Percentil elegido:", {k: round(v, 2) for k, v in p_star.items()})
print("Híbrido, percentil de menor coste por semilla:",
      hv.loc[hv.groupby("seed")["cost"].idxmin()].set_index("seed")["p"].round(2).to_dict())
val_cost.round(0)

# %% [markdown]
# El híbrido elige 0,65, aunque la curva es casi plana entre 0,65 y 0,70 (10 € de diferencia, menos que
# la desviación entre semillas); por semilla, la mayoría elige 0,70. La estacional ingenua queda en el
# borde de la rejilla (0,60). Croston, TSB y ETS eligen 0,70. Ninguno elige 0,83.
#
# ### 7.4 La hipótesis del ratio crítico multiperiodo
#
# El 0,833 es el ratio crítico si una unidad que sobra paga almacenaje **una** semana. En VN2 se queda en
# la estantería y paga 0,2 € cada semana hasta venderse. Se mide en la validación, siguiendo cada unidad
# en orden de llegada (FIFO), cuántos finales de semana pasa en la estantería una unidad que sobra (*W*).
# Si cuesta h·W, el percentil que equilibra es b / (b + h·W). Como *W* depende del propio percentil (más
# stock, más tiempo en la estantería), se busca el punto fijo p = b / (b + h·W(p)).

# %%
wtab = {}
for n, d in dec.items():
    v = d["validation"]
    wtab[n] = {"W con p = 0,833": v.loc[C.CRITICAL_RATIO, "W"], "censuradas con 0,833": v.loc[C.CRITICAL_RATIO, "censored_share"],
               "ratio multiperiodo con 0,833": V.multiperiod_ratio(v.loc[C.CRITICAL_RATIO, "W"]),
               "punto fijo": F.fixed_point(v["W"]), "elegido en validación": d["p_star"]}
wtab["híbrido retardo 1"] = {"W con p = 0,833": hv_mean.loc[C.CRITICAL_RATIO, "W"],
                             "censuradas con 0,833": hv_mean.loc[C.CRITICAL_RATIO, "censored_share"],
                             "ratio multiperiodo con 0,833": V.multiperiod_ratio(hv_mean.loc[C.CRITICAL_RATIO, "W"]),
                             "punto fijo": F.fixed_point(hv_mean["W"]), "elegido en validación": p_star["híbrido retardo 1"]}
pd.DataFrame(wtab).T.round(3)

# %% [markdown]
# Una unidad sobrante pasa de media **unas 2 semanas** en la estantería (1,9-2,3 según el modelo y el
# percentil; es una cota inferior: entre un 20 y un 30 % de las unidades siguen sin vender al acabar
# las 10 semanas). Con W ≈ 2 el ratio crítico es 1 / (1 + 0,2 · 2) ≈ 0,71, y el punto fijo sale
# **0,69-0,72** en todos los modelos, frente al **0,65-0,70** que eligen por coste en la validación
# (0,60 en la estacional ingenua, en el borde). Las dos vías llegan, sin mirar los lotes, a un percentil
# bastante por debajo de 0,83: la hipótesis se sostiene. La coincidencia no es exacta: la medida de W
# está censurada (la subestima) y la curva de coste de validación es plana en esa zona.

# %% [markdown]
# ## 8. Fase 1 · Resultados en los 17 lotes
#
# Con los métodos y percentiles ya fijados. Clásicos: deterministas (una ejecución). Híbrido de retardo
# 1: 10 semillas, con las mismas versiones y promociones que su ejecución de la sección 6 (el modelo
# cuantílico no interviene en la monitorización); con 0,833 reproduce esa ejecución exactamente.

# %%
cl_res = pd.concat([F.classical_stream(n, cl[n], dec[n], df, fe1) for n in CLASSICAL], ignore_index=True)
hy_res = pd.read_csv(P1 / "hibrido_lotes_costes.csv")
prod1 = pd.concat([pd.read_csv(f) for f in sorted(PROD.glob(f"lag1_s*_{ENV}_costes.csv"))])
chk = hy_res[hy_res["percentile"] == "0,83"].pivot_table(index="seed", columns="model", values="cost", aggfunc="sum")
chk_prod = prod1.pivot_table(index="seed", columns="model", values="cost", aggfunc="sum")
assert np.allclose(chk["sistema (retardo 1) (p 0,83)"], chk_prod["sistema (retardo 1)"])
print("Híbrido con 0,833 = su ejecución de producción (sección 6) ✓")


def table(res_cl, res_hy, lo=1, hi=17):
    rc = res_cl[res_cl["batch"].between(lo, hi)]
    t = rc.groupby("model", sort=False).agg(coste=("cost", "sum"), almacenaje=("holding", "sum"),
                                            roturas=("shortage", "sum"), cobertura=("coverage", "mean"),
                                            S_y3=("s_over_y3", "mean"), wape=("wape", "mean"))
    t["± (semillas)"] = np.nan
    rh = res_hy[res_hy["batch"].between(lo, hi)]
    g = rh.groupby(["model", "seed"]).agg(coste=("cost", "sum"), almacenaje=("holding", "sum"),
                                          roturas=("shortage", "sum"), cobertura=("coverage", "mean"),
                                          S_y3=("s_over_y3", "mean"))
    h = g.groupby("model").mean()
    h["± (semillas)"] = g.groupby("model")["coste"].std()
    ref = pd.concat([res_pub, res_b3])
    ref = ref[ref["batch"].between(lo, hi)].groupby("model").agg(
        coste=("cost", "sum"), almacenaje=("holding", "sum"), roturas=("shortage", "sum"),
        cobertura=("coverage", "mean"), S_y3=("s_over_y3", "mean"), wape=("wape", "mean"))
    ref.index = [f"{m} (publicado)" if m in ("sistema", "congelado") else m for m in ref.index]
    out = pd.concat([h, t, ref]).sort_values("coste")
    bench_lo_hi = ref.loc["benchmark", "coste"]
    out["frente al benchmark"] = out["coste"] - bench_lo_hi
    return out


print("Lotes 1-17")
display(table(cl_res, hy_res).round(3))  # noqa: F821

# %%
print("Lotes 14-17 (enero-abril de 2024)")
display(table(cl_res, hy_res, 14, 17).round(3))  # noqa: F821
print("Lotes 1-13")
display(table(cl_res, hy_res, 1, 13).round(3))  # noqa: F821

# %% [markdown]
# ### 8.1 Dos efectos por separado: modelo y percentil
#
# - **Efecto del percentil**: el mismo modelo con el percentil de validación frente a 0,833.
# - **Efecto del modelo**: cada modelo frente al híbrido de retardo 1 **con el mismo percentil**
#   (0,833 en una columna, el de validación de cada uno en la otra).

# %%
tot_cl = cl_res.groupby(["model"])["cost"].sum()
tot_hy = hy_res.groupby(["model", "seed"])["cost"].sum().groupby("model").mean()
allm = pd.concat([tot_cl, tot_hy])
names = {"híbrido retardo 1 (sistema)": "sistema (retardo 1)", "híbrido retardo 1 (congelado)": "congelado (retardo 1)",
         **{n: n for n in CLASSICAL}}
hy_ref = {lab: allm[f"sistema (retardo 1) (p {lab})"] for lab in ("0,83", "validación")}
dec_tab = {}
for label, base in names.items():
    c83, cst = allm[f"{base} (p 0,83)"], allm[f"{base} (p validación)"]
    dec_tab[label] = {"p elegido": p_star.get(base, p_star["híbrido retardo 1"]), "coste con 0,833": c83,
                      "coste con p elegido": cst, "efecto del percentil": cst - c83,
                      "efecto del modelo con 0,833": c83 - hy_ref["0,83"],
                      "efecto del modelo con p elegido": cst - hy_ref["validación"]}
pd.DataFrame(dec_tab).T.round(2)

# %% [markdown]
# ### 8.2 Diagnóstico (no elegible): ¿cuánto pesó la elección del método (b)?
#
# Solo para entender el resultado, **no** para elegir: Croston SBA en los lotes con los tres métodos de
# agregación. La decisión sigue siendo la de la validación.

# %%
offs_all = K.offsets(cl["croston_sba"], vweeks + weeks, [C.CRITICAL_RATIO, p_star["croston_sba"]])
s_cr = cl["croston_sba"][cl["croston_sba"]["week"].isin(weeks)]
diag = {}
for m in "abc":
    for lab, p in (("0,833", C.CRITICAL_RATIO), ("validación", p_star["croston_sba"])):
        r = harness.evaluate(harness.Forecast("x", K.target_levels(s_cr, offs_all[m], p)), df, fe1)
        diag[(m, lab)] = {"coste": r["cost"].sum(), "cobertura": r["coverage"].mean(), "S_y3": r["s_over_y3"].mean()}
pd.DataFrame(diag).T.round(3)

# %% [markdown]
# **Lectura de la fase 1**
#
# - **El percentil pesa mucho más que el modelo.** El híbrido de retardo 1 pasa de 61.488 ± 740 € con
#   0,833 a **52.543 ± 381 €** con el 0,65 de validación (−8.945 €, con las 10 semillas). Gana al
#   benchmark (57.870 €) por ~5.300 € con todas las semillas, y al sistema publicado (59.453 €) por
#   ~6.900 €. El congelado con 0,65 (53.990 ± 283 €) también gana al benchmark: reentrenar aporta
#   ~1.450 € más.
# - **Enero-abril de 2024 era sobre todo el percentil.** En los lotes 14-17 el híbrido con 0,65 cuesta
#   10.922 ± 194 €, por debajo del benchmark (11.868 €); con 0,833 costaba 14.569 €. El retardo solo
#   movía ~250 € (sección 6).
# - **Los clásicos quedan lejos del híbrido.** Con el percentil de validación, el mejor (Croston SBA,
#   62.648 €) cuesta ~10.100 € más que el híbrido y ~4.800 € más que el benchmark. Con 0,833 sus costes se
#   disparan (103.612-123.234 €): el método (b), elegido en una validación de demanda creciente,
#   sobrecubre en los lotes (cobertura ~0,90, S ≈ 2,2 veces y3). El diagnóstico 8.2 muestra que con otro
#   método el desastre a 0,833 sería menor, pero con el percentil de validación los tres métodos
#   quedan parecidos (60.800-62.650 €): el resultado no depende de esa elección.
# - **La previsión media no decide.** El WAPE de los clásicos (0,60-0,74) no está lejos del del híbrido
#   (0,55), pero la forma de la distribución (el cuantil de 3 semanas) es lo que fija el coste.

# %%
res_pub.to_csv(ROOT / "experiments" / "cache" / "fase0_publicadas.csv", index=False)
res_mac.to_csv(ROOT / "experiments" / "cache" / "fase0_mac.csv", index=False)
res_b3.to_csv(ROOT / "experiments" / "cache" / "benchmark_t3.csv", index=False)
