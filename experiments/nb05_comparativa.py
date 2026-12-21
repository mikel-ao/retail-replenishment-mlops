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
#
# **Nombres en las tablas.** Para que no haya ambigüedad entre modelos, las tablas usan: **híbrido
# (reentreno por lote)** para el «sistema» (el híbrido con champion reentrenado y promocionado lote a
# lote), **híbrido (sin reentreno)** para el «congelado» (la versión 1 en todos los lotes), **Kumo
# (cabeza fija)** y **Kumo (cabeza reentrenada por lote)** para las dos variantes de Kumo. En el texto
# y en el código, «sistema» y «congelado» se refieren a las dos variantes del híbrido.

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

import re  # noqa: E402

KUMO_NAMES = {"congelado": "Kumo (cabeza fija)", "sistema": "Kumo (cabeza reentrenada por lote)"}


def nombre(x):
    """Nombre de las tablas a partir del nombre interno (sistema/congelado, kumo sistema/congelado)."""
    if not isinstance(x, str):
        return x
    x = re.sub(r"\bkumo (congelado|sistema)\b", lambda m: KUMO_NAMES[m.group(1)], x)
    x = x.replace("(sistema)", "(reentreno por lote)").replace("(congelado)", "(sin reentreno)")
    x = re.sub(r"\bsistema\b", "híbrido (reentreno por lote)", x)
    return re.sub(r"\bcongelado\b", "híbrido (sin reentreno)", x)


def rn(obj):
    """Aplica `nombre` al índice, a las columnas y a la columna `model` de una tabla (solo al mostrarla)."""
    obj = obj.rename(index=nombre, columns=nombre) if isinstance(obj, pd.DataFrame) else obj.rename(index=nombre)
    if isinstance(obj, pd.DataFrame) and "model" in obj:
        obj = obj.assign(model=obj["model"].map(nombre))
    return obj


pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 80)   # nombres largos de las tablas (ver la nota de nombres)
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
print(f"Híbrido (reentreno por lote): los parámetros acaban entre k-{gap.min()} y k-{gap.max()} (mediana k-{int(gap.median())})")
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
# que `pipeline.costs_batch` en la ejecución publicada. Se compara con la copia archivada
# `docs/export/v1_p0833/` (versiones v1-v10, percentil 0,833), no con `docs/export/`, que cambiará cuando
# se repitan los lotes con el percentil nuevo. El arnés simula una sola vez las 67 semanas y reparte el
# coste por lotes; `costs_batch` simula desde el primer lote cada vez, pero como la simulación es causal
# da lo mismo.
#
# - **Benchmark**: `policy.benchmark_order_up_to`, tal cual.
# - **Congelado**: la versión 1 en todos los lotes.
# - **Sistema**: en cada lote, el champion que tuvo (`batch_metrics.csv` de la copia). Los duelos no se
#   repiten: se toman las promociones publicadas (`model_events.csv` de la copia).
#
# Los modelos se cargan del registro de MLflow (stack levantado: `postgres`, `minio` y `mlflow`), con la
# misma llamada que `costs_batch` (`predict(..., params={"kind": "q_target_legacy"})`: son versiones sin
# `quantile_alpha`, del percentil 0,833). Las previsiones quedan en
# `experiments/cache/` para no depender del stack al volver a ejecutar.

# %%
weeks = P.stream_weeks()
published = [harness.forecast_target_levels(m, fe, weeks) for m in hr.all_published(df, source="registry")]
res_pub = pd.concat([harness.evaluate(fc, df, fe) for fc in published], ignore_index=True)
cmp = harness.check_reproduction(res_pub, {p: p for p in ("sistema", "congelado", "benchmark")})
print("¿Reproduce al céntimo?", cmp.attrs["ok_by_policy"], "· mayor diferencia (€):", cmp.attrs["max_abs_diff"])
assert cmp.attrs["ok"], cmp.attrs["bad_batches"]
rn(cmp.xs("dif", axis=1, level=1).round(2).T)

# %%
rn(harness.summary(res_pub).round(3))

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
rn(env.round(3))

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
rn(by_period.round(1))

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
rn(st.round(3))

# %%
for per, lo, hi in [("lotes 1-13", 1, 13), ("lotes 14-17", 14, 17)]:
    t = seeds[seeds["batch"].between(lo, hi)].pivot_table(index="seed", columns="model", values="cost", aggfunc="sum")
    b = res_pub[(res_pub["model"] == "benchmark") & res_pub["batch"].between(lo, hi)]["cost"].sum()
    print(f"{per}: benchmark {b:,.0f} € · " + " · ".join(
        f"{nombre(m)} {t[m].mean():,.0f} ± {t[m].std():,.0f} € (gana al benchmark en {(t[m] < b).mean():.0%})" for m in t))
rn(tot.round(1))

# %% [markdown]
# Como comparación, las mismas 10 semillas con todo entrenado en Linux:

# %%
rn(seed_stats(seeds_linux)[1].round(3))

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
    pd.read_csv(P.PUBLISHED_DIR / "batch_metrics.csv"), on="batch", suffixes=("", "_pub"))
ve = pd.read_csv(PROD / f"{val}_eventos.csv").merge(
    pd.read_csv(P.PUBLISHED_DIR / "model_events.csv"), on="batch", suffixes=("", "_pub"))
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
print(f"Referencias: híbrido (reentreno por lote) publicado {pub_tot:,.1f} € · benchmark {bench:,.1f} € · benchmark (t-3) {bench3:,.1f} €")
rn(st.round(3))

# %%
pairs = {
    "sistema r1 < sistema r3 (misma semilla)": (tot["sistema (retardo 1)"] < tot["sistema (retardo 3)"]).mean(),
    "sistema r1 < congelado r1 (misma semilla)": (tot["sistema (retardo 1)"] < tot["congelado (retardo 1)"]).mean(),
    "congelado r1 < congelado r3 (misma semilla)": (tot["congelado (retardo 1)"] < tot["congelado (retardo 3)"]).mean(),
    "mejora media del retardo 1 en el sistema (€)": (tot["sistema (retardo 3)"] - tot["sistema (retardo 1)"]).mean(),
    "mejora media del retardo 1 en el congelado (€)": (tot["congelado (retardo 3)"] - tot["congelado (retardo 1)"]).mean(),
}
rn(pd.Series(pairs).round(3).to_frame("valor"))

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


print("Lotes 14-17"); display(rn(period_table(14, 17).round(3)))  # noqa: F821
print("Lotes 1-13"); display(rn(period_table(1, 13).round(3)))  # noqa: F821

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
display(rn(table(cl_res, hy_res).round(3)))  # noqa: F821

# %%
print("Lotes 14-17 (enero-abril de 2024)")
display(rn(table(cl_res, hy_res, 14, 17).round(3)))  # noqa: F821
print("Lotes 1-13")
display(rn(table(cl_res, hy_res, 1, 13).round(3)))  # noqa: F821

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
rn(pd.DataFrame(dec_tab).T.round(2))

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

# %% [markdown]
# ## 9. El benchmark con las mismas oportunidades
#
# El híbrido ha podido elegir su percentil en la validación; el benchmark, no. Para que la comparación
# sea justa se le dan las mismas oportunidades (`experiments/zoo/benchmark_fair.py`), siempre con
# información hasta *t-1* y con los factores estacionales de la validación calculados solo con datos
# anteriores al 10-10-2022:
#
# 1. **Semanas de cobertura** (4 en VN2), elegidas en la rejilla 2-6 por coste de validación.
# 2. **Percentil sobre su previsión**: la previsión semanal del benchmark pasa por el mismo tratamiento
#    que los clásicos de la fase 1 (residuos empíricos, método por calibración y percentil por coste).
#
# **Regla añadida después de la fase 1**: si el percentil de menor coste de validación cae en el borde
# inferior de la rejilla (0,60), se amplía hacia abajo de 0,05 en 0,05 hasta que quede dentro. Le
# ocurre al benchmark con percentil (elige 0,55) y a la estacional ingenua (que con la ampliación sigue
# en 0,60). Se introdujo tras ver los resultados de la fase 1, pero la decisión sigue siendo solo de
# validación.

# %%
from experiments.zoo import benchmark_fair as B  # noqa: E402

cov_val = B.coverage_validation(df, fe1)
cov_star = int(cov_val["cost"].idxmin())
print("Semanas de cobertura elegidas en validación:", cov_star)
display(cov_val[["cost", "holding", "shortage", "fill_rate"]].round(1))  # noqa: F821
bfc = pd.read_parquet(P1 / "benchmark_prevision.parquet")
ba = K.attach(bfc, fe1)
bdec = F.classical_decisions(ba, df, fe1, extend=True)
print("Benchmark + percentil · calibración:", {k: round(v, 3) for k, v in bdec["calibration"].items()},
      "· método", bdec["method"], "· percentil", bdec["p_star"])
bdec["validation"][["cost", "coverage", "W"]].round(3)

# %%
bench_fair = pd.concat([
    harness.evaluate(harness.forecast_target_levels(hr.Benchmark(df, coverage=cov_star), fe1, weeks), df, fe1),
    F.classical_stream("benchmark + percentil", ba, bdec, df, fe1),
], ignore_index=True)
hy3 = pd.read_csv(P1 / "hibrido_lotes_costes_lag3.csv")
cmp_b = {}
for lo, hi, lab in ((1, 17, "lotes 1-17"), (1, 13, "lotes 1-13"), (14, 17, "lotes 14-17")):
    col = {}
    for name, r in (("benchmark publicado (4 semanas)", res_pub[res_pub["model"] == "benchmark"]),
                    (f"benchmark ({cov_star} semanas, validación)", bench_fair[bench_fair["model"].str.contains("semanas")]),
                    ("benchmark + percentil (validación)", bench_fair[bench_fair["model"] == "benchmark + percentil (p validación)"])):
        col[name] = r[r["batch"].between(lo, hi)]["cost"].sum()
    for name, r in (("híbrido retardo 3, p 0,65 (10 semillas)", hy3[hy3["model"] == "sistema (retardo 3) (p validación)"]),
                    ("híbrido retardo 1, p 0,65 (10 semillas)", hy_res[hy_res["model"] == "sistema (retardo 1) (p validación)"])):
        t = r[r["batch"].between(lo, hi)].groupby("seed")["cost"].sum()
        col[name] = t.mean()
        col[name + " ±"] = t.std()
    cmp_b[lab] = col
display(pd.DataFrame(cmp_b).round(0))  # noqa: F821

# El benchmark es determinista: no se compara con el umbral de ruido entre semillas, sino semilla a semilla.
bench3 = {lab: v[f"benchmark ({cov_star} semanas, validación)"] for lab, v in cmp_b.items()}
seed_vs = {}
for name, r in (("híbrido retardo 3, p 0,65", hy3[hy3["model"] == "sistema (retardo 3) (p validación)"]),
                ("híbrido retardo 1, p 0,65", hy_res[hy_res["model"] == "sistema (retardo 1) (p validación)"])):
    row = {}
    for lo, hi, lab in ((1, 17, "lotes 1-17"), (1, 13, "lotes 1-13"), (14, 17, "lotes 14-17")):
        t = r[r["batch"].between(lo, hi)].groupby("seed")["cost"].sum()
        row[f"semillas por debajo del benchmark ({lab})"] = f"{int((t < bench3[lab]).sum())}/10"
    t = r.groupby("seed")["cost"].sum()
    row["diferencia media frente al benchmark (lotes 1-17)"] = f"{100 * (t.mean() / bench3['lotes 1-17'] - 1):+.2f} %"
    seed_vs[name] = row
pd.DataFrame(seed_vs).T

# %% [markdown]
# **Con las mismas oportunidades, el benchmark calibrado es ligeramente más barato que el mejor híbrido.**
# Eligiendo en la validación sus semanas de cobertura (3 en vez de 4), el benchmark baja de 57.870 € a
# **51.823 €**. El benchmark es determinista, así que la comparación se hace semilla a semilla: el mejor
# híbrido (retardo 3, percentil 0,65) cuesta 52.227 ± 198 € y **no baja de 51.823 € con ninguna de las 10
# semillas** (la mejor, 51.874 €). El benchmark calibrado es un **~0,8 %** más barato. Con retardo 1 el
# híbrido tampoco lo bate con ninguna semilla (52.543 ± 381 €, +1,4 %). Por periodos: en 2023 (lotes 1-13)
# el híbrido de retardo 3 va ~280 € por delante con las 10 semillas; en enero-abril de 2024 (lotes 14-17)
# el benchmark le saca ~680 € con las 10. El benchmark con percentil sobre su previsión (0,55) queda en
# 53.527 €, peor que con solo cambiar la cobertura.
#
# Bajar la cobertura de 4 a 3 semanas es la versión del benchmark de lo mismo que el percentil hace en
# el híbrido: pedir menos de lo que «toca» por un ratio crítico de una sola semana.

# %% [markdown]
# ### 9.1 La validación acierta en la dirección, pero subestima la magnitud
#
# ![Coste de validación frente al percentil](../docs/img/comparativa/e_validacion_percentil.png)
#
# Figura (e) de `experiments/figuras_comparativa.py`. **En la validación de 2022 la curva del híbrido es casi
# plana**: con retardo 3, de 10.612 € con 0,65 a 11.089 € con 0,833 (media de 10 semillas), unos **~480 € en 12
# semanas** (~460 € con retardo 1). **En los 17 lotes el mismo cambio vale ~8.600 €** (8.632 € con retardo 3 y
# 8.945 € con retardo 1, §10): unos 130 € por semana frente a 40 € por semana en la validación. La validación
# elige un percentil por debajo de 0,833, que es la dirección correcta, pero subestima la magnitud del efecto.
# Una explicación plausible, no comprobada aquí: octubre-diciembre es una subida de demanda, en la que el stock
# que sobra se vende pronto, y en los lotes pesan más las bajadas tras la temporada alta (enero-abril de 2024).

# %% [markdown]
# ## 10. Descomposición completa del híbrido: percentil, retardo y reentrenamiento
#
# Todo entrenado en Linux con 10 semillas; cada efecto se mide emparejando semillas (misma semilla en
# las dos variantes). Percentil de validación: 0,65 con los dos retardos.

# %%
hy_all = pd.concat([hy_res, hy3], ignore_index=True)
tot_h = hy_all.pivot_table(index="seed", columns="model", values="cost", aggfunc="sum")


def effect(a, b, data=tot_h):
    d = data[b] - data[a]
    return {"efecto medio (€)": d.mean(), "± (€)": d.std(), "mejora en % de semillas": (d < 0).mean()}


Sx = lambda lag, lab: f"sistema (retardo {lag}) (p {lab})"  # noqa: E731
Zx = lambda lag, lab: f"congelado (retardo {lag}) (p {lab})"  # noqa: E731
eff = {
    "percentil 0,833 → 0,65 (retardo 3)": effect(Sx(3, "0,83"), Sx(3, "validación")),
    "percentil 0,833 → 0,65 (retardo 1)": effect(Sx(1, "0,83"), Sx(1, "validación")),
    "retardo 3 → 1 (p 0,833)": effect(Sx(3, "0,83"), Sx(1, "0,83")),
    "retardo 3 → 1 (p 0,65)": effect(Sx(3, "validación"), Sx(1, "validación")),
    "reentrenamiento (retardo 3, p 0,65)": effect(Zx(3, "validación"), Sx(3, "validación")),
    "reentrenamiento (retardo 1, p 0,65)": effect(Zx(1, "validación"), Sx(1, "validación")),
}
display(rn(tot_h.agg(["mean", "std"]).T.round(0)))  # noqa: F821
pd.DataFrame(eff).T.round(2)

# %% [markdown]
# - **Percentil**: −8.600 a −8.900 €, con todas las semillas. Es, con diferencia, el efecto mayor.
# - **Retardo**: no aporta. Pasar de *t-3* a *t-1* cuesta +316 ± 455 € con el percentil de validación
#   (mejora solo en 3 de 10 semillas): ruido.
# - **Reentrenamiento**: −1.400 a −1.900 € con el percentil de validación, con todas las semillas. Con
#   0,833 el reentrenamiento parecía valer mucho más (−6.400 €), porque el congelado con 0,833 acumula
#   mucho stock y los reentrenos lo corrigen en parte.
# - **Entorno** (sección 3): entrenar en el Mac o en Linux movía el coste del sistema publicado unos
#   miles de euros con 0,833; con el percentil de validación todas las variantes se comprimen y la
#   desviación entre semillas baja (198-381 € frente a 609-1.103 €).

# %% [markdown]
# ## 11. Fase 2 · Modelos preentrenados zero-shot
#
# Chronos-2 (`amazon/chronos-2`, chronos-forecasting 3.0.0), TiRex (`NX-AI/TiRex`, tirex-ts 1.4.2) y
# TimesFM 2.5 (`google/timesfm-2.5-200m-pytorch`, paquete timesfm 3.0.2), en el Mac en CPU, un modelo por
# proceso (`experiments/phase2_runs.py`). Sin reentrenar: en cada semana de pedido reciben la demanda de
# cada serie hasta *t-1*, con las roturas como NaN (TimesFM las interpola él mismo). Dos ejecuciones del
# mismo modelo dan resultados idénticos (diferencia máxima 0 en los tres).
#
# Del cuantil por paso al de la suma de 3 semanas: (a) muestreo independiente por paso o (b) suma de
# cuantiles, elegido por calibración en la validación; percentil por coste de validación (con la misma
# regla de ampliación de la rejilla). TiRex y TimesFM solo dan los deciles 0,1-0,9; Chronos-2, 21 niveles.
#
# *TiRex: Built with technology from NXAI* (licencia NXAI Community; ver la sección final).

# %%
from experiments.zoo import pretrained as PT  # noqa: E402

P2 = ROOT / "experiments" / "cache" / "phase2"
pt_fc, pt_dec, pt_res = {}, {}, []
for name in ("chronos2", "tirex", "timesfm25", "chronos2_cov"):
    pt_fc[name] = pd.read_parquet(P2 / f"{name}.parquet")
    pt_dec[name] = PT.decisions(pt_fc[name], df, fe1)
    pt_res.append(PT.stream(name, pt_fc[name], pt_dec[name], df, fe1))
pt_res = pd.concat(pt_res, ignore_index=True)
secs = {n: f.groupby("week")["seconds"].first().mean() for n, f in pt_fc.items()}
pd.DataFrame({n: {**{f"cobertura ({m})": c for m, c in d["calibration"].items()}, "método": d["method"],
                  "percentil": d["p_star"], "s por semana (599 series)": secs[n]} for n, d in pt_dec.items()}).T

# %%
pd.DataFrame({n: d["validation"]["cost"] for n, d in pt_dec.items()}).round(0)

# %% [markdown]
# **Variante con covariables.** Se aplica solo al mejor modelo que las admite, elegido por coste de
# validación (no por los lotes). TiRex tiene el menor coste de validación (12.088 €) pero no admite
# covariables; de los que sí, Chronos-2 (12.261 €) y TimesFM 2.5 (12.270 €) empatan, y Chronos-2 las trata
# de forma nativa. `chronos2_cov` recibe el calendario (semana del año y festivos, conocidos también
# para *t*, *t+1* y *t+2*) y la jerarquía de producto y tienda (categóricas, constantes por serie).

# %%
def pt_table(lo=1, hi=17):
    r = pt_res[pt_res["batch"].between(lo, hi)]
    return r.groupby("model", sort=False).agg(coste=("cost", "sum"), almacenaje=("holding", "sum"),
                                              roturas=("shortage", "sum"), cobertura=("coverage", "mean"),
                                              S_y3=("s_over_y3", "mean"), wape=("wape", "mean"))


print("Lotes 1-17"); display(pt_table().round(3))  # noqa: F821
print("Lotes 14-17"); display(pt_table(14, 17).round(3))  # noqa: F821

# %%
tot_pt = pt_res.groupby("model")["cost"].sum()
ref_h = {lab: hy3[hy3["model"] == f"sistema (retardo 3) (p {lab})"].groupby("seed")["cost"].sum().mean()
         for lab in ("0,83", "validación")}
ref_z = {lab: hy3[hy3["model"] == f"congelado (retardo 3) (p {lab})"].groupby("seed")["cost"].sum().mean()
         for lab in ("0,83", "validación")}
pt_dec_tab = {}
for n in ("chronos2", "chronos2_cov", "tirex", "timesfm25"):
    c83, cst = tot_pt[f"{n} (p 0,83)"], tot_pt[f"{n} (p validación)"]
    pt_dec_tab[n] = {"p elegido": pt_dec[n]["p_star"], "coste con 0,833": c83, "coste con p elegido": cst,
                     "efecto del percentil": cst - c83,
                     "frente al congelado r3 (mismo p)": cst - ref_z["validación"],
                     "frente al sistema r3 (mismo p)": cst - ref_h["validación"],
                     "frente al congelado r3 con 0,833": c83 - ref_z["0,83"]}
rn(pd.DataFrame(pt_dec_tab).T.round(2))

# %% [markdown]
# **Lectura de la fase 2**
#
# - **Mejor previsión media, peores euros.** Los tres preentrenados tienen el mejor WAPE de toda la
#   comparativa (0,544-0,548, frente a 0,55-0,56 del híbrido), sin haber visto nunca VN2. Pero con su
#   percentil de validación cuestan 60.158 € (Chronos-2), 61.251 € (TimesFM 2.5) y 61.271 € (TiRex): unos
#   6.000-7.100 € más que el híbrido congelado de retardo 3 y 8.300-9.400 € más que el benchmark con 3
#   semanas de cobertura. La forma de la distribución de 3 semanas (lo que decide el pedido) les sale peor.
# - **¿Congelado o sistema?** Ni lo uno ni lo otro: con el mismo percentil quedan por detrás de los dos.
#   Con 0,833 (71.711-86.481 €) también cuestan más que el congelado de retardo 3 entrenado en Linux
#   (67.222 €). Como ya reciben el contexto actualizado cada semana, no hay variante de «actualizar solo
#   el contexto» que probar: ese es su uso normal.
# - **Las covariables ayudan, pero no bastan.** Chronos-2 con calendario y jerarquía baja a 57.761 €
#   (−2.400 € frente a sin covariables), al nivel del benchmark publicado y aún ~5.900 € por encima del
#   benchmark con 3 semanas. A cambio tarda 106 s por semana de pedido en CPU, frente a 6 s.
# - **Cómputo en CPU (599 series por semana de pedido)**: Chronos-2 6 s, TimesFM 2.5 40 s, TiRex 66 s
#   (rellena cada serie hasta 2.048 semanas y recorre los 64 parches de uno en uno); memoria máxima
#   1,8-2,1 GB por proceso. El híbrido entrena en ~5 s por versión y predice en milisegundos.
# - El mismo patrón que en la fase 1: con 0,833 todos se disparan y el percentil de validación (0,70-0,75)
#   les quita 10.000-26.000 €.

# %% [markdown]
# ## 12. Fase 3 · El híbrido con «semanas desde el pico de la temporada»
#
# Sobre el mejor híbrido (retardo 3), una variable más (`experiments/zoo/peak.py`), sin tocar `src/retail`.
# **Definición exacta**, para la fila de la serie *s* en la semana de pedido *t*:
#
# 1. *D_g(w)*: demanda semanal del grupo *g* = DepartmentGroup de *s* (el nivel de Prophet), corregida de
#    roturas como `data.aggregate_demand` (venta media de las series con stock × series activas).
# 2. *M_g(w)*: media de *D_g* en *w-2*, *w-1* y *w* (hacia atrás; no mira el futuro).
# 3. `weeks_since_peak(s, t)` = (*t-1*) − argmax{ *M_g(w)* : *t-26* ≤ *w* ≤ *t-1* }, en semanas (0-25);
#    con empate, el máximo más reciente.
#
# Solo usa datos hasta *t-1* (lo que se sabe al pedir según VN2); las demás variables del híbrido siguen
# acabando en *t-3*. `tests/test_zoo_protocol.py` comprueba que cambiar la demanda de *t* en adelante no
# la cambia. Mismo protocolo: producción simulada con las reglas de `pipeline.py` (cada variante decide
# sus reentrenamientos y promociones), percentil elegido solo en la validación de 2022, 10 semillas, todo
# en la imagen de Airflow.
#
# **Nota de honestidad.** Esta variable se probó *después* de ver los malos resultados del híbrido en
# enero-abril de 2024 (secciones 6, 8 y 9): es una hipótesis planteada a posteriori. Por eso su resultado
# se juzga solo con el protocolo completo, sin ajustar nada a la vista de los lotes.

# %%
from experiments.zoo import peak  # noqa: E402

tab_peak = peak.group_weeks_since_peak(df)
tab_peak[tab_peak["week"].between("2023-11-27", "2024-03-25")].pivot(
    index="week", columns="DepartmentGroup", values=peak.NAME).T.astype("Int64")

# %%
fe3p = peak.add_feature(lagged.build_features(df, 3), df)
hvp = F.hybrid_validation(pd.read_parquet(P1 / f"hibrido_val_lag3pico_{ENV}.parquet"), df, fe3p)
hvp_mean = hvp.groupby("p")[["cost", "coverage", "s_over_y3", "W"]].mean()
p_pico = V.choose_percentile(hvp_mean["cost"])
hv3 = pd.read_csv(P1 / "hibrido_val_costes_lag3.csv").groupby("p")["cost"].mean()
print("Percentil elegido en validación (con pico):", round(p_pico, 2),
      "· por semilla:", hvp.loc[hvp.groupby("seed")["cost"].idxmin()].set_index("seed")["p"].round(2).to_dict())
pd.DataFrame({"sin pico (retardo 3)": hv3, "con pico": hvp_mean["cost"]}).round(0)

# %%
prod_pico = pd.concat([pd.read_csv(f) for f in sorted(PROD.glob(f"lag3pico_s*_{ENV}_costes.csv"))], ignore_index=True)
ev_pico = pd.concat([pd.read_csv(f) for f in sorted(PROD.glob(f"lag3pico_s*_{ENV}_eventos.csv"))], ignore_index=True)
ev3 = pd.concat([pd.read_csv(f) for f in sorted(PROD.glob(f"lag3_s*_{ENV}_eventos.csv"))], ignore_index=True)
lv_pico = pd.read_parquet(P1 / f"hibrido_lotes_lag3pico_p{p_pico:.2f}_{ENV}.parquet")
hyp = F.hybrid_stream(lv_pico, df, fe3p, "validación", p_pico, lag=3)
hyp["model"] = hyp["model"].str.replace("(retardo 3)", "(retardo 3, pico)", regex=False)
prod_pico["model"] = prod_pico["model"].str.replace("(retardo 3, pico)", "(retardo 3, pico) (p 0,83)", regex=False)
fase3 = pd.concat([hy3, prod_pico, hyp], ignore_index=True)
tot3 = fase3.pivot_table(index="seed", columns="model", values="cost", aggfunc="sum")
print("Promociones por semilla · sin pico:", ev3[ev3["event"] == "promoted"].groupby("seed").size().mean(),
      "· con pico:", ev_pico[ev_pico["event"] == "promoted"].groupby("seed").size().mean())
rn(tot3.agg(["mean", "std", "min", "max"]).T.round(0))

# %%
B3 = {lab: v for lab, v in bench3.items()}
rows3 = {}
for lo, hi, lab in ((1, 17, "lotes 1-17"), (1, 13, "lotes 1-13"), (14, 17, "lotes 14-17")):
    t = fase3[fase3["batch"].between(lo, hi)].pivot_table(index="seed", columns="model", values="cost", aggfunc="sum")
    a, b = t["sistema (retardo 3) (p validación)"], t["sistema (retardo 3, pico) (p validación)"]
    pub = res_pub[(res_pub["model"] == "sistema") & res_pub["batch"].between(lo, hi)]["cost"].sum()
    rows3[lab] = {"sin pico (media)": a.mean(), "con pico (media)": b.mean(), "con pico ±": b.std(),
                  "efecto del pico, misma semilla (€)": (b - a).mean(), "± (€)": (b - a).std(),
                  "pico mejora en": f"{int((b < a).sum())}/10",
                  "benchmark 3 semanas": B3[lab], "con pico por debajo del benchmark": f"{int((b < B3[lab]).sum())}/10",
                  "sistema publicado": pub}
rn(pd.DataFrame(rows3).T)

# %% [markdown]
# **Resultado (protocolo): la variable empeora el coste.**
#
# - El híbrido con «semanas desde el pico» elige en la validación el percentil 0,70 (sin la variable,
#   0,65; las dos curvas son casi planas entre 0,65 y 0,70) y cuesta **53.283 ± 415 €**, frente a
#   52.227 ± 198 € sin la variable: **+1.056 € con la misma semilla, peor en 10 de 10**. No baja del
#   benchmark de 3 semanas (51.823 €) con ninguna semilla.
# - **Enero-abril de 2024 (lotes 14-17)** también empeora: 11.518 € frente a 10.865 € (+653 €, peor en
#   10 de 10), y la distancia al benchmark (10.184 €) crece en vez de cerrarse. Sube el stock (S/y3 1,29
#   frente a 1,20).

# %% [markdown]
# ### 12.1 Diagnóstico (no elegible): la variable con el mismo percentil
#
# **No es un resultado de la comparativa ni cambia ninguna decisión.** Solo sirve para entender el de
# arriba: con el protocolo, la variante con pico elige 0,70 y la de sin pico 0,65, así que la diferencia
# mezcla la variable y el percentil. Aquí las dos con el mismo percentil: 0,833 (producción simulada) y
# 0,65.

# %%
p65 = pd.read_csv(P1 / "hibrido_lotes_costes_lag3pico_p065.csv")
prod3 = pd.concat([pd.read_csv(f) for f in sorted(PROD.glob(f"lag3_s*_{ENV}_costes.csv"))], ignore_index=True)
prod_pico_raw = pd.concat([pd.read_csv(f) for f in sorted(PROD.glob(f"lag3pico_s*_{ENV}_costes.csv"))], ignore_index=True)
diag3 = {}
for lab, a, b in (("p 0,833", prod3[prod3["model"] == "sistema (retardo 3)"],
                   prod_pico_raw[prod_pico_raw["model"] == "sistema (retardo 3, pico)"]),
                  ("p 0,65", hy3[hy3["model"] == "sistema (retardo 3) (p validación)"],
                   p65[p65["model"] == "sistema (retardo 3) (p 0,65)"])):
    for lo, hi, per in ((1, 17, "lotes 1-17"), (14, 17, "lotes 14-17")):
        x = a[a["batch"].between(lo, hi)].groupby("seed")["cost"].sum()
        y = b[b["batch"].between(lo, hi)].groupby("seed")["cost"].sum()
        d = y - x
        diag3[(lab, per)] = {"efecto del pico (€)": d.mean(), "± (€)": d.std(), "mejora en": f"{int((d < 0).sum())}/10"}
pd.DataFrame(diag3).T.round(1)

# %% [markdown]
# Con el mismo percentil, la variable ahorra ~600 € con 0,833 (con las 10 semillas) y ~135 € con 0,65
# (8 de 10, dentro del ruido); en enero-abril, ~150 €. Es un efecto pequeño, menor que lo que cuesta el
# cambio de percentil que la propia validación elige para esta variante, y ni en el mejor caso se acerca a
# los ~680 € que el benchmark saca al híbrido en enero-abril. El exceso de enero ya lo resolvía casi todo
# el percentil (sección 8); lo que queda frente al benchmark de 3 semanas no lo explica la distancia al
# pico de la temporada.

# %% [markdown]
# ## 13. Fase 4 · Kumo Forecast (NVIDIA), añadido al final
#
# Kumo Forecast (antes NV-Tesseract) se añadió **al final** de la comparativa, después de los modelos
# preentrenados: encoder MOMENT-1-large congelado y cabeza de previsión entrenada con VN2, en dos
# variantes (cabeza entrenada una vez con datos anteriores al primer lote, como el congelado; y
# reentrenada al empezar cada lote, como el sistema). Mismo protocolo: contexto hasta *t-1*, roturas con
# máscara (no como ceros), y percentil por residuos y validación como los clásicos, porque Kumo solo da
# previsiones puntuales. Se ejecuta en un PC con GPU (RTX 5060): `experiments/zoo/kumo.py`,
# `experiments/kumo_runs.py` y `experiments/kumo_instalacion.md`. Las previsiones están en
# `experiments/cache/phase4/`; aquí solo se aplican las decisiones de validación y se evalúan los lotes.
#
# Ventanas sin ningún parche de 8 semanas completo: regla a priori `--incluir-sin-parche` (ventana a
# ventana; todas dieron previsión finita, así que ninguna se excluyó ni pasó al respaldo).
#
# **Entorno** (desde los `kumo_<paso>_entorno.json`, iguales en los cinco pasos salvo la fecha):

# %%
import json  # noqa: E402

P4 = ROOT / "experiments" / "cache" / "phase4"
envs = {p: json.loads((P4 / f"kumo_{p}_entorno.json").read_text())
        for p in ("prueba", "parches", "comprobar", "congelado", "sistema")}
keys = ["kumo_commit", "kumo_cambios_sin_confirmar", "repo_commit", "python", "torch", "cuda", "cudnn",
        "driver", "gpu", "capacidad"]
assert all({k: e[k] for k in keys} == {k: envs["sistema"][k] for k in keys} for e in envs.values())
pd.Series({k: envs["sistema"][k] for k in keys}, dtype=object).to_frame("entorno de Kumo")

# %% [markdown]
# ### 13.1 Comprobaciones antes del análisis
#
# - **Respaldo del benchmark.** Las filas con `fuente = benchmark` tienen que llevar exactamente la
#   previsión del benchmark (`benchmark_fair.forecasts`), sin truncar. En `kumo.py` (la línea que copia
#   el respaldo en `forecast_table`) pandas avisa al asignar valores float64 en columnas float32: el aviso
#   es por el tipo, no trunca a enteros (pandas pasa la columna a float64 si hace falta).
# - **Pérdidas de entrenamiento** de cada cabeza (MSE enmascarado por época, 3 épocas).

# %%
from experiments.zoo.benchmark_fair import forecasts as bench_forecasts  # noqa: E402

kumo_fc = {v: pd.read_parquet(P4 / f"kumo_{v}.parquet") for v in ("congelado", "sistema")}
fb_check = {}
for v, fc in kumo_fc.items():
    b = fc[fc["fuente"] == "benchmark"]
    ref = bench_forecasts(fe1, sorted(b["week"].unique()))
    m = b.merge(ref, on=["Store", "Product", "week"], how="left", suffixes=("", "_bench"))
    assert m["f1_bench"].notna().all()
    diff = np.abs(m[["f1", "f2", "f3"]].to_numpy(float) - m[["f1_bench", "f2_bench", "f3_bench"]].to_numpy(float))
    fb_check[KUMO_NAMES[v]] = {"filas con respaldo": len(b), "de 2022": int((b["week"] < C.STREAM_START).sum()),
                   "de los lotes": int((b["week"] >= C.STREAM_START).sum()), "máx. |Δ| frente al benchmark": diff.max(),
                   "previsión del benchmark en esas filas": sorted(set(np.unique(m[["f1_bench", "f2_bench", "f3_bench"]])))}
    assert diff.max() == 0
display(pd.DataFrame(fb_check).T)  # noqa: F821
resp = pd.concat([pd.read_csv(P4 / f"kumo_{v}_respaldo.csv") for v in ("congelado", "sistema")])
display(resp[resp["con el benchmark como respaldo"] > 0].assign(variant=lambda d: d["variant"].map(KUMO_NAMES)))  # noqa: F821
trn = pd.concat([pd.read_csv(P4 / f"kumo_{v}_entrenamientos.csv") for v in ("congelado", "sistema")], ignore_index=True)
mse = pd.DataFrame(trn["train_mse"].map(json.loads).tolist(), columns=["época 1", "época 2", "época 3"])
mse.index = trn["variant"].map(KUMO_NAMES) + " · " + trn["head"]
mse["caída época 2→3"] = 1 - mse["época 3"] / mse["época 2"]
mse["pasos (OneCycleLR)"] = (3 * ((trn["n"] + 255) // 256)).to_numpy()
assert (mse["época 1"] > mse["época 2"]).all() and (mse["época 2"] > mse["época 3"]).all()
mse.round(3)

# %% [markdown]
# - **Respaldo**: 72 filas en cada variante, **70 de 2022 y 2 de los lotes** (lote 1), todas sin ningún
#   dato en el contexto (la primera semana de venta de la serie, máscara entera a 0). Llevan exactamente la
#   previsión del benchmark (diferencia máxima 0), que en esas filas es 0: es la misma situación sin datos
#   que en los demás modelos, que tampoco tienen historia de la que prever. Ninguna fila pasó al respaldo
#   por previsión no finita.
# - **Tasa de aprendizaje**: el aviso de `sched.step()` (en `KumoHead.fit`) es el de PyTorch cuando el
#   planificador avanza antes que el optimizador: con precisión mixta, `GradScaler` se salta el primer
#   paso (o los primeros) si el gradiente escalado desborda. El planificador avanza una vez por lote de
#   entrenamiento pase lo que pase, así que **la tasa no se desplaza**: cada lote usa la tasa que le
#   corresponde en el OneCycleLR; solo se pierde la actualización de los pasos saltados, al principio,
#   con la tasa más baja (máx/25), de 216-927 pasos por entrenamiento. No se ha cambiado el código.
# - **Pérdidas**: bajan en las tres épocas en los 20 entrenamientos (18 cabezas distintas: la de
#   validación y la del lote 1 se entrenan en las dos variantes). **La cabeza no convergió del todo** en
#   las 3 épocas fijadas a priori (`KumoConfig.epochs`): la pérdida todavía baja entre un 5 y un 8 % en la
#   última. El resultado vale para esta configuración, no para Kumo en general. No se ajusta a la vista
#   de los resultados; la parada temprana con la validación de 2022 queda como trabajo futuro.
# - **Determinismo**: Kumo es determinista (semilla fija, `torch.use_deterministic_algorithms`), así que
#   no hay semillas que promediar: una ejecución por variante. Las dos variantes entrenan la misma cabeza
#   de validación y la misma cabeza del lote 1 con pérdidas idénticas; las previsiones de 2022 coinciden
#   exactamente y las del lote 1 hasta 2·10⁻⁵ unidades (el tamaño del lote de inferencia en la GPU cambia
#   entre variantes).

# %% [markdown]
# ### 13.2 Percentil elegido en la validación de 2022
#
# El mismo protocolo que los clásicos y los preentrenados (`phase1.classical_decisions`, con la regla de
# ampliación de la rejilla): método de agregación por calibración y percentil por coste de validación,
# sin mirar los 17 lotes. Las dos variantes comparten la cabeza de validación (entrenada antes del
# 28-03-2022), así que la decisión es la misma.

# %%
kumo_a = {v: K.attach(fc, fe1) for v, fc in kumo_fc.items()}
kumo_dec = {v: F.classical_decisions(a, df, fe1, extend=True) for v, a in kumo_a.items()}
display(rn(pd.DataFrame({f"kumo {v}": {**{f"cobertura ({m})": round(c, 3) for m, c in d["calibration"].items()},  # noqa: F821
                                    "método": d["method"], "percentil": d["p_star"]}
                      for v, d in kumo_dec.items()}).T))
rn(pd.DataFrame({f"kumo {v}": d["validation"]["cost"] for v, d in kumo_dec.items()}).round(0))

# %% [markdown]
# ### 13.3 Resultados en los 17 lotes

# %%
kumo_res = pd.concat([F.classical_stream(f"kumo {v}", kumo_a[v], kumo_dec[v], df, fe1) for v in kumo_a],
                     ignore_index=True)
bench_cal = bench_fair[bench_fair["model"].str.contains("semanas")].set_index("batch")["cost"]
best_h = hy3[hy3["model"] == "sistema (retardo 3) (p validación)"].groupby("batch")["cost"].mean()
by_batch = pd.DataFrame({"benchmark 3 semanas": bench_cal, "mejor híbrido (r3, p 0,65, media)": best_h})
for v in kumo_a:
    k = kumo_res[kumo_res["model"] == f"kumo {v} (p validación)"].set_index("batch")["cost"]
    by_batch[f"kumo {v}"] = k
    by_batch[f"kumo {v} − benchmark"] = k - bench_cal
for lo, hi, lab in ((1, 13, "lotes 1-13 (2023)"), (14, 17, "lotes 14-17 (ene-abr 2024)"), (1, 17, "lotes 1-17")):
    by_batch.loc[lab] = by_batch.loc[lo:hi].sum()
rn(by_batch.round(1))

# %%
kumo_sum = {}
for v in kumo_a:
    r = kumo_res[kumo_res["model"] == f"kumo {v} (p validación)"]
    row = {"percentil": kumo_dec[v]["p_star"], "WAPE": r["wape"].mean()}
    for lo, hi, lab in ((1, 17, "lotes 1-17"), (1, 13, "lotes 1-13"), (14, 17, "lotes 14-17")):
        c = r[r["batch"].between(lo, hi)]["cost"].sum()
        row[f"coste {lab}"] = c
        row[f"frente al benchmark 3 semanas ({lab})"] = c - bench3[lab]
        row[f"frente al mejor híbrido ({lab})"] = c - best_h.loc[lo:hi].sum()
    row["lotes por debajo del benchmark"] = f"{int((r.set_index('batch')['cost'] < bench_cal).sum())}/17"
    kumo_sum[f"kumo {v}"] = row
rn(pd.DataFrame(kumo_sum).round(3))

# %% [markdown]
# ### 13.4 Tabla comparativa con todos los modelos
#
# El formato de la sección 8 (`table`), con todos los modelos de las fases 1-4: clásicos, híbrido de
# retardo 1 y 3, benchmark con las mismas oportunidades, preentrenados, híbrido con pico y Kumo, con
# 0,833 y con el percentil de validación de cada uno. Las filas con semillas son la media de 10 (con su
# desviación de coste y de WAPE); las deterministas (clásicos, benchmarks, preentrenados y Kumo), una
# ejecución. Se añade la diferencia frente al benchmark de 3 semanas.

# %% [markdown]
# **WAPE del híbrido.** Las tablas de costes del híbrido con el percentil de validación no guardan el
# WAPE, pero sí están las previsiones medias de cada semilla (`production/<variante>_s<semilla>_niveles.parquet`,
# columnas `mean` y `mean_frozen`). El percentil solo cambia el cuantílico: las versiones, las promociones y
# el modelo de la media son los de la ejecución de producción de la misma semilla (secciones 6 y 8), así que el
# WAPE de una variante es el mismo con 0,833 y con el percentil de validación. Se calcula por lote, como en
# `harness.evaluate`, y se comprueba frente al WAPE de las tablas de producción.

# %%
from experiments.zoo.harness import batch_of_week  # noqa: E402

wape_rows = []
for tag, lab in (("lag1", "retardo 1"), ("lag3", "retardo 3"), ("lag3pico", "retardo 3, pico")):
    for f in sorted(PROD.glob(f"{tag}_s*_{ENV}_niveles.parquet")):
        seed = int(f.name.split("_s")[1].split("_")[0])
        niv = pd.read_parquet(f)
        r = fe1.loc[niv.index, ["week", "demand_obs"]].assign(batch=lambda d: d["week"].map(batch_of_week()))
        for base, col in ((f"sistema ({lab})", "mean"), (f"congelado ({lab})", "mean_frozen")):
            for b, g in r.assign(m=niv[col]).groupby("batch"):
                wape_rows.append({"base": base, "seed": seed, "batch": b, "wape": wape(g["demand_obs"], g["m"])})
hy_wape = pd.DataFrame(wape_rows)
chk_w = pd.concat([pd.read_csv(f) for f in PROD.glob(f"lag*_s*_{ENV}_costes.csv")]).merge(
    hy_wape, left_on=["model", "seed", "batch"], right_on=["base", "seed", "batch"], suffixes=("_prod", ""))
assert len(chk_w) == len(hy_wape) and np.allclose(chk_w["wape_prod"], chk_w["wape"])
print(f"WAPE del híbrido: {hy_wape.groupby(['base', 'seed']).ngroups} ejecuciones (variante × semilla), "
      f"iguales a las tablas de producción (máx. |Δ| = {(chk_w['wape_prod'] - chk_w['wape']).abs().max():.1e})")
rn(hy_wape.groupby(["base", "seed"])["wape"].mean().groupby("base").agg(["mean", "std"]).round(4))


# %%
def table_all(lo=1, hi=17):
    agg = dict(coste=("cost", "sum"), almacenaje=("holding", "sum"), roturas=("shortage", "sum"),
               cobertura=("coverage", "mean"), S_y3=("s_over_y3", "mean"), wape=("wape", "mean"))
    det = pd.concat([cl_res, bench_fair, pt_res, kumo_res], ignore_index=True)
    det = det[det["batch"].between(lo, hi)]
    t = det.groupby("model", sort=False).agg(**agg)
    t["± (semillas)"] = np.nan
    seeded = pd.concat([hy_res, hy3, fase3[fase3["model"].str.contains("pico")]], ignore_index=True)
    rh = seeded[seeded["batch"].between(lo, hi)]
    g = rh.groupby(["model", "seed"]).agg(**agg)
    w = hy_wape[hy_wape["batch"].between(lo, hi)].groupby(["base", "seed"])["wape"].mean()
    g["wape"] = [w[(m.split(" (p ")[0], s)] for m, s in g.index]   # misma media que el resto de filas
    h = g.groupby("model").mean()
    h["± (semillas)"] = g.groupby("model")["coste"].std()
    h["± wape (semillas)"] = g.groupby("model")["wape"].std()
    ref = pd.concat([res_pub, res_b3])
    ref = ref[ref["batch"].between(lo, hi)].groupby("model").agg(**agg)
    ref.index = [f"{m} (publicado)" if m in ("sistema", "congelado") else m for m in ref.index]
    out = pd.concat([h, t, ref]).sort_values("coste")
    out = out[["coste", "almacenaje", "roturas", "cobertura", "S_y3", "wape", "± wape (semillas)", "± (semillas)"]]
    out["frente al benchmark"] = out["coste"] - ref.loc["benchmark", "coste"]
    out["frente al benchmark 3 semanas"] = out["coste"] - bench_cal.loc[lo:hi].sum()
    return out


print("Lotes 1-17")
display(rn(table_all().round(3)))  # noqa: F821

# %%
print("Lotes 14-17 (enero-abril de 2024)")
display(rn(table_all(14, 17).round(3)))  # noqa: F821
print("Lotes 1-13")
display(rn(table_all(1, 13).round(3)))  # noqa: F821

# %% [markdown]
# **Lectura de la fase 4**
#
# - **Decisión de validación**: método (b) (cobertura 0,757 con 0,833) y percentil **0,75** en las dos
#   variantes (la misma cabeza de validación).
# - **Coste en los 17 lotes**: Kumo (cabeza fija) **65.617,6 €** (WAPE 0,624) y Kumo (cabeza
#   reentrenada por lote) **67.211,6 €** (WAPE 0,610). Frente al benchmark de 3 semanas (51.823 €): **+13.794,6 €** (+26,6 %) y **+15.388,6 €**
#   (+29,7 %); frente al mejor híbrido (reentreno por lote, retardo 3, p 0,65, 52.227 € de media):
#   +13.390 € y +14.984 €.
#   Solo bajan del benchmark en 1 de los 17 lotes (el 5).
# - **Por periodos**: en 2023 (lotes 1-13), +8.739,8 € (cabeza fija) y +8.338,8 € (cabeza reentrenada)
#   frente al benchmark; en enero-abril de 2024 (lotes 14-17), +5.054,8 € y +7.049,8 €.
# - **Por qué**: sobra stock. Con 0,75 el nivel objetivo es ~1,6 veces la demanda real de 3 semanas y cubre
#   el 81-82 % de las filas (el híbrido con 0,65: 1,13 y 68 %); el almacenaje es más del doble que el del
#   benchmark de 3 semanas. La previsión media tampoco es buena: WAPE 0,61-0,62, peor que el híbrido
#   (0,551-0,578 según la variante, ± 0,001-0,003 entre semillas) y los preentrenados (0,544-0,548), y al
#   nivel de los clásicos.
# - **Reentrenar la cabeza no ayuda**: la cabeza reentrenada por lote cuesta 1.594 € más que la fija
#   (−401 € en 2023 y +1.995 € en enero-abril). Es una sola ejecución por variante (determinista), sin una medida de ruido
#   como la de las semillas del híbrido.
# - **Posición**: con su percentil de validación, Kumo queda por detrás del benchmark, de todos los
#   híbridos, de los preentrenados zero-shot y de Croston SBA y TSB; solo ETS cuesta más. Con la
#   salvedad de la convergencia: es el resultado de esta configuración (3 épocas, sin parada temprana).

# %%
rn(res_pub).to_csv(ROOT / "experiments" / "cache" / "fase0_publicadas.csv", index=False)
rn(res_mac).to_csv(ROOT / "experiments" / "cache" / "fase0_mac.csv", index=False)
rn(res_b3).to_csv(ROOT / "experiments" / "cache" / "benchmark_t3.csv", index=False)
