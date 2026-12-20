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
# | **Modelos de series (fases 1-2)** | *k-3* | contexto hasta *k-3*, horizontes 3, 4 y 5 | — (zero-shot) o el propio contexto | — |
#
# **Conclusión: el sistema está limitado por diseño.** Las reglas permiten usar las ventas hasta *k-1*,
# pero todas las variables por fila del híbrido (retardos, medias móviles, cuota de roturas) acaban en
# *k-3*: cada nivel objetivo se calcula con dos semanas de ventas menos de las disponibles. El comentario
# de `features.py` («al pedir en la semana t solo se conocen las ventas hasta t-1 y el pedido tiene que
# cubrir hasta t+2») aplica el retardo de 3 respecto a la primera semana cubierta (*t*), cuando bastaba
# con 1. Solo los parámetros del champion (reentrenados al cerrar cada lote) llegan a veces a *k-1*.
#
# **Regla para los modelos de series.** Contexto hasta *k-3* y horizontes 3, 4 y 5: la misma información
# por fila que el híbrido, nunca más. Una variante con todo hasta *k-1* (lo que permite VN2) queda como
# extra.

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
print("contexto acaba en", P.context_end(k).date(), "→ prevé", [w.date() for w in P.target_weeks(k)],
      "= horizontes", P.HORIZONS)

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

# %%
res_pub.to_csv(ROOT / "experiments" / "cache" / "fase0_publicadas.csv", index=False)
res_mac.to_csv(ROOT / "experiments" / "cache" / "fase0_mac.csv", index=False)
res_b3.to_csv(ROOT / "experiments" / "cache" / "benchmark_t3.csv", index=False)
