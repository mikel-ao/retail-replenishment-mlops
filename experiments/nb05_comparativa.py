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
# ## 1. Qué se sabe al pedir y qué tiene que prever cada modelo
#
# **Cuándo se usa cada nivel objetivo.** En `policy.simulate`, en la semana *t* el stock al empezar es lo
# que quedó en *t-1* más lo que llega (pedido de *t-2*). Se pide `máx(0, S_t − stock − en tránsito)` y ese
# pedido llega al empezar *t+2*. El siguiente pedido llega en *t+3*, así que lo que hay tras pedir tiene
# que cubrir la demanda de *t*, *t+1* y *t+2*. Por eso `S_t` es el percentil 0,83 de
# `y3_t = d_t + d_{t+1} + d_{t+2}` (`features.build_features`), y el nivel de la fila *t* se usa en la
# semana *t* de la simulación.
#
# **Qué se sabe.** Al pedir en *t* ya se conocen las ventas hasta *t-1* (el pedido se calcula con el stock
# del final de *t-1*). El híbrido es más conservador: todas sus variables por fila tienen un retardo ≥ 3
# (`MIN_LAG`), así que solo usan ventas hasta *t-3*.
#
# **Matiz que confirma la celda siguiente.** Los *parámetros* del híbrido sí se ajustan con algo más:
# cada champion entrena Prophet y los dos XGBoost con todo lo anterior al inicio de su lote. Para la
# primera semana de un lote eso es hasta *t-1*; para la última, hasta *t-4*. Es información legítima
# (anterior al pedido), pero es más que *t-3*.
#
# **Regla para los modelos de series.** Contexto hasta *t-3* incluido y horizontes 3, 4 y 5. Nunca ven
# una semana más reciente que las variables del híbrido, y en las primeras semanas de cada lote ven algo
# menos que los parámetros del champion: la comparación les es, si acaso, ligeramente desfavorable.
# El benchmark de VN2 publicado usa la media móvil hasta *t-1* (ve 2 semanas más que nadie); se mantiene
# así porque es la política publicada.

# %%
# (a) Las variables de la fila t usan como mucho t-3
s = fe[(fe["Store"] == fe["Store"].iloc[0]) & (fe["Product"] == fe["Product"].iloc[0])].set_index("week")
t = pd.Timestamp("2023-06-05")
assert s.loc[t, "lag_3"] == s.loc[t - pd.Timedelta(weeks=3), "demand_obs"]
assert np.isclose(s.loc[t, "ma_4"], s.loc[t - pd.Timedelta(weeks=6): t - pd.Timedelta(weeks=3), "demand_obs"].mean())
# (b) y3 de la fila t = demanda de t, t+1 y t+2
assert s.loc[t, "y3"] == s.loc[t: t + pd.Timedelta(weeks=2), "demand_obs"].sum()
# (c) Horizontes de los modelos de series
print("contexto acaba en", P.context_end(t).date(), "→ prevé", [w.date() for w in P.target_weeks(t)],
      "= horizontes", P.HORIZONS)

# (d) Hasta dónde llegan los datos con los que se entrena cada champion
prom = hr.promotions()
batch_start = {b.number: b.start for b in hr.pipeline.batches()}
rows = []
for b, v in hr.champion_of_batch().items():
    cutoff = prom.set_index("version").loc[v, "cutoff"]
    first = batch_start[b]
    rows.append({"lote": b, "versión": v, "último dato de entrenamiento": (cutoff - pd.Timedelta(weeks=1)).date(),
                 "1.ª semana del lote (t)": first.date(),
                 "semanas antes de t": int((first - cutoff) / pd.Timedelta(weeks=1)) + 1})
pd.DataFrame(rows).set_index("lote").T

# %% [markdown]
# Con el sistema, los lotes que justo siguen a una promoción entrenan hasta *t-1* (1 semana antes de
# la primera semana del lote). Con el congelado, todo acaba el 26-12-2022.
#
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
print("¿Reproduce al céntimo?", cmp.attrs["ok"], {k: round(v, 6) for k, v in cmp.attrs["max_abs_diff"].items()})
cmp.xs("dif", axis=1, level=1).round(2).T

# %%
harness.summary(res_pub).round(3)

# %% [markdown]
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
# Al reentrenar las versiones 2-10 en el Mac con el mismo código y los mismos cortes, los costes del
# sistema no cuadran, aunque la versión 1 sí. La causa es la versión de XGBoost:
#
# - Los componentes de Prophet de la v2 reentrenada son idénticos a los registrados.
# - Cambiar el número de hilos de XGBoost no cambia nada.
# - Reentrenada dentro de la imagen de Airflow (la que entrenó v2-v10: xgboost 3.2.0, prophet 1.6.0),
#   la v2 da los mismos niveles que la registrada (diferencia máxima 1e-5 unidades). En el Mac, con
#   xgboost 3.4.2, salen otros árboles.

# %%
res_mac = pd.concat([harness.evaluate(harness.forecast_target_levels(m, fe, weeks), df, fe)
                     for m in hr.all_published(df, source="retrain")[:2]], ignore_index=True)
res_mac["model"] += " (reentrenado en el Mac)"
env = harness.summary(pd.concat([res_pub, res_mac]))[["cost", "holding", "shortage", "coverage", "wape"]]
env.round(3)

# %% [markdown]
# Mismo código, mismos datos y mismas decisiones de promoción: solo con otra versión de XGBoost, el
# sistema pasa de 59.453 € a unos 56.975 € y quedaría por debajo del benchmark. La diferencia
# (~2.500 €, un 4 %) es mayor que la distancia entre el sistema y el benchmark (1.583 €).
#
# Consecuencias para la comparativa:
#
# 1. Las tres políticas de referencia son las **publicadas** (modelos registrados).
# 2. Las diferencias de pocos cientos o miles de euros entre modelos hay que leerlas con cuidado: el
#    propio sistema se mueve ~2.500 € por un detalle de entorno.
# 3. La variante de la fase 3 (híbrido con «semanas desde el pico») se compara contra el sistema
#    reentrenado **en el mismo entorno** que ella, no contra la cifra publicada.

# %%
res_pub.to_csv(ROOT / "experiments" / "cache" / "fase0_publicadas.csv", index=False)
res_mac.to_csv(ROOT / "experiments" / "cache" / "fase0_mac.csv", index=False)
