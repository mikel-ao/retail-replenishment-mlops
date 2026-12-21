# ML tabular reentrenado frente a modelos fundacionales en la reposición de stock (VN2)

Comparación, medida en euros, de un modelo de **ML tabular reentrenado por lote** (Prophet + XGBoost) frente a
**modelos fundacionales de series temporales preentrenados** (Chronos-2 de Amazon, TimesFM de Google, TiRex de
NXAI y Kumo de NVIDIA), con métodos estadísticos clásicos y la regla del benchmark de VN2 como referencias,
dentro de un sistema MLOps completo de reposición semanal (599 series).

> Práctica del curso de Data Engineering (Laner, 2026). Datos: [VN2 Inventory Planning Challenge](https://doi.org/10.5281/zenodo.23265416), de Nicolas Vandeput (SupChains) (CC BY 4.0).

**El problema de negocio.** Cada lunes, cada tienda decide cuánto pedir de cada producto. El pedido llega dos
semanas después. Si se pide de menos, se pierden ventas (1 € por unidad); si se pide de más, el stock sobrante
cuesta 0,20 € por unidad y semana. El sistema propone cada pedido y vigila que el modelo que lo calcula no se
degrade con el tiempo.

## Resultados clave

**¿ML tabular reentrenado o modelos fundacionales?** Con el mismo simulador, la misma información y los mismos
17 lotes de 4 semanas (enero de 2023 a abril de 2024):

- **La política de pedidos pesa más que cualquier modelo.** Elegir en la validación de 2022 el percentil del
  nivel objetivo (0,65 en lugar del ratio crítico 0,833) ahorra unos **8.600 €** al modelo tabular, más que
  cualquier cambio de modelo.
- **Con la política calibrada, el ML tabular supera a los fundacionales**: 52.227 ± 198 € (10 semillas) frente
  a 57.761–61.271 € de los zero-shot (**5.500–9.000 €** más) y 65.618–67.212 € de Kumo.
- **Pero la regla calibrada gana a ambos**: el benchmark de VN2 con sus semanas de cobertura elegidas en la
  validación cuesta 51.823 €, **~0,8 % menos** que el ML tabular (media de las semillas) y entre un 11 y un
  30 % menos que los fundacionales.
- **El mejor WAPE no da el menor coste**: los fundacionales zero-shot tienen la mejor previsión media (WAPE
  0,544–0,548 frente a 0,563), pero cuestan más; el coste lo decide el cuantil de la demanda de 3 semanas.
- **Producción pasa de 59.453 € a 52.409 €** al usar el percentil de validación, con todo entrenado en un
  solo entorno.

Detalle en [Resultados](#resultados) y [Comparativa de modelos](#comparativa-de-modelos).

![Panel de Grafana](docs/img/grafana_dashboard.png)

---

## Arquitectura

```mermaid
flowchart LR
    subgraph Airflow["Airflow (orquestación)"]
        I[vn2_ingesta] --> M[vn2_monitorizacion]
        M -- "deriva o error alto" --> E[vn2_entrenamiento]
        E -- "el challenger gana" --> D[vn2_despliegue]
    end
    D -- "@champion" --> MLF[(MLflow<br/>registro de modelos)]
    MLF --- S3[(MinIO<br/>artefactos)]
    I & M --> PG[(Postgres<br/>monitorización)]
    D -- "/reload" --> API[FastAPI]
    MLF --> API
    API --> FE[Streamlit]
    PG --> G[Grafana]
```

| Pieza | Herramienta | Puerto local |
|---|---|---|
| Orquestación | Airflow 3.4 | [8080](http://localhost:8080) |
| Registro y seguimiento de modelos | MLflow 3.18 | [5001](http://localhost:5001) |
| Data lake (artefactos) | MinIO | [9001](http://localhost:9001) |
| Data warehouse (monitorización) | Postgres 17 | 5432 |
| Servicio del modelo | FastAPI | [9696/docs](http://localhost:9696/docs) |
| Monitorización | Grafana + Evidently | [3000](http://localhost:3000) |
| Frontend | Streamlit | [8501](http://localhost:8501) |
| CI/CD | GitHub Actions | — |

Todo corre con Docker Compose en un portátil de 8 GB (Docker Desktop con 6 GB).

---

## El modelo

**Híbrido Prophet + XGBoost**, siguiendo a Elorza, Segura y Castellano (2026)[^1]:

- **Prophet**, ajustado por grupo de departamento sobre la demanda agregada, extrae la tendencia y la
  estacionalidad anual. Sus componentes entran como variables en XGBoost.
- **XGBoost (Tweedie)** prevé la demanda media semanal de cada serie con retardos, medias móviles, la
  proporción de semanas sin ventas o sin stock y la jerarquía de producto y tienda.
- **XGBoost cuantílico** prevé el percentil **0,65** de la demanda de las próximas 3 semanas
  (`QUANTILE_ALPHA` en `src/retail/config.py`). El ratio crítico de manual, 1 / (1 + 0,2) ≈ 0,83, supone que
  una unidad sobrante paga almacenaje una sola semana; en VN2 se queda de media unas 2 semanas en la
  estantería, así que el percentil se eligió por coste en la validación de 2022 (ver
  [comparativa](#comparativa-de-modelos)).

**Pedido = nivel objetivo (percentil 0,65 a 3 semanas) − stock en tienda − stock en camino**, sin bajar de 0.

Dos decisiones de diseño importantes:

- **Demanda censurada.** Cuando una tienda se queda sin stock, sus ventas no son su demanda. Esas semanas se
  excluyen del objetivo y de las métricas, en lugar de tratarlas como demanda cero.
- **Sin fuga de información.** Todas las variables por fila usan datos de hace 3 semanas o más, y hay un test
  que lo comprueba (`tests/test_features.py`). Es una elección conservadora: las reglas de VN2 permiten usar
  las ventas hasta la semana anterior (retardo 1), y eso no sería fuga de información. Se probó en la
  comparativa y no mejora el coste.

---

## Producción simulada

Los datos van de abril de 2021 a junio de 2024. El modelo se entrena con datos hasta el 26-12-2022 y el resto
se reproduce como si llegara en producción: **17 lotes de 4 semanas** (de enero de 2023 a abril de 2024),
uno por ejecución de Airflow.

En cada lote:

1. **Ingesta.** Se registran las ventas reales y las previsiones del modelo en producción (`@champion`) y de
   una copia que nunca se reentrena (`@frozen`), que sirve de referencia.
2. **Monitorización.** Se calcula el error (WAPE) y la deriva de los datos con Evidently (distancia de
   Jensen-Shannon en 5 variables) y se simulan los costes de los pedidos.
3. **Decisión.** Se reentrena si el error supera en un 10 % el de referencia o si derivan al menos el 30 %
   de las variables. Si fallan las comprobaciones de calidad de los datos, se da la alerta y no se entrena.
4. **Duelo.** Se entrena un challenger sin las 2 últimas semanas del lote y se enfrenta al champion en esas
   2 semanas. Solo se promociona si mejora al menos un 1 %.
5. **Despliegue.** El ganador se reentrena con el lote completo, se registra como `@champion` y la API lo
   recarga sin reiniciarse.

---

## Resultados

Ejecución completa de los 17 lotes en Airflow con el percentil 0,65, todo dentro del contenedor (Linux aarch64,
xgboost 3.2.0). La ejecución publicada anterior, con el percentil 0,833, está archivada en
[`docs/export/v1_p0833/`](docs/export/v1_p0833/).

| Coste (€) | Sistema (con reentrenamiento) | Modelo congelado | Benchmark de VN2 (4 semanas) | Benchmark calibrado (3 semanas) |
|---|---:|---:|---:|---:|
| 17 lotes | **52.409** | 54.642 | 57.870 | 51.823 |
| Lotes 1–13 (2023) | 41.530 | 42.519 | 46.003 | 41.639 |
| Lotes 14–17 (enero–abril de 2024) | 10.879 | 12.123 | 11.868 | 10.184 |

- **Sistema frente a congelado**: 2.233 € menos y mejor WAPE (0,562 frente a 0,580; mejor en 14 de 17 lotes,
  y en los otros 2 sirve el mismo modelo). Hubo **8 promociones** de modelo (9 en la ejecución publicada: la
  del lote 1 ahora no mejora el 1 % exigido).
- **Frente al benchmark oficial de VN2** (media móvil de 13 semanas con factor estacional y 4 semanas de
  cobertura), el sistema es 5.461 € más barato, también en enero–abril de 2024.
- **Frente al benchmark calibrado** (el mismo benchmark con sus semanas de cobertura elegidas en la validación
  de 2022, 3 en lugar de 4), el sistema pierde: un **1,1 %** (586 €) esta ejecución de producción (semilla
  42) y un **~0,8 %** (404 €) la media de 10 semillas de la comparativa (52.227 ± 198 €). Gana en 2023 y
  pierde en enero–abril de 2024.

Lo que se aprendió al pasar de la ejecución publicada (59.453 €) a esta:

- **El percentil es lo que más pesa.** Pasar de 0,833 al 0,65 de la validación baja el coste del híbrido unos
  **8.600 €** (10 semillas), mucho más que cualquier cambio de modelo.
- **La ejecución publicada mezclaba entornos**: la versión 1 se entrenó en el Mac (xgboost 3.4.2) y las
  demás en el contenedor de Airflow (Linux, xgboost 3.2.0). Con el mismo código, los mismos datos y la misma
  semilla, la plataforma movía el coste del sistema en miles de euros (de 56.975 € todo en el Mac a 60.076 €
  todo en Linux, con 0,833). Ahora todo se entrena en el contenedor y la imagen fija xgboost 3.2.0.
- **Reentrenar aporta 1.450–1.900 €** frente al modelo congelado con el percentil de validación (según el
  retardo; mejora con las 10 semillas).
- **Usar las ventas hasta la semana anterior (retardo 1)** es legítimo, pero no mejora: +316 ± 455 € con el
  percentil de validación, dentro del ruido entre semillas.

Las alarmas vigilan el error y la deriva, no el coste. El exceso de stock de enero de 2024 de la ejecución
publicada, que explica el [análisis con SHAP](#explicabilidad-shap), lo resolvía casi todo el percentil:
en los lotes 14-17 el coste baja de 14.659 € a 10.879 €.

---

## Explicabilidad (SHAP)

`notebooks/04_shap.ipynb` explica los dos XGBoost con SHAP (TreeSHAP exacto, contrastado con el de XGBoost).
El análisis global usa el champion inicial sobre los 17 lotes, que nunca vio; el de enero de 2024, el
champion que estaba en producción entonces (v9), para no explicar enero con un modelo que ya lo había visto.
Corresponde a la ejecución publicada (percentil 0,833, `docs/export/v1_p0833/`).

![Peso de cada familia de variables](docs/img/shap_familias.png)

- **Las medias móviles mandan**: son más del 40 % del total de |SHAP| en el modelo de la media y más de la
  mitad (56 %) en el del nivel objetivo. El pedido depende sobre todo del nivel reciente de cada serie.
- **Prophet pesa poco**: un 12 % en la media y un 9 % en el nivel objetivo. El modelo lo usa, pero en la
  validación no mejoró el error de XGBoost solo, y con menos de dos años de historia su estacionalidad anual
  está poco identificada.
- **Enero de 2024**: el nivel objetivo fue en total más de un 50 % mayor que la demanda real de las 3 semanas
  (en torno al 22 % en diciembre y al 30 % en febrero), y cubrió la demanda el 86 % de las veces en lugar del
  83 % previsto.
- **El exceso viene de variables que aún reflejan diciembre.** En el 10 % de casos con más exceso, las medias
  móviles suben el nivel objetivo unas 30 uds. sobre la base; el calendario lo baja menos de 2.
- **Prophet prevé el final de la temporada una o dos semanas tarde**: el 1 de enero todavía empuja el nivel
  objetivo hacia arriba (entre 30 y 50 uds. en las tres series con más exceso) y solo corrige a partir del 8.

![Enero de 2024: qué sube el nivel objetivo](docs/img/shap_enero2024.png)

---

## Comparativa de modelos

`notebooks/05_comparativa_modelos.ipynb` ([cuaderno 05](notebooks/05_comparativa_modelos.ipynb)) compara el
híbrido con otros modelos de previsión usando el mismo simulador, la misma política de pedidos y los mismos 17
lotes: el benchmark de VN2, modelos clásicos de demanda intermitente (Croston SBA, TSB, ETS y estacional
ingenua; implementados con el paquete statsforecast, de Nixtla), modelos preentrenados zero-shot (Chronos-2,
TiRex y TimesFM 2.5) y Kumo Forecast (encoder preentrenado congelado con una cabeza entrenada con VN2).

**Protocolo**

- **Misma información al pedir**: ventas hasta la semana anterior (regla de VN2), mismo nivel objetivo de 3
  semanas y mismo simulador de costes, comprobado al céntimo frente a los costes publicados.
- **Las decisiones se toman en la validación de 2022** (12 semanas, de octubre a diciembre) y se fijan antes de
  mirar los lotes: el percentil del nivel objetivo de cada modelo y, en el benchmark, sus semanas de cobertura.
- **Mismas oportunidades para el benchmark**: también elige en la validación sus semanas de cobertura (3 en
  lugar de 4); es el «benchmark calibrado».
- **Ruido**: el híbrido se repite con 10 semillas, todo entrenado en el mismo entorno (imagen de Airflow);
  los demás modelos son deterministas.
- **Producción simulada con las mismas reglas** que `pipeline.py`: cada variante decide sus reentrenamientos y
  promociones.

Resumen (coste en euros; con semillas, media ± desviación de 10; tabla completa en
[`docs/export/comparativa_modelos.csv`](docs/export/comparativa_modelos.csv)):

| Modelo | Empresa u origen | Tipo | Arquitectura | Percentil | Coste 17 lotes (€) | Lotes 1–13 | Lotes 14–17 | WAPE |
|---|---|---|---|---|---:|---:|---:|---:|
| benchmark calibrado (3 semanas de cobertura) | SupChains (VN2) | regla | media móvil × factor estacional | — | 51.823 | 41.639 | 10.184 | 0,584 |
| híbrido (reentreno por lote), retardo 3 | este trabajo | ML tabular | árboles de gradiente (XGBoost) + Prophet | 0,65 | 52.227 ± 198 | 41.362 | 10.865 | 0,563 |
| híbrido (reentreno por lote), retardo 1 | este trabajo | ML tabular | árboles de gradiente (XGBoost) + Prophet | 0,65 | 52.543 ± 381 | 41.621 | 10.922 | 0,551 |
| híbrido (sin reentreno), retardo 3 | este trabajo | ML tabular | árboles de gradiente (XGBoost) + Prophet | 0,65 | 54.142 ± 358 | 42.218 | 11.923 | 0,575 |
| benchmark + percentil | SupChains (VN2) | regla | media móvil × factor estacional | 0,55 | 53.527 | 42.752 | 10.775 | 0,584 |
| Chronos-2 con covariables | Amazon | preentrenado zero-shot | transformer (encoder) | 0,70 | 57.761 | 43.709 | 14.052 | 0,544 |
| benchmark publicado (4 semanas de cobertura) | SupChains (VN2) | regla | media móvil × factor estacional | — | 57.870 | 46.003 | 11.868 | 0,584 |
| híbrido (reentreno por lote), publicado | este trabajo | ML tabular | árboles de gradiente (XGBoost) + Prophet | 0,833 | 59.453 | 44.794 | 14.659 | 0,560 |
| Chronos-2 | Amazon | preentrenado zero-shot | transformer (encoder) | 0,70 | 60.158 | 46.698 | 13.460 | 0,548 |
| TimesFM 2.5 | Google | preentrenado zero-shot | transformer (decoder) | 0,75 | 61.251 | 48.066 | 13.185 | 0,546 |
| TiRex | NXAI | preentrenado zero-shot | xLSTM | 0,70 | 61.271 | 47.217 | 14.054 | 0,548 |
| Croston SBA | Syntetos & Boylan (2005) | clásico | suavizado exponencial (demanda intermitente) | 0,70 | 62.648 | 47.638 | 15.009 | 0,600 |
| Kumo (cabeza fija) | NVIDIA | preentrenado con cabeza entrenada | transformer (encoder MOMENT, congelado) + cabeza | 0,75 | 65.618 | 50.379 | 15.239 | 0,624 |
| Kumo (cabeza reentrenada por lote) | NVIDIA | preentrenado con cabeza entrenada | transformer (encoder MOMENT, congelado) + cabeza | 0,75 | 67.212 | 49.978 | 17.234 | 0,610 |

![Coste por modelo con el percentil de validación](docs/img/comparativa/a_coste_por_modelo.png)

![WAPE frente a coste](docs/img/comparativa/c_wape_frente_a_coste.png)

- **Lo que más pesa es la política, no el modelo.** Pasar del percentil 0,833 (ratio crítico de una semana) al
  elegido en la validación baja el coste del híbrido entre 7.000 y 13.100 € según la variante, y el de los
  demás modelos entre 10.500 y 59.500 €. Una unidad sobrante no paga almacenaje una sola semana, sino unas 2 de
  media. Ver [figuras](docs/img/comparativa/) (b) y (e).
- **El benchmark calibrado es ~0,8 % más barato que el híbrido**, frente a la media de las 10 semillas (51.823 €
  frente a 52.227 ± 198 €), y un 1,1 % frente a la ejecución de producción (semilla 42, 52.409 €). El
  híbrido no lo bate con ninguna de las 10 semillas. El híbrido gana en 2023 (lotes 1–13) y pierde en
  enero–abril de 2024 (lotes 14–17).
- **Mejor previsión media no significa menor coste**: los preentrenados tienen el mejor WAPE (0,544–0,548),
  pero cuestan entre 5.900 y 9.400 € más que el benchmark calibrado.
- **Kumo** queda por detrás del benchmark, de los híbridos y de los preentrenados zero-shot (65.618 € con la
  cabeza fija). Vale para esta configuración: la cabeza no llegó a converger en las 3 épocas fijadas de antemano.

Las figuras de la comparativa están en
`docs/img/comparativa/` (PDF y PNG) y se generan con `python experiments/figuras_comparativa.py`.

*TiRex: Built with technology from NXAI.*

---

## Cómo ejecutarlo

**Requisitos:** Docker Desktop (6 GB de RAM como mínimo) y conda.

```bash
git clone https://github.com/mikel-ao/retail-replenishment-mlops.git
cd retail-replenishment-mlops
cp .env.example .env
conda env create -f environment.yml
conda activate retail-mlops
```

Las contraseñas de `.env.example`, `postgres-init/` y Grafana son solo para desarrollo local: cámbialas si
expones algún servicio fuera de tu máquina.

**1. Levantar el stack**

```bash
docker compose up -d --build
```

**2. Entrenar y registrar el modelo inicial**

```bash
python scripts/train_initial.py
```

Registra la versión 1 en MLflow con los alias `@champion` y `@frozen`. Después, reinicia la API para que lo
cargue:

```bash
docker compose restart api
```

**3. Reproducir la producción**

En Airflow ([localhost:8080](http://localhost:8080)), activa primero `vn2_monitorizacion`,
`vn2_entrenamiento` y `vn2_despliegue`, y por último `vn2_ingesta`. Al activarlo, recorre los 17 lotes de
uno en uno (*catchup*). Tarda unas 2 horas en el Mac.

Alternativa sin Airflow, para depurar:

```bash
python scripts/simulate.py --reset
```

**4. Ver los resultados**

- Grafana: [localhost:3000](http://localhost:3000) (usuario `admin`, contraseña la de `GRAFANA_ADMIN_PASSWORD` en `.env`).
- Frontend: [localhost:8501](http://localhost:8501).
- API: [localhost:9696/docs](http://localhost:9696/docs).

---

## CI/CD

GitHub Actions (`.github/workflows/pipeline.yml`) despliega **el código**. El **modelo** lo reentrena y
despliega Airflow.

- **CI**, en cada push y pull request: lint con ruff, tests con pytest y construcción de las imágenes.
  Los tests comprueban, entre otras cosas, que el simulador de costes reproduce los 4.334,0 € oficiales del
  benchmark de VN2, que las variables no usan datos del futuro, que la API responde bien y que los DAGs
  recorren exactamente los 17 lotes.
- **CD**: un runner *self-hosted* en el Mac actualiza el código, reconstruye y reinicia los contenedores y
  comprueba que todos los servicios responden. Durante el proyecto se ejecutaba en cada push a `main`. Ahora
  que los datos ya no cambian, **solo se lanza a mano** (Actions → CI/CD → *Run workflow*): un runner
  self-hosted no debe quedar expuesto a los pull requests de un repositorio público.

Para usar la CD en tu máquina: en GitHub, **Settings → Actions → Runners → New self-hosted runner**.
Sigue las instrucciones y arranca el runner con `./run.sh`. Si el repo no está en
`~/repos/retail-replenishment-mlops`, crea la variable de Actions `DEPLOY_DIR` con su ruta.

---

## Estructura del repositorio

```
src/retail/        paquete con toda la lógica (datos, variables, modelos, monitorización, costes)
dags/              los 4 DAGs de Airflow
api/               API de FastAPI
frontend/          app de Streamlit
scripts/           entrenamiento inicial y simulación sin Airflow
notebooks/         exploración, baselines, desarrollo del modelo y explicabilidad (SHAP)
grafana/           datasource y panel provisionados
postgres-init/     bases de datos, usuarios y tablas de monitorización
docker/            Dockerfiles
tests/             tests de la CI
data/raw/vn2/      datos de VN2
vendor/vn2/        scripts oficiales de VN2 (validación del simulador de costes)
```

---

## Trabajo futuro

- **Alarma de coste**, además de la de error y deriva: comparar el coste de cada lote con el del benchmark
  habría detectado el sobrepedido de enero de 2024.
- **Elegir el percentil dentro del pipeline**, con la validación, en cada reentrenamiento, en lugar de fijarlo
  en la configuración.
- Ya probados en la comparativa, sin mejora: variables con las ventas hasta la semana anterior (retardo 1) y
  una variable de «semanas desde el pico» de la temporada (+1.056 € con el protocolo completo).
- **Revisar el papel de Prophet**: pesa poco, no mejora la validación y llega tarde al final de la temporada.
- **Deriva más fina.** Con 5 variables vigiladas, la proporción que deriva solo puede moverse en saltos
  del 20 %.
- **Despliegue en la nube** de la API y el frontend.

---

## Memoria

La memoria está en [`docs/memoria/`](docs/memoria/) ([PDF](docs/memoria/memoria.pdf)).

> Memoria del curso (diciembre de 2026). Describe la versión con percentil 0,833; los resultados vigentes
> están en el README del repositorio.

---

## Licencia

Código bajo licencia [MIT](LICENSE). Datos de VN2 bajo [CC BY 4.0](vendor/vn2/LICENSE-DATA).

---

## Referencias

[^1]: Elorza, M., Segura, S. y Castellano, E. (2026). Reducing product waste within the retail industry: a
post-COVID-19 era study on enhancing demand prediction with hybrid prediction models. *Applied Economics*,
58(2), 332–347.
https://doi.org/10.1080/00036846.2025.2452538

- Elorza, M., Segura, S. y Castellano, E. (2025). *Applied Economics Letters*, 32(17).
  https://doi.org/10.1080/13504851.2024.2333995
- Vandeput, N. (2025). *VN2 Inventory Planning Challenge* (v1.0.1). SupChains. Zenodo. https://doi.org/10.5281/zenodo.23265416 (CC BY 4.0).
