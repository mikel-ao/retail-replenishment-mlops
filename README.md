# Reposición de stock con MLOps (VN2)

Sistema de **previsión de demanda semanal y pedidos de reposición** para 599 combinaciones de tienda × producto,
con el ciclo completo de MLOps: entrenamiento, registro de modelos, orquestación, servicio por API,
monitorización de deriva y reentrenamiento automático, y CI/CD.

> Práctica del curso de Data Engineering (Laner, 2026). Datos: [VN2 Inventory Planning Challenge](https://doi.org/10.5281/zenodo.23265416), de Nicolas Vandeput (SupChains) (CC BY 4.0).

**El problema de negocio.** Cada lunes, cada tienda decide cuánto pedir de cada producto. El pedido llega dos
semanas después. Si se pide de menos, se pierden ventas (1 € por unidad); si se pide de más, el stock sobrante
cuesta 0,20 € por unidad y semana. El sistema propone cada pedido y vigila que el modelo que lo calcula no se
degrade con el tiempo.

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
- **XGBoost cuantílico** prevé el percentil 0,83 de la demanda de las próximas 3 semanas. Ese percentil es el
  **ratio crítico** de la política de pedidos: 1 / (1 + 0,2) ≈ 0,83 equilibra el coste de perder una venta
  con el de guardar una unidad.

**Pedido = nivel objetivo (percentil 0,83 a 3 semanas) − stock en tienda − stock en camino**, sin bajar de 0.

Dos decisiones de diseño importantes:

- **Demanda censurada.** Cuando una tienda se queda sin stock, sus ventas no son su demanda. Esas semanas se
  excluyen del objetivo y de las métricas, en lugar de tratarlas como demanda cero.
- **Sin fuga de información.** El pedido se hace dos semanas antes de que llegue, así que todas las variables
  usan datos de hace 3 semanas o más. Hay un test que lo comprueba (`tests/test_features.py`).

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

Ejecución completa de los 17 lotes en Airflow:

| | Sistema (con reentrenamiento) | Modelo congelado |
|---|---|---|
| WAPE | **0,560** | 0,580 |
| Lotes en que es mejor | 15 de 17 | — |
| Promociones de modelo | 9 | — |

En costes de reposición, el sistema ahorra **2.550 €** frente al modelo congelado (59.453 € frente a 62.003 €).
Frente al **benchmark oficial de VN2** (media móvil de 13 semanas con factor estacional), el sistema es
1.209 € más barato hasta diciembre de 2023, pero pierde 2.792 € entre enero y abril de 2024 por **exceso de
stock tras la temporada alta**, y en el total el benchmark resulta **un 2,7 % más barato** (57.870 €). Las
alarmas vigilan el error y la deriva, no el coste, así que no lo detectan. El análisis con SHAP confirma la causa
(ver [explicabilidad](#explicabilidad-shap)) y el [trabajo futuro](#trabajo-futuro) propone cómo corregirla.

---

## Explicabilidad (SHAP)

`notebooks/04_shap.ipynb` explica los dos XGBoost con SHAP (TreeSHAP exacto, contrastado con el de XGBoost).
El análisis global usa el champion inicial sobre los 17 lotes, que nunca vio; el de enero de 2024, el
champion que estaba en producción entonces (v9), para no explicar enero con un modelo que ya lo había visto.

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
ingenua, con statsforecast), modelos preentrenados zero-shot (Chronos-2, TiRex y TimesFM 2.5) y Kumo Forecast
(encoder preentrenado congelado con una cabeza entrenada con VN2).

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

| Modelo | Empresa u origen | Tipo | Percentil | Coste 17 lotes (€) | Lotes 1–13 | Lotes 14–17 | WAPE |
|---|---|---|---|---:|---:|---:|---:|
| benchmark calibrado (3 semanas de cobertura) | SupChains (VN2) | regla | — | 51.823 | 41.639 | 10.184 | 0,584 |
| híbrido (reentreno por lote), retardo 3 | este trabajo | ML tabular | 0,65 | 52.227 ± 198 | 41.362 | 10.865 | 0,563 |
| híbrido (reentreno por lote), retardo 1 | este trabajo | ML tabular | 0,65 | 52.543 ± 381 | 41.621 | 10.922 | 0,551 |
| híbrido (sin reentreno), retardo 3 | este trabajo | ML tabular | 0,65 | 54.142 ± 358 | 42.218 | 11.923 | 0,575 |
| benchmark + percentil | SupChains (VN2) | regla | 0,55 | 53.527 | 42.752 | 10.775 | 0,584 |
| Chronos-2 con covariables | Amazon | preentrenado zero-shot | 0,70 | 57.761 | 43.709 | 14.052 | 0,544 |
| benchmark publicado (4 semanas de cobertura) | SupChains (VN2) | regla | — | 57.870 | 46.003 | 11.868 | 0,584 |
| híbrido (reentreno por lote), publicado | este trabajo | ML tabular | 0,833 | 59.453 | 44.794 | 14.659 | 0,560 |
| Chronos-2 | Amazon | preentrenado zero-shot | 0,70 | 60.158 | 46.698 | 13.460 | 0,548 |
| TimesFM 2.5 | Google | preentrenado zero-shot | 0,75 | 61.251 | 48.066 | 13.185 | 0,546 |
| TiRex | NXAI | preentrenado zero-shot | 0,70 | 61.271 | 47.217 | 14.054 | 0,548 |
| Croston SBA | Nixtla (statsforecast) | clásico | 0,70 | 62.648 | 47.638 | 15.009 | 0,600 |
| Kumo (cabeza fija) | NVIDIA | preentrenado con cabeza entrenada | 0,75 | 65.618 | 50.379 | 15.239 | 0,624 |
| Kumo (cabeza reentrenada por lote) | NVIDIA | preentrenado con cabeza entrenada | 0,75 | 67.212 | 49.978 | 17.234 | 0,610 |

![Coste por modelo con el percentil de validación](docs/img/comparativa/a_coste_por_modelo.png)

![WAPE frente a coste](docs/img/comparativa/c_wape_frente_a_coste.png)

- **Lo que más pesa es la política, no el modelo.** Pasar del percentil 0,833 (ratio crítico de una semana) al
  elegido en la validación baja el coste del híbrido entre 7.000 y 13.100 € según la variante, y el de los
  demás modelos entre 10.500 y 59.500 €. Una unidad sobrante no paga almacenaje una sola semana, sino unas 2 de
  media. Ver [figuras](docs/img/comparativa/) (b) y (e).
- **El benchmark calibrado es ~0,8 % más barato que el híbrido** (51.823 € frente a 52.227 ± 198 €) y el
  híbrido no lo bate con ninguna de las 10 semillas. El híbrido gana en 2023 (lotes 1–13) y pierde en
  enero–abril de 2024 (lotes 14–17).
- **Mejor previsión media no significa menor coste**: los preentrenados tienen el mejor WAPE (0,544–0,548),
  pero cuestan entre 5.900 y 9.400 € más que el benchmark calibrado.
- **Kumo** queda por detrás del benchmark, de los híbridos y de los preentrenados zero-shot (65.618 € con la
  cabeza fija). Vale para esta configuración: la cabeza no llegó a converger en las 3 épocas fijadas de antemano.

Con el percentil 0,65 en producción (`QUANTILE_ALPHA`), la nueva ejecución de los 17 lotes en Airflow cuesta
52.409 € (semilla 42), frente a los 59.453 € de la publicada. Las figuras de la comparativa están en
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
- **Nivel objetivo con información más reciente.** El benchmark usa las ventas de la semana anterior;
  el modelo, por diseño, las de hace 3 semanas, y tarda más en reaccionar al final de la temporada alta.
- **Una variable de "semanas desde el pico"** de la temporada, para que el modelo sepa que las medias
  móviles de enero están infladas por diciembre.
- **Revisar el papel de Prophet**: pesa poco, no mejora la validación y llega tarde al final de la temporada.
- **Deriva más fina.** Con 5 variables vigiladas, la proporción que deriva solo puede moverse en saltos
  del 20 %.
- **Despliegue en la nube** de la API y el frontend.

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
