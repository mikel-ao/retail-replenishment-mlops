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
