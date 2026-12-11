-- Se ejecuta SOLO la primera vez que arranca PostgreSQL (volumen vacío).
-- Si lo cambias después: docker compose down -v (borra los datos) y vuelve a levantar.
CREATE USER airflow WITH PASSWORD 'airflow';
CREATE DATABASE airflow OWNER airflow;

CREATE USER mlflow WITH PASSWORD 'mlflow';
CREATE DATABASE mlflow OWNER mlflow;

CREATE USER monitoring WITH PASSWORD 'monitoring';
CREATE DATABASE monitoring OWNER monitoring;

-- Grafana solo lee la base monitoring
CREATE USER grafana WITH PASSWORD 'grafana';
GRANT CONNECT ON DATABASE monitoring TO grafana;

\connect monitoring
SET ROLE monitoring;

-- Previsiones semanales por serie, del champion y del modelo congelado
CREATE TABLE IF NOT EXISTS predictions (
    id BIGSERIAL PRIMARY KEY, ts TIMESTAMPTZ DEFAULT now(),
    batch INT, week DATE, store INT, product INT,
    model TEXT,                    -- 'champion' | 'frozen'
    model_version TEXT, yhat DOUBLE PRECISION);

-- Ventas reales e indicador de stock que llegan con cada lote
CREATE TABLE IF NOT EXISTS actuals (
    week DATE, store INT, product INT, sales DOUBLE PRECISION, in_stock BOOLEAN,
    PRIMARY KEY (week, store, product));

-- Una fila por lote de 4 semanas: calidad, rendimiento, drift, coste y decisión
CREATE TABLE IF NOT EXISTS batch_metrics (
    batch INT PRIMARY KEY, batch_start DATE, batch_end DATE, n_rows INT,
    quality_ok BOOLEAN, quality_problems TEXT, pct_oos DOUBLE PRECISION,
    wape DOUBLE PRECISION, wape_ref DOUBLE PRECISION, wape_ratio DOUBLE PRECISION,
    bias DOUBLE PRECISION, wape_frozen DOUBLE PRECISION,
    drift_share DOUBLE PRECISION, drift_pred BOOLEAN,
    cost_champion DOUBLE PRECISION, cost_frozen DOUBLE PRECISION,
    model_version TEXT, decision TEXT, created_at TIMESTAMPTZ DEFAULT now());

-- Historial del registro: reentrenamientos, promociones y rechazos
CREATE TABLE IF NOT EXISTS model_events (
    id BIGSERIAL PRIMARY KEY, ts TIMESTAMPTZ DEFAULT now(), batch INT, batch_start DATE,
    event TEXT, version TEXT, champion_version TEXT,
    wape_candidate DOUBLE PRECISION, wape_champion DOUBLE PRECISION, detail TEXT);

CREATE INDEX IF NOT EXISTS predictions_batch ON predictions (batch);
RESET ROLE;

GRANT USAGE ON SCHEMA public TO grafana;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO grafana;
ALTER DEFAULT PRIVILEGES FOR ROLE monitoring IN SCHEMA public GRANT SELECT ON TABLES TO grafana;
