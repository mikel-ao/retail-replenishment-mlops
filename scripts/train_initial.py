"""Entrena el champion inicial (datos hasta el 26-12-2022) y lo registra en MLflow como @champion y @frozen.

Uso, con el stack levantado:
    python scripts/train_initial.py            (MLflow en http://localhost:5001, el valor por defecto)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


from retail import backtest, baselines, config, data, features, hybrid, models, registry  # noqa: E402


def main():
    print("Cargando datos y variables...")
    df = data.load_clean()
    fe = features.build_features(df)

    print("Backtesting en las 3 ventanas de oct-dic 2022...")
    res = backtest.run(fe, {
        "ma13": lambda d, s: baselines.moving_average(d, 13),
        "xgb": models.xgb_backtest_fn(),
        "hybrid": hybrid.hybrid_backtest_fn(),
    })
    mean = res.groupby("model")[["wape", "bias"]].mean()
    print(mean.round(3))
    metrics = {f"val_{m}_{k}": float(v) for m, row in mean.iterrows() for k, v in row.items()}
    for _, r in res[res["model"] == "hybrid"].iterrows():
        metrics[f"val_wape_{r['start']}"] = float(r["wape"])

    print("Entrenando el champion con todo hasta", config.TRAIN_END.date())
    comp = hybrid.fit_prophet_components(df, config.STREAM_START)
    fx = hybrid.add_prophet_features(fe, comp)
    train = fx[fx["week"] <= config.TRAIN_END]
    model = models.fit_xgb(train)
    q_model = models.fit_quantile(fx, config.STREAM_START, model.features_, alpha=config.QUANTILE_ALPHA)

    version = registry.log_hybrid(
        model, comp, train, cutoff=config.TRAIN_END, q_model=q_model, metrics=metrics,
        params={k: v for k, v in models.XGB_PARAMS.items() if k not in ("n_jobs",)},
        tags={"stage": "initial", "model_type": "prophet+xgboost"},
        aliases=("champion", "frozen"),
    )
    print(f"Registrado {registry.MODEL_NAME} v{version} con alias @champion y @frozen")

    # Comprobación: el modelo cargado desde MLflow predice lo mismo que el modelo en memoria
    loaded = registry.load("champion")
    sample = fe[fe["week"] == config.STREAM_START].head(200)
    cols = ["week", *config.HIERARCHY,
            *[f for f in model.features_ if f not in config.HIERARCHY and not f.startswith("p_")]]
    a = loaded.predict(registry.to_api_input(sample[cols]))
    b = models.predict_xgb(model, hybrid.add_prophet_features(sample, comp)).values
    print("diferencia máxima memoria vs MLflow:", float(abs(a - b).max()))


if __name__ == "__main__":
    main()
