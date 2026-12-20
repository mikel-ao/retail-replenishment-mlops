"""Fase 4, primer paso tras `kumo_runs.py prueba`: ¿tiene efecto la máscara de las roturas en Kumo/MOMENT?

    KUMO_DIR=~/src/Kumo-TS/Kumo-Forecast python experiments/kumo_mascara.py

La variante de la comparativa está decidida de antemano (antes de ejecutar nada en el PC): las semanas sin
stock van como **NaN con input_mask = 0** (kumo.windows). Este script no elige variante: solo comprueba que
la máscara tiene efecto. Con el mismo modelo (encoder congelado y cabeza recién creada con semilla fija) y
las 20 series con más roturas en el contexto de una semana de pedido, compara:

  principal     NaN e input_mask = 0      (la de la comparativa)
  cero_mascara  0 e input_mask = 0        (comprobación: el valor del hueco importa)
  ceros         0 e input_mask = 1        (comprobación: lo que hace Kumo de serie)

El relleno inicial va siempre como NaN con máscara 0. Si «principal» y «ceros» dan previsiones idénticas,
la máscara no hace nada: el script se detiene con error y no hay que lanzar la ejecución completa. Las
comprobaciones nunca sirven para elegir variante. La cabeza no está entrenada, así que las previsiones no
son buenas; lo que importa es si cambian. Resultado en experiments/cache/phase4/prueba_mascara.csv.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
if os.environ.get("KUMO_DIR"):
    sys.path.insert(0, os.environ["KUMO_DIR"])

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.zoo import harness, kumo, lagged  # noqa: E402
from experiments.zoo import hybrid_replay as hr  # noqa: E402

T = pd.Timestamp("2023-06-05")
N = 20


def variants(X: np.ndarray, M: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """A partir de kumo.windows (huecos y relleno como NaN con máscara 0): la principal y las dos
    comprobaciones. Solo cambian los huecos interiores; el relleno inicial queda igual en las tres."""
    started = np.maximum.accumulate(M > 0, axis=1)       # desde la primera semana con dato
    gap = started & (M == 0)
    zeros = np.where(gap, 0.0, X).astype(np.float32)
    return {"principal": (X, M),
            "cero_mascara": (zeros, M),
            "ceros": (zeros, np.where(gap, 1.0, M).astype(np.float32))}


def mask_stats(M: np.ndarray) -> dict:
    started = np.maximum.accumulate(M > 0, axis=1)
    gap = started & (M == 0)
    patches = gap.reshape(len(gap), -1, 8)
    hist = started.reshape(len(gap), -1, 8).any(axis=-1)
    return {"huecos (% de los puntos con historia)": 100 * gap.sum() / started.sum(),
            "relleno inicial (% de todos los puntos)": 100 * (1 - started.mean()),
            "parches con historia y algún hueco (%)": 100 * patches.any(axis=-1).sum() / hist.sum(),
            "puntos con máscara 0 (% total)": 100 * (1 - M.mean())}


def main():
    import torch
    torch.manual_seed(0)
    df, _ = harness.dataset()
    mat = kumo.demand_matrix(lagged.build_features(df, 1))
    X, M, _, keys = kumo.windows(mat, [T], with_target=False)
    gaps = (np.maximum.accumulate(M > 0, axis=1) & (M == 0)).sum(axis=1)
    gaps = np.where(kumo.risky(M), -1, gaps)            # sin ventanas que kumo.run no usaría
    pick = np.argsort(-gaps, kind="stable")[:N]
    print(f"Semana de pedido {T.date()}: {len(X)} series; elegidas {N} con {gaps[pick].min()}-{gaps[pick].max()} "
          f"semanas sin stock en el contexto")
    print("Todas las series:", {k: round(float(v), 2) for k, v in mask_stats(M).items()})
    head = kumo.KumoHead(kumo.KumoConfig()).build()
    head.model.eval()
    out, emb = {}, {}
    for name, (Xv, Mv) in variants(X[pick], M[pick]).items():
        captured = {}
        hook = head.model.encoder.register_forward_hook(        # el hook devuelve None: no altera la salida
            lambda _m, _i, o, store=captured: store.update(h=o.last_hidden_state.detach().cpu().numpy()))
        with torch.no_grad():
            x = torch.tensor(Xv).unsqueeze(1).to(head.device)
            m = torch.tensor(Mv).to(head.device)
            out[name] = head.model(x_enc=x, input_mask=m).forecast[:, 0, :].float().cpu().numpy()
        hook.remove()
        emb[name] = captured["h"]
    rows = []
    for a, b in (("principal", "ceros"), ("principal", "cero_mascara"), ("cero_mascara", "ceros")):
        d = np.abs(out[a] - out[b])
        rows.append({"comparación": f"{a} frente a {b}", "máx. |Δ| previsión": float(d.max()),
                     "media |Δ| previsión": float(d.mean()),
                     "series con previsión distinta": int((d.max(axis=1) > 1e-6).sum()),
                     "máx. |Δ| encoder": float(np.abs(emb[a] - emb[b]).max())})
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    path = hr.CACHE / "phase4"
    path.mkdir(parents=True, exist_ok=True)
    res.to_csv(path / "prueba_mascara.csv", index=False)
    if rows[0]["máx. |Δ| previsión"] == 0:
        sys.exit("PARAR: la variante principal (NaN con máscara) y el relleno a ceros dan previsiones idénticas: "
                 "la máscara no tiene efecto. No lanzar la ejecución completa.")


if __name__ == "__main__":
    main()
