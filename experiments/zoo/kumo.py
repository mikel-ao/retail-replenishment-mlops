"""Fase 4 (añadida al final, después de los preentrenados): NVIDIA Kumo Forecast (antes NV-Tesseract).

Kumo = encoder MOMENT-1-large (AutonLab, ~340 M de parámetros) **congelado** + cabeza de previsión
entrenable (repositorio NVIDIA/Kumo-TS, carpeta Kumo-Forecast, `model.build_model`). Se entrena solo la
cabeza con los datos de VN2, en dos variantes con la misma interfaz que el resto de modelos:

  - `congelado`: la cabeza se entrena una vez con los datos anteriores al primer lote (02-01-2023) y no
    se vuelve a tocar (equivale al híbrido congelado).
  - `sistema`: la cabeza se reentrena al empezar cada lote con todo lo anterior (equivale al sistema).

Protocolo (el mismo que los clásicos de la fase 1, porque Kumo solo da previsiones puntuales):
  - Información hasta t-1: para la semana de pedido t, el contexto de cada serie acaba en t-1 y se prevén
    t, t+1 y t+2 (horizonte 3). Muestras de entrenamiento: (serie, t) con t+2 anterior al corte, es decir,
    con la demanda de las 3 semanas ya conocida.
  - Demanda censurada: las semanas sin stock entran como **NaN con `input_mask = 0`**, igual al entrenar
    la cabeza y al predecir, y no cuentan en la pérdida (MSE enmascarado). Es una **desviación del uso de
    serie de Kumo**, que rellena los nulos con ceros; se decidió antes de ejecutar nada en el PC, porque
    un 0 entraría en el modelo como −media/desviación, es decir, como demanda cero en las roturas.
    Lo que hace MOMENT con la máscara (backbone.py de Kumo-Forecast, `forecast()`):
      · los huecos quedan **fuera de la normalización** (RevIN calcula media y desviación solo con los
        puntos con máscara 1) y, al ser NaN, tras normalizar valen 0, la media de la serie;
      · la atención va por parches de 8 semanas y un parche con **algún** hueco queda **fuera de la
        atención** entero; **su salida del encoder sí llega a la cabeza**, que aplana todos los parches.
  - Contexto de 256 semanas (la longitud mínima que admite Kumo); las series son más cortas, así que se
    rellenan por la izquierda con NaN y `input_mask = 0`.
  - Percentil: residuos empíricos y método de agregación elegido por calibración, percentil por coste
    de validación (classical.offsets / phase1.classical_decisions), con la misma regla de ampliación.
  - Validación sin fuga: las previsiones de las semanas de pedido anteriores al primer lote (residuos de
    calibración y semanas de validación de 2022) salen de una cabeza entrenada solo con datos anteriores a
    CAL_START (28-03-2022). Así los residuos de calibración son siempre fuera de muestra.

Salida: el mismo formato que classical.forecast_origins (Store, Product, week, f1, f2, f3, seconds), así
que el resto del análisis es idéntico al de los clásicos.

Requisitos: requirements-kumo.txt y experiments/kumo_instalacion.md (GPU NVIDIA; en CPU funciona, pero
lento). Este módulo no se importa en ningún otro sitio: no hace falta Kumo para el resto del repo.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from retail import config as C

from .protocol import CONTEXT_LAG

SEQ_LEN = 256
HORIZON = C.HORIZON


@dataclass
class KumoConfig:
    model_name: str = "AutonLab/MOMENT-1-large"   # el DEFAULT_MODEL_NAME de Kumo-Forecast
    seq_len: int = SEQ_LEN
    epochs: int = 3
    batch_size: int = 256
    lr: float = 1e-4
    weight_decay: float = 0.0
    head_dropout: float = 0.1
    train_stride: int = 1          # cada cuántas semanas de pedido se toma una muestra de entrenamiento
    seed: int = 42
    device: str | None = None      # None: cuda si está disponible


# ----------------------------------------------------------------------------- datos
def demand_matrix(fe: pd.DataFrame) -> pd.DataFrame:
    """Series × semanas con la demanda observada (NaN en roturas y antes de existir la serie)."""
    return fe.pivot_table(index=C.ID_COLS, columns="week", values="demand_obs", aggfunc="first",
                          observed=True, dropna=False).sort_index(axis=1)


def windows(mat: pd.DataFrame, origins, seq_len: int = SEQ_LEN, with_target: bool = True):
    """Para cada semana de pedido t y serie: contexto hasta t-1 (rellenado a la izquierda), máscara y,
    si `with_target`, la demanda de t, t+1 y t+2. Devuelve arrays y las claves (Store, Product, t).

    X: demanda observada; NaN en las semanas sin stock y en el relleno inicial, y **solo** ahí.
    M: 1 donde hay dato y 0 donde X es NaN (nunca NaN). Y: demanda de t..t+2, NaN si no hubo stock
    (esas semanas no cuentan en la pérdida)."""
    weeks = mat.columns
    pos = {w: i for i, w in enumerate(weeks)}
    vals = mat.to_numpy(np.float32)
    X, M, Y, keys = [], [], [], []
    for t in origins:
        t = pd.Timestamp(t)
        end = pos[t - pd.Timedelta(weeks=CONTEXT_LAG)] + 1          # el contexto acaba en t-1 incluida
        ctx = vals[:, max(0, end - seq_len):end]
        pad = seq_len - ctx.shape[1]
        x = np.pad(ctx, ((0, 0), (pad, 0)), constant_values=np.nan)
        exists = ~np.isnan(x).all(axis=1)
        if with_target:
            i = pos[t]
            y = vals[:, i:i + HORIZON]
            if y.shape[1] < HORIZON:
                continue
            exists &= ~np.isnan(y).all(axis=1)
            Y.append(y[exists])
        X.append(x[exists])
        M.append(~np.isnan(x[exists]))
        keys += [(s, p, t) for (s, p) in mat.index[exists]]
    X = np.concatenate(X).astype(np.float32)           # NaN donde M = 0 (ver el docstring del módulo)
    M = np.concatenate(M).astype(np.float32)
    Y = np.concatenate(Y) if with_target else None
    return X, M, Y, keys


def training_origins(mat: pd.DataFrame, cutoff: pd.Timestamp, stride: int = 1) -> list[pd.Timestamp]:
    """Semanas de pedido cuya demanda de 3 semanas es anterior a `cutoff` (y con al menos 8 de historia)."""
    weeks = list(mat.columns)
    last = cutoff - pd.Timedelta(weeks=HORIZON)
    ok = [w for w in weeks[8:] if w <= last]
    return ok[::-1][::stride][::-1]


# ----------------------------------------------------------------------------- modelo
class KumoHead:
    """Encoder MOMENT congelado + cabeza de Kumo entrenada con nuestros datos (horizonte 3)."""

    def __init__(self, cfg: KumoConfig | None = None):
        self.cfg = cfg or KumoConfig()
        self.model = None

    def build(self):
        import torch
        from model import build_model  # del repositorio Kumo-Forecast (ver kumo_instalacion.md)
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        self.device = self.cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_model(model_name=self.cfg.model_name, forecast_horizon=HORIZON, seq_len=self.cfg.seq_len,
                                 head_dropout=self.cfg.head_dropout, weight_decay=self.cfg.weight_decay,
                                 freeze_encoder=True, freeze_embedder=True, freeze_head=False, device=self.device)
        self.init_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        return self

    def reset(self):
        """Vuelve a la cabeza sin entrenar (la del modelo base), para reentrenar desde cero en cada lote."""
        self.model.load_state_dict(self.init_state)

    def fit(self, X, M, Y, log=print) -> dict:
        import torch
        cfg, dev = self.cfg, self.device
        torch.manual_seed(cfg.seed)
        g = torch.Generator().manual_seed(cfg.seed)
        Xt, Mt, Yt = (torch.tensor(a) for a in (X, M, Y))
        n = len(Xt)
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        steps = max(1, cfg.epochs * ((n + cfg.batch_size - 1) // cfg.batch_size))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.3)
        use_amp = dev == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        self.model.train()
        t0, losses = time.perf_counter(), []
        for epoch in range(cfg.epochs):
            perm = torch.randperm(n, generator=g)
            tot = 0.0
            for b in range(0, n, cfg.batch_size):
                idx = perm[b:b + cfg.batch_size]
                x = Xt[idx].unsqueeze(1).to(dev)            # [B, 1 canal, L]
                m = Mt[idx].to(dev)
                y = Yt[idx].to(dev)
                obs = ~torch.isnan(y)                        # semanas sin stock: fuera de la pérdida
                with torch.autocast(device_type="cuda", enabled=use_amp):
                    out = self.model(x_enc=x, input_mask=m).forecast[:, 0, :]
                loss = ((out.float() - torch.nan_to_num(y)) ** 2)[obs].mean()
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot += float(loss) * len(idx)
            losses.append(tot / n)
            log(f"    época {epoch + 1}/{cfg.epochs}: MSE {losses[-1]:.3f}")
        return {"train_mse": losses, "seconds": time.perf_counter() - t0, "n": n}

    def predict(self, X, M) -> np.ndarray:
        import torch
        self.model.eval()
        out = []
        with torch.no_grad():
            for b in range(0, len(X), self.cfg.batch_size):
                x = torch.tensor(X[b:b + self.cfg.batch_size]).unsqueeze(1).to(self.device)
                m = torch.tensor(M[b:b + self.cfg.batch_size]).to(self.device)
                out.append(self.model(x_enc=x, input_mask=m).forecast[:, 0, :].float().cpu().numpy())
        return np.clip(np.concatenate(out), 0, None)


# ----------------------------------------------------------------------------- variantes
def forecast_table(head: KumoHead, mat: pd.DataFrame, origins) -> pd.DataFrame:
    X, M, _, keys = windows(mat, origins, head.cfg.seq_len, with_target=False)
    t0 = time.perf_counter()
    F = head.predict(X, M)
    secs = (time.perf_counter() - t0) / max(1, len(set(k[2] for k in keys)))
    out = pd.DataFrame(keys, columns=["Store", "Product", "week"])
    out[["f1", "f2", "f3"]] = F
    out["seconds"] = secs
    return out.astype({"Store": int, "Product": int})


def run(fe: pd.DataFrame, variant: str, cal_start: pd.Timestamp, cfg: KumoConfig | None = None,
        log=print) -> tuple[pd.DataFrame, list[dict]]:
    """Previsiones de todas las semanas de pedido (de `cal_start` al último lote) para `variant`
    ('congelado' o 'sistema'). Devuelve la tabla y un registro de cada entrenamiento de la cabeza."""
    from retail.pipeline import batches
    mat = demand_matrix(fe)
    head = KumoHead(cfg).build()
    stream = list(pd.date_range(C.STREAM_START, C.STREAM_END, freq="7D"))
    pre = [w for w in mat.columns if cal_start <= w < C.STREAM_START]
    parts, trainings = [], []

    def train(cutoff, label):
        head.reset()
        X, M, Y, _ = windows(mat, training_origins(mat, cutoff, head.cfg.train_stride), head.cfg.seq_len)
        log(f"  {variant}: cabeza «{label}» con {len(X):,} muestras (datos anteriores a {cutoff.date()})")
        info = head.fit(X, M, Y, log=log)
        trainings.append({"variant": variant, "head": label, "cutoff": cutoff, **info})

    # Semanas de pedido de 2022 (calibración y validación): cabeza entrenada antes de cal_start
    train(pd.Timestamp(cal_start), "validación")
    parts.append(forecast_table(head, mat, pre))
    if variant == "congelado":
        train(C.STREAM_START, "congelado")
        parts.append(forecast_table(head, mat, stream))
    elif variant == "sistema":
        for b in batches():
            train(b.start, f"lote {b.number}")
            parts.append(forecast_table(head, mat, b.weeks))
    else:
        raise ValueError(variant)
    return pd.concat(parts, ignore_index=True), trainings
