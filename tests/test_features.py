"""Sin fuga de información: ninguna variable puede usar ventas más recientes que t-3."""
import pandas as pd

from retail import config as C
from retail.data import load_clean
from retail.features import build_features, feature_columns


def test_features_do_not_see_last_3_weeks():
    df = load_clean()
    s = df[(df["Store"] == df["Store"].iloc[0]) & (df["Product"] == df["Product"].iloc[0])].copy()
    base = build_features(s)
    w = s["week"].iloc[60]
    changed = s.copy()
    changed.loc[changed["week"] == w, ["sales", "demand_obs"]] += 1000   # una venta absurda en la semana w
    after = build_features(changed)
    cols = [c for c in feature_columns(base) if c not in C.HIERARCHY]
    early = base["week"] < w + pd.Timedelta(weeks=C.MIN_LAG)
    # Hasta la semana w+2 las variables no pueden haber cambiado; en w+3 sí (lag_3)
    pd.testing.assert_frame_equal(base.loc[early, cols].reset_index(drop=True),
                                  after.loc[early, cols].reset_index(drop=True))
    assert not base.loc[base["week"] == w + pd.Timedelta(weeks=3), "lag_3"].equals(
        after.loc[after["week"] == w + pd.Timedelta(weeks=3), "lag_3"])


def test_target_is_not_a_feature():
    df = load_clean()
    fe = build_features(df[df["Store"] == df["Store"].iloc[0]])
    assert not {"y3", "demand_obs", "sales", "in_stock"} & set(feature_columns(fe))
