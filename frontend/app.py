"""Frontend para quien hace los pedidos cada lunes. Solo habla con la API: no carga modelos ni bases de datos."""
import os
from datetime import date, timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

from logic import add_risk, read_state

API = os.environ.get("API_URL", "http://localhost:9696")
GRAFANA = os.environ.get("GRAFANA_URL", "http://localhost:3000")
DATA = Path(os.environ.get("VN2_DATA", Path(__file__).resolve().parents[1] / "data" / "raw" / "vn2"))
STATE_FILE = DATA / "Week 0 - 2024-04-08 - Initial State.csv"
STATE_WEEK = date(2024, 4, 15)          # el estado es el del cierre del 08-04: se pide el lunes 15-04

st.set_page_config(page_title="VN2 · Reposición", page_icon="📦", layout="wide")


def api(method: str, path: str, **kw):
    try:
        r = requests.request(method, f"{API}{path}", timeout=120, **kw)
    except requests.ConnectionError:
        st.error(f"No se puede conectar con la API ({API}). ¿Está levantado el contenedor `api`?")
        st.stop()
    if r.status_code >= 400:
        st.error(f"La API respondió {r.status_code}: {r.json().get('detail', r.text)}")
        st.stop()
    return r.json()


@st.cache_data(ttl=600)
def series() -> pd.DataFrame:
    return pd.DataFrame(api("GET", "/series"))


@st.cache_data
def vn2_state() -> pd.DataFrame:
    return read_state(STATE_FILE)


def mondays(last: date, first: date = date(2023, 1, 2)) -> list[date]:
    return [first + timedelta(weeks=i) for i in range((last - first).days // 7 + 1)]


def pick_series(key: str) -> tuple[int, int]:
    s = series()
    c1, c2 = st.columns(2)
    store = c1.selectbox("Tienda", sorted(s["store"].unique()), key=f"{key}_store")
    product = c2.selectbox("Producto", sorted(s.loc[s["store"] == store, "product"]), key=f"{key}_product")
    return int(store), int(product)


# --- Cabecera: qué modelo está en producción -----------------------------------------------------------------
health = api("GET", "/health")
LAST = date.fromisoformat(health["last_week_available"])
st.title("📦 Reposición semanal")
if health["status"] != "ok":
    st.warning("La API está levantada pero aún no hay modelo @champion en MLflow.")
    st.stop()
st.caption(f"Modelo en producción: **v{health['version']}**, entrenado con datos hasta "
           f"**{health.get('trained_until') or '—'}** · Seguimiento del modelo en [Grafana]({GRAFANA})")


# --- Página 1 -------------------------------------------------------------------------------------------------
def page_order():
    st.header("Pedido de una referencia")
    store, product = pick_series("one")
    week = st.selectbox("Semana del pedido (lunes)", mondays(LAST)[::-1],
                        index=mondays(LAST)[::-1].index(STATE_WEEK), format_func=lambda d: d.strftime("%d-%m-%Y"))
    row = vn2_state().query("store == @store and product == @product")
    default = row.iloc[0] if not row.empty and week == STATE_WEEK else None
    c1, c2, c3 = st.columns(3)
    on_hand = c1.number_input("Stock en tienda", 0, value=int(default["on_hand"]) if default is not None else 0)
    t1 = c2.number_input("Llega esta semana", 0, value=int(default["in_transit_1"]) if default is not None else 0)
    t2 = c3.number_input("Llega la semana que viene", 0,
                         value=int(default["in_transit_2"]) if default is not None else 0)
    if default is not None:
        st.caption("Valores precargados: estado real de esa tienda al cierre del 08-04-2024.")
    if st.button("Calcular pedido", type="primary"):
        r = api("POST", "/order", json={"store": store, "product": product, "week": str(week),
                                        "on_hand": on_hand, "in_transit_1": t1, "in_transit_2": t2})
        arrival = week + timedelta(weeks=2)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Pedir", f"{r['order']} uds")
        c2.metric("Nivel objetivo", f"{r['target_level']:.0f} uds")
        c3.metric("Posición de inventario", f"{r['inventory_position']:.0f} uds")
        c4.metric("Demanda prevista (3 sem.)", f"{r['demand_3w_mean']:.1f} uds")
        st.info(f"El pedido llega el **{arrival:%d-%m-%Y}**. El nivel objetivo cubre esta semana y las dos "
                f"siguientes con un **{r['quantile_alpha']:.0%}** de probabilidad de no quedarse sin stock: "
                "es el percentil de menor coste en la validación de 2022, con una venta perdida a 1 € y "
                "0,20 € por unidad y semana en la estantería (lo que sobra suele quedarse más de una semana).")


# --- Página 2 -------------------------------------------------------------------------------------------------
def page_orders():
    st.header("Pedido semanal de todas las referencias")
    source = st.radio("Estado del inventario", ["Estado real de VN2 (cierre del 08-04-2024)", "Subir un CSV"],
                      horizontal=True)
    if source.startswith("Estado real"):
        state, week = vn2_state(), STATE_WEEK
    else:
        st.caption("Columnas: Store, Product, End Inventory, In Transit W+1, In Transit W+2 (formato de VN2).")
        f = st.file_uploader("CSV de inventario", type="csv")
        week = st.selectbox("Semana del pedido (lunes)", mondays(LAST)[::-1],
                            format_func=lambda d: d.strftime("%d-%m-%Y"))
        if f is None:
            return
        try:
            state = read_state(f)
        except ValueError as exc:
            st.error(str(exc))
            return
    r = api("POST", "/orders", json={"week": str(week), "stock": state.to_dict("records")})
    df = add_risk(pd.DataFrame(r["series"]))
    c1, c2, c3 = st.columns(3)
    c1.metric("Unidades a pedir", f"{df['order'].sum():,}".replace(",", "."))
    c2.metric("Referencias con pedido", f"{(df['order'] > 0).sum()} de {len(df)}")
    c3.metric("Riesgo alto de rotura", int((df["risk"] == "Alto").sum()),
              help="Cobertura menor de 2 semanas: el pedido de hoy llega tarde para evitar la rotura.")
    show = df.rename(columns={"store": "Tienda", "product": "Producto", "on_hand": "Stock",
                              "inventory_position": "Posición", "demand_mean": "Demanda/sem.",
                              "target_level": "Nivel objetivo", "order": "Pedido",
                              "coverage_weeks": "Cobertura (sem.)", "risk": "Riesgo"})
    cols = ["Riesgo", "Tienda", "Producto", "Stock", "Posición", "Demanda/sem.", "Cobertura (sem.)",
            "Nivel objetivo", "Pedido"]
    st.dataframe(show[cols], hide_index=True, width="stretch")
    st.download_button("Descargar pedido (CSV)", show[cols].to_csv(index=False).encode(),
                       f"pedido_{week}.csv", "text/csv")


# --- Página 3 -------------------------------------------------------------------------------------------------
def page_forecast():
    st.header("Previsión de una serie")
    store, product = pick_series("fc")
    weeks = mondays(LAST)
    start = st.select_slider("Prever desde", weeks, value=LAST - timedelta(weeks=6),
                             format_func=lambda d: d.strftime("%d-%m-%Y"))
    horizon = min(8, (LAST - start).days // 7 + 1)
    h = pd.DataFrame(api("GET", "/history", params={"store": store, "product": product})["weeks"])
    f = pd.DataFrame(api("GET", "/forecast", params={"store": store, "product": product, "week": str(start),
                                                     "horizon": horizon})["forecasts"])
    h["week"], f["week"] = pd.to_datetime(h["week"]), pd.to_datetime(f["week"])
    h = h[h["week"] >= pd.Timestamp(start - timedelta(weeks=52))]
    labels = {True: "Con stock", False: "Rotura (demanda desconocida)"}
    h["Semana"] = h["in_stock"].map(labels).fillna("Sin dato de stock")

    base = alt.Chart(h).encode(x=alt.X("week:T", title=None))
    sales = base.mark_line(color="#888").encode(y=alt.Y("sales:Q", title="Unidades por semana"))
    pts = base.mark_circle(size=50).encode(
        y="sales:Q", color=alt.Color("Semana:N", scale=alt.Scale(
            domain=["Con stock", "Rotura (demanda desconocida)", "Sin dato de stock"],
            range=["#888", "#d62728", "#bbb"]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[alt.Tooltip("week:T", title="Semana"), alt.Tooltip("sales:Q", title="Ventas"), "Semana:N"])
    fc = alt.Chart(f).mark_line(color="#ff7f0e", strokeDash=[6, 4], point=alt.OverlayMarkDef(color="#ff7f0e")).encode(
        x="week:T", y="demand:Q", tooltip=[alt.Tooltip("week:T", title="Semana"),
                                           alt.Tooltip("demand:Q", title="Previsión", format=".1f")])
    st.altair_chart((sales + pts + fc).properties(height=380), width="stretch")
    st.caption("Gris: ventas reales. Naranja: previsión de demanda media del modelo en producción. En las semanas "
               "en rojo la tienda se quedó sin stock: lo vendido es menor que la demanda real, y el modelo no "
               "las usa como si fueran demanda.")


pg = st.navigation([st.Page(page_order, title="Pedido de una referencia", icon="🧾"),
                    st.Page(page_orders, title="Pedido semanal", icon="📋"),
                    st.Page(page_forecast, title="Previsión", icon="📈")])
pg.run()
