import hmac
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Stage Scanner Privado 0.2", layout="wide")
st.title("Stage Scanner | Weinstein + SATA equivalente")
st.caption("Indicador heurístico propio, no SATA oficial. Datos de Yahoo Finance mediante yfinance.")

try:
    password = str(st.secrets.get("SCANNER_PASSWORD", ""))
except Exception:
    password = ""
if not password:
    st.error("Acceso bloqueado: configura SCANNER_PASSWORD en Streamlit Secrets.")
    st.stop()
entered = st.text_input("Clave privada", type="password")
if not entered:
    st.stop()
if not hmac.compare_digest(entered, password):
    st.error("Contraseña incorrecta.")
    st.stop()

st.sidebar.header("Universo de acciones y ETF")
raw = st.sidebar.text_area("Tickers separados por coma", "AAPL,MSFT,NVDA,AMZN,META,GOOGL,TSLA,AMD,AVGO,COST,PLTR,UBER,SPY,QQQ,XLF,XLK", height=140)
min_price = st.sidebar.number_input("Precio mínimo (USD)", min_value=0.0, value=5.0)
min_vol = st.sidebar.number_input("Volumen promedio semanal mínimo", min_value=0, value=1000000, step=100000)
lookback = st.sidebar.slider("Semanas para resistencia", 12, 52, 26)
extended_threshold = st.sidebar.slider("Alerta de extensión sobre MM30 (%)", 5, 50, 20)
run = st.sidebar.button("Actualizar análisis", type="primary")

@st.cache_data(ttl=86400, show_spinner=False)
def fetch(symbols):
    result, errors = {}, []
    for symbol in symbols:
        try:
            df = yf.download(symbol, period="3y", interval="1wk", auto_adjust=True, progress=False, threads=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().sort_index()
            if len(df) >= 45:
                result[symbol] = df
            else:
                errors.append(symbol)
        except Exception:
            errors.append(symbol)
    return result, errors

def evaluate(symbol, df, bench, weeks, extension):
    c, v = df["Close"].astype(float), df["Volume"].astype(float)
    ma = c.rolling(30).mean()
    if len(c) < 45 or pd.isna(ma.iloc[-9]) or ma.iloc[-5] <= 0:
        return None
    price, avg = float(c.iloc[-1]), float(ma.iloc[-1])
    slope = (avg / float(ma.iloc[-5]) - 1) * 100
    prev_slope = (float(ma.iloc[-5]) / float(ma.iloc[-9]) - 1) * 100
    distance_ma = (price / avg - 1) * 100 if avg > 0 else 0
    resistance = float(df["High"].shift(1).tail(weeks).max())
    avgvol = float(v.tail(10).mean())
    volratio = float(v.iloc[-1] / avgvol) if avgvol > 0 else 0
    aligned = pd.concat([c.rename("stock"), bench["Close"].astype(float).rename("benchmark")], axis=1, join="inner").dropna()
    if len(aligned) < 35 or (aligned["benchmark"] <= 0).any():
        return None
    rs = aligned["stock"] / aligned["benchmark"]
    rs_ma = rs.rolling(26).mean()
    if pd.isna(rs_ma.iloc[-5]) or rs_ma.iloc[-1] <= 0 or rs_ma.iloc[-5] <= 0:
        return None
    strength = (float(rs.iloc[-1] / rs_ma.iloc[-1]) - 1) * 100
    old_strength = (float(rs.iloc[-5] / rs_ma.iloc[-5]) - 1) * 100
    momentum = (price / float(c.iloc[-13]) - 1) * 100
    high52 = float(df["High"].tail(52).max())
    cross = bool(c.iloc[-1] > ma.iloc[-1] and c.iloc[-2] <= ma.iloc[-2])
    recent_cross = any(bool(c.iloc[-i] > ma.iloc[-i] and c.iloc[-i-1] <= ma.iloc[-i-1]) for i in (1, 2, 3, 4))
    breakout = price > resistance
    checks = {
        "Precio sobre MM30": price > avg,
        "MM30 ascendente": slope > 0,
        "MM30 acelerando": slope > prev_slope,
        "RS Mansfield positiva": strength > 0,
        "RS mejorando (4 semanas)": strength > old_strength,
        "Momentum 12 semanas positivo": momentum > 0,
        "Volumen semanal sobre promedio": volratio > 1,
        "Cerca de máximo de 52 semanas": price >= high52 * 0.85,
        "Cerca de resistencia": price >= resistance * 0.95,
        "Ruptura de resistencia": breakout,
    }
    score = sum(checks.values())
    early = (price >= resistance * 0.90 and price <= resistance * 1.03 and slope > -0.5 and strength > -3 and score >= 5)
    confirmed = price > avg and slope > 0 and strength > 0 and score >= 7
    category = "Etapa 2 confirmada" if confirmed else ("Inicio de Etapa 2" if early else "Sin señal")
    alerts = []
    if recent_cross and slope > 0:
        alerts.append("Cruce MM30 reciente")
    if breakout and volratio > 1:
        alerts.append("Ruptura con volumen")
    if distance_ma > extension:
        alerts.append("Sobreextendida")
    row = {
        "Ticker": symbol, "Clasificación": category, "SATA equivalente /10": score,
        "Precio USD": round(price, 2), "MM30 USD": round(avg, 2),
        "Distancia MM30 %": round(distance_ma, 2), "Pendiente MM30 %": round(slope, 2),
        "Mansfield RS %": round(strength, 2), "Volumen / promedio": round(volratio, 2),
        "Dist. resistencia %": round((price / resistance - 1) * 100, 2) if resistance else 0,
        "Momentum 12 sem %": round(momentum, 2), "Cruce esta semana": "Sí" if cross else "No",
        "Alertas": ", ".join(alerts) if alerts else "Sin alerta",
    }
    return row, checks

if run:
    symbols = list(dict.fromkeys(x.strip().upper() for x in raw.replace("\n", ",").split(",") if x.strip()))
    if not symbols:
        st.error("Ingresa al menos un ticker.")
    else:
        if len(symbols) > 100:
            st.warning("Se analizarán solamente los primeros 100 símbolos.")
            symbols = symbols[:100]
        with st.spinner("Consultando datos semanales..."):
            data, missing = fetch(tuple(dict.fromkeys(symbols + ["SPY"])))
        if "SPY" not in data:
            st.error("No se pudo obtener SPY como benchmark. Intenta nuevamente más tarde.")
        else:
            rows, details = [], {}
            for symbol in symbols:
                if symbol not in data:
                    continue
                evaluated = evaluate(symbol, data[symbol], data["SPY"], lookback, extended_threshold)
                if evaluated:
                    row, checks = evaluated
                    if row["Precio USD"] >= min_price and float(data[symbol]["Volume"].tail(10).mean()) >= min_vol:
                        rows.append(row)
                        details[symbol] = checks
            if not rows:
                st.warning("No hay resultados con los filtros actuales.")
            else:
                results = pd.DataFrame(rows).sort_values(["SATA equivalente /10", "Mansfield RS %"], ascending=False)
                st.metric("Instrumentos evaluados que pasan filtros", len(results))
                tabs = st.tabs(["A · Inicio de Etapa 2", "B · Etapa 2 confirmada", "Todas y alertas"])
                for tab, label in zip(tabs, ["Inicio de Etapa 2", "Etapa 2 confirmada", None]):
                    with tab:
                        view = results if label is None else results[results["Clasificación"] == label]
                        st.dataframe(view.head(50) if label else view, use_container_width=True, hide_index=True)
                        st.download_button("Descargar CSV", view.to_csv(index=False).encode("utf-8-sig"), file_name=("todas" if label is None else label.replace(" ", "_")) + ".csv", mime="text/csv", key=str(label))
                with st.expander("Detalle de los 10 criterios de puntuación"):
                    selected = st.selectbox("Ticker", list(details))
                    st.write({k: "Cumple" if value else "No cumple" for k, value in details[selected].items()})
            if missing:
                st.info("Sin datos suficientes: " + ", ".join(missing))
            st.caption("Señales heurísticas, no recomendaciones de inversión. Revisar gráficos y riesgos.")
else:
    st.info("Ingresa símbolos y pulsa «Actualizar análisis». Esta versión analiza hasta 100 acciones o ETF por ejecución.")
    st.caption("Pendiente MM30: cambio de la media en cuatro semanas. Distancia MM30: diferencia porcentual del precio respecto a la media.")
