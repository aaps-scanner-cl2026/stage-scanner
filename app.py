import hmac
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Stage Scanner Privado 0.3", layout="wide")
st.title("Stage Scanner 0.3 | Weinstein + SATA equivalente + EMA")
st.caption("Análisis heurístico, no SATA oficial ni recomendación de inversión. Señales basadas en velas cerradas.")
try:
    password = str(st.secrets.get("SCANNER_PASSWORD", ""))
except Exception:
    password = ""
if not password:
    st.error("Configura SCANNER_PASSWORD en Streamlit Secrets.")
    st.stop()
entered = st.text_input("Clave privada", type="password")
if not entered:
    st.stop()
if not hmac.compare_digest(entered, password):
    st.error("Contraseña incorrecta.")
    st.stop()

DEFAULT = "AAPL,MSFT,NVDA,AMZN,META,GOOGL,TSLA,AMD,AVGO,COST,PLTR,UBER,SPY,QQQ,XLF,XLK"
st.sidebar.header("Universo y parámetros")
raw = st.sidebar.text_area("Tickers (separados por coma)", DEFAULT, height=110)
min_price = st.sidebar.number_input("Precio mínimo USD", min_value=0.0, value=5.0)
min_vol = st.sidebar.number_input("Volumen semanal promedio mínimo", min_value=0, value=1000000, step=100000)
lookback = st.sidebar.slider("Resistencia (semanas)", 12, 52, 26)
extension = st.sidebar.slider("Alerta extensión MM30 (%)", 5, 50, 20)
sata_window = st.sidebar.slider("Cruce SATA reciente (semanas)", 1, 12, 4)
ema_window = st.sidebar.slider("Cruce EMA reciente (sesiones)", 1, 30, 10)
only_double = st.sidebar.checkbox("Solo doble cruce alcista", False)
only_closed = st.sidebar.checkbox("Usar solo velas cerradas", True, disabled=True, help="Siempre se excluyen períodos aún abiertos")
run = st.sidebar.button("Actualizar análisis", type="primary")

@st.cache_data(ttl=86400, show_spinner=False)
def fetch(symbols):
    weekly, daily, errors = {}, {}, []
    for sym in symbols:
        try:
            # 1d permite construir semanas completas desde los mismos precios ajustados.
            df = yf.download(sym, period="5y", interval="1d", auto_adjust=True, progress=False, threads=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().sort_index()
            if df.empty:
                raise ValueError("Sin datos")
            idx = pd.DatetimeIndex(df.index)
            if idx.tz is not None:
                idx = idx.tz_convert("America/New_York").tz_localize(None)
            df.index = idx.normalize()
            # Excluir el día actual de Nueva York, incluso si el mercado ya cerró: criterio conservador.
            ny_today = pd.Timestamp.now(tz="America/New_York").date()
            df = df[df.index.date < ny_today]
            if len(df) < 260:
                raise ValueError("Historial diario insuficiente")
            # W-FRI: semanas finalizadas el viernes. Excluir semana en curso.
            w = df.resample("W-FRI").agg({"Open":"first", "High":"max", "Low":"min", "Close":"last", "Volume":"sum"}).dropna()
            current_friday = pd.Timestamp(ny_today) + pd.Timedelta(days=(4 - pd.Timestamp(ny_today).weekday()) % 7)
            w = w[w.index < current_friday]
            if len(w) < 65:
                raise ValueError("Historial semanal insuficiente")
            daily[sym], weekly[sym] = df, w
        except Exception as exc:
            errors.append(f"{sym}: {str(exc)[:70]}")
    return weekly, daily, errors

def last_cross_up(series, threshold=None, other=None):
    if threshold is not None:
        crossed = (series > threshold) & (series.shift(1) <= threshold)
    else:
        crossed = (series > other) & (series.shift(1) <= other.shift(1))
    hits = np.flatnonzero(crossed.fillna(False).to_numpy())
    return int(len(series) - 1 - hits[-1]) if len(hits) else None

def evaluate(sym, w, d, bench, weeks, ext, sw, ew):
    c, v = w.Close.astype(float), w.Volume.astype(float)
    ma = c.rolling(30).mean()
    if len(c) < 65 or ma.iloc[-9] <= 0:
        return None
    price, avg = float(c.iloc[-1]), float(ma.iloc[-1])
    slope = (avg / float(ma.iloc[-5]) - 1) * 100
    prev_slope = (float(ma.iloc[-5]) / float(ma.iloc[-9]) - 1) * 100
    distance = (price / avg - 1) * 100
    resistance = float(w.High.shift(1).tail(weeks).max())
    volbase = v.shift(1).rolling(10).mean()
    volratio = float(v.iloc[-1] / volbase.iloc[-1]) if volbase.iloc[-1] > 0 else 0
    aligned = pd.concat([c.rename("stock"), bench.Close.astype(float).rename("benchmark")], axis=1, join="inner").dropna()
    if len(aligned) < 60 or (aligned.benchmark <= 0).any():
        return None
    rs = aligned.stock / aligned.benchmark
    rs_ma = rs.rolling(26).mean()
    strength = (float(rs.iloc[-1] / rs_ma.iloc[-1]) - 1) * 100
    old_strength = (float(rs.iloc[-5] / rs_ma.iloc[-5]) - 1) * 100
    momentum = (price / float(c.iloc[-13]) - 1) * 100
    high52 = float(w.High.tail(52).max())
    # Reproduce los 10 criterios heurísticos de 0.2 para cada semana.
    bench_aligned = bench.Close.reindex(c.index).ffill()
    r = c / bench_aligned
    rma = r.rolling(26).mean()
    rs_series = (r / rma - 1) * 100
    ma_slope = (ma / ma.shift(4) - 1) * 100
    prev_ma_slope = (ma.shift(4) / ma.shift(8) - 1) * 100
    resistance_series = w.High.shift(1).rolling(weeks).max()
    vol_avg = v.shift(1).rolling(10).mean()
    checks = {
        "Precio sobre MM30": c > ma,
        "MM30 ascendente": ma_slope > 0,
        "MM30 acelerando": ma_slope > prev_ma_slope,
        "RS Mansfield positiva": rs_series > 0,
        "RS mejorando (4 semanas)": rs_series > rs_series.shift(4),
        "Momentum 12 semanas positivo": c > c.shift(12),
        "Volumen semanal sobre promedio": v > vol_avg,
        "Cerca de máximo de 52 semanas": c >= w.High.rolling(52).max() * 0.85,
        "Cerca de resistencia": c >= resistance_series * 0.95,
        "Ruptura de resistencia": c > resistance_series,
    }
    sata = pd.DataFrame(checks).fillna(False).astype(int).sum(axis=1)
    sata_age = last_cross_up(sata, threshold=6)
    sata_recent = sata_age is not None and sata_age < sw
    # Cruce sobre 6 significa pasar desde <=6 a >6. Ajustable si se prefiere >=6.
    dc = d.Close.astype(float)
    ema21 = dc.ewm(span=21, adjust=False, min_periods=21).mean()
    ema50 = dc.ewm(span=50, adjust=False, min_periods=50).mean()
    ema_age = last_cross_up(ema21, other=ema50)
    ema_recent = ema_age is not None and ema_age < ew
    ema_up = bool(ema21.iloc[-1] > ema50.iloc[-1])
    score = int(sata.iloc[-1])
    breakout = price > resistance
    confirmed_trend = price > avg and slope > 0 and strength > 0 and score >= 7
    early = price >= resistance * 0.90 and price <= resistance * 1.03 and slope > -0.5 and strength > -3 and score >= 5
    category = "Etapa 2 confirmada" if confirmed_trend else ("Inicio de Etapa 2" if early else "Sin señal")
    if distance > ext:
        category = "Sobreextendida"
    if sata_recent and ema_recent:
        confluence = "⭐⭐⭐ Doble cruce"
    elif score > 6 and ema_up:
        confluence = "⭐⭐ Alcista"
    elif sata_recent or ema_recent:
        confluence = "⭐ Vigilancia"
    else:
        confluence = "Sin confluencia"
    # Stop heurístico: menor entre MM30 y mínimo de las últimas 5 semanas.
    # Activación: máximo previo de resistencia + 0,1%; objetivo: 2R (supuesto explícito).
    activation = resistance * 1.001
    stop = min(avg, float(w.Low.tail(5).min()))
    risk = (activation - stop) / activation * 100 if activation > stop > 0 else np.nan
    target = activation + 2 * (activation - stop) if np.isfinite(risk) else np.nan
    br = (target - activation) / (activation - stop) if np.isfinite(risk) else np.nan
    entry_checks = {
        "Precio sobre MM30": price > avg,
        "Pendiente MM30 positiva": slope > 0,
        "Mansfield RS positiva": strength > 0,
        "SATA equivalente >= 7/10": score >= 7,
        "Ruptura de resistencia 26 semanas": breakout,
        "Volumen relativo >= 1.5": volratio >= 1.5,
        "Distancia MM30 <= 15%": distance <= 15,
    }
    fulfilled = sum(bool(x) for x in entry_checks.values())
    entry_confirmed = fulfilled == 7 and np.isfinite(risk)
    if distance > 15:
        signal = "🔵 Esperar retroceso"
    elif entry_confirmed:
        signal = "🟢 Entrada confirmada"
    elif early and not breakout:
        signal = "🟠 Esperar ruptura"
    elif confirmed_trend or sata_recent or ema_recent:
        signal = "🟡 Entrada en vigilancia"
    else:
        signal = "🔴 Sin entrada"
    group = "A · Confirmadas" if entry_confirmed else ("C · Formación" if sata_recent or ema_recent else ("B · Próximas" if signal.startswith(("🟡", "🟠")) else "D · Esperar"))
    alerts = []
    if bool(c.iloc[-1] > ma.iloc[-1] and c.iloc[-2] <= ma.iloc[-2]) or any(bool(c.iloc[-i] > ma.iloc[-i] and c.iloc[-i-1] <= ma.iloc[-i-1]) for i in (1,2,3,4)):
        if slope > 0: alerts.append("Cruce MM30 reciente")
    if breakout and volratio > 1: alerts.append("Ruptura con volumen")
    if distance > ext: alerts.append("Sobreextendida")
    detail = {
        "Ticker": sym, "Grupo": group, "Clasificación": category, "SATA equivalente /10": score,
        "SATA semanas desde cruce": sata_age, "EMA sesiones desde cruce": ema_age,
        "EMA21 USD": round(float(ema21.iloc[-1]), 2), "EMA50 USD": round(float(ema50.iloc[-1]), 2),
        "MM30 USD": round(avg, 2), "Pendiente MM30 %": round(slope, 2),
        "Mansfield RS %": round(strength, 2), "Volumen / promedio": round(volratio, 2),
        "Resistencia 26s USD": round(resistance, 2), "Ruptura resistencia": breakout,
        "Stop técnico USD": round(stop, 2), "Riesgo %": round(risk, 2) if np.isfinite(risk) else None,
        "Objetivo técnico USD": round(target, 2) if np.isfinite(target) else None,
        "Momentum 12 sem %": round(momentum, 2), "Alertas": ", ".join(alerts) if alerts else "Sin alerta",
        "Criterios SATA": {k: bool(s.iloc[-1]) for k, s in checks.items()},
        "Criterios de entrada": entry_checks, "Criterios cumplidos": f"{fulfilled}/7",
        "Cierre semanal": str(w.index[-1].date()), "Cierre diario": str(d.index[-1].date()),
    }
    row = {
        "Símbolo": sym, "Precio USD": round(price, 2), "Weinstein": category,
        "SATA semanal": f"{score}/10" + (" 🟢 Cruce" if sata_recent else (" 🟡 >6" if score > 6 else "")),
        "EMA 21/50 diaria": "🟢 Cruce" if ema_recent else ("🟡 Alcista" if ema_up else "🔴 Bajista"),
        "Confluencia": confluence, "Distancia MM30 %": round(distance, 2),
        "Señal de entrada": signal, "Criterios cumplidos": ("🟢" if fulfilled == 7 else "🟡" if fulfilled >= 5 else "🟠" if fulfilled >= 3 else "🔴") + f" {fulfilled}/7", "Activación USD": round(activation, 2),
        "Beneficio/Riesgo": round(br, 2) if np.isfinite(br) else None,
    }
    return row, detail, sata_recent and ema_recent

st.info("Universo manual: pega tickers de NYSE, Nasdaq y ETF. El listado automático completo de las bolsas requiere una fuente adicional de símbolos; no se simula.")
if run:
    symbols = list(dict.fromkeys(x.strip().upper() for x in raw.replace("\n", ",").split(",") if x.strip()))
    if not symbols:
        st.error("Ingresa al menos un ticker.")
        st.stop()
    if len(symbols) > 100:
        st.warning("Se procesan los primeros 100 símbolos por ejecución; usa lotes para universos mayores.")
        symbols = symbols[:100]
    with st.spinner("Descargando precios diarios y preparando semanas cerradas..."):
        weekly, daily, errors = fetch(tuple(dict.fromkeys(symbols + ["SPY"])))
    if "SPY" not in weekly:
        st.error("No se pudo obtener SPY como referencia.")
        st.stop()
    rows, details, doubles = [], {}, set()
    for sym in symbols:
        if sym not in weekly: continue
        try:
            output = evaluate(sym, weekly[sym], daily[sym], weekly["SPY"], lookback, extension, sata_window, ema_window)
            if output:
                row, detail, double = output
                if row["Precio USD"] >= min_price and weekly[sym].Volume.tail(10).mean() >= min_vol:
                    rows.append(row)
                    details[sym] = detail
                    if double: doubles.add(sym)
        except Exception as exc:
            errors.append(f"{sym}: error de cálculo ({str(exc)[:70]})")
    if not rows:
        st.warning("No hay resultados con los filtros actuales.")
    else:
        result = pd.DataFrame(rows)
        result["Puntuación"] = result["Símbolo"].map(lambda s: details[s]["SATA equivalente /10"])
        result["RS"] = result["Símbolo"].map(lambda s: details[s]["Mansfield RS %"])
        result = result.sort_values(["Puntuación", "RS"], ascending=False).drop(columns=["Puntuación", "RS"])
        if only_double:
            result = result[result["Símbolo"].isin(doubles)]
        st.metric("Instrumentos mostrados", len(result))
        tabs = st.tabs(["🏆 Ranking general", "⭐ Cruces SATA + EMA", "🟢 Entradas confirmadas", "🔍 Análisis individual", "📅 Historial semanal"])
        with tabs[0]:
            for group in ["A · Confirmadas", "B · Próximas", "C · Formación", "D · Esperar"]:
                syms = [s for s in result["Símbolo"] if details[s]["Grupo"] == group]
                with st.expander(f"{group} ({len(syms)})", expanded=(group == "A · Confirmadas")):
                    st.dataframe(result[result["Símbolo"].isin(syms)].head(50), use_container_width=True, hide_index=True)
            st.download_button("Descargar ranking CSV", result.to_csv(index=False).encode("utf-8-sig"), "stage_scanner_03.csv", "text/csv")
        with tabs[1]:
            st.dataframe(result[result["Símbolo"].isin(doubles)].head(50), use_container_width=True, hide_index=True)
        with tabs[2]:
            syms = [s for s in result["Símbolo"] if details[s]["Grupo"] == "A · Confirmadas"]
            st.dataframe(result[result["Símbolo"].isin(syms)].head(50), use_container_width=True, hide_index=True)
        with tabs[3]:
            if len(result):
                selected = st.selectbox("Selecciona un instrumento", result["Símbolo"].tolist())
                detail = details[selected]
                st.write({k:v for k,v in detail.items() if k not in ("Criterios SATA", "Criterios de entrada")})
                st.subheader("Los 7 criterios de entrada")
                st.write({k: "✅ Cumple" if v else "❌ Pendiente" for k,v in detail["Criterios de entrada"].items()})
                st.subheader("Los 10 criterios del SATA equivalente")
                st.write({k: "Cumple" if v else "No cumple" for k,v in detail["Criterios SATA"].items()})
                st.caption("Activación: resistencia previa +0,1%. Stop: menor entre MM30 y mínimo de 5 semanas. Objetivo ilustrativo: 2R; B/R resultante es 2 por construcción, no una proyección independiente.")
        with tabs[4]:
            st.warning("Historial persistente de cuatro semanas pendiente de configurar almacenamiento externo. La caché y los CSV descargados no constituyen un historial compartido permanente.")
            st.download_button("Guardar fotografía semanal CSV", result.to_csv(index=False).encode("utf-8-sig"), f"scanner_{datetime.now(timezone.utc).date()}.csv", "text/csv")
    if errors:
        with st.expander(f"Instrumentos sin datos o con errores ({len(errors)})"):
            st.write(errors)
    st.caption("Datos Yahoo Finance/yfinance; pueden estar retrasados o incompletos. Los cruces se calculan con cierres históricos; comprobar en el gráfico antes de operar.")
else:
    st.info("Ingresa símbolos y pulsa «Actualizar análisis». La versión 0.3 admite lotes de hasta 100 símbolos.")
    st.caption("Conserva tu versión 0.2 como respaldo. La contraseña continúa en Streamlit Secrets.")
