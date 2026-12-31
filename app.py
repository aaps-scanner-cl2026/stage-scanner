import os
import math
import pandas as pd
import numpy as np
import streamlit as st
import yfinance as yf

st.set_page_config(page_title='Stage Scanner Privado', layout='wide')
st.title('Stage Scanner | Weinstein + SATA equivalente')
st.caption('Uso personal. Indicador propio, NO es el SATA oficial de Stage Analysis. Datos de Yahoo Finance mediante yfinance, servicio no oficial.')
# Protección de acceso al escáner
try:
    password = st.secrets.get("SCANNER_PASSWORD", "")
except Exception:
    password = ""

if not password:
    st.error("Acceso bloqueado: falta configurar la contraseña.")
    st.stop()

entered = st.text_input("Clave privada", type="password")

if not entered:
    st.stop()

import hmac

if not hmac.compare_digest(entered, password):
    st.error("Contraseña incorrecta.")
    st.stop()

st.sidebar.header('Universo de acciones')
st.sidebar.caption('Introduce tickers NYSE/Nasdaq separados por coma. No se afirma cobertura total del mercado.')
tickers_text = st.sidebar.text_area('Tickers', 'AAPL,MSFT,NVDA,AMZN,META,GOOGL,TSLA,AMD,AVGO,COST,PLTR,UBER', height=130)
min_price = st.sidebar.number_input('Precio mínimo (USD)', min_value=0.0, value=5.0)
min_vol = st.sidebar.number_input('Volumen promedio semanal mínimo', min_value=0, value=1000000, step=100000)
lookback = st.sidebar.slider('Semanas para resistencia', 12, 52, 26)
run = st.sidebar.button('Actualizar análisis', type='primary')

@st.cache_data(ttl=86400, show_spinner=False)
def fetch(tickers):
    out = {}
    for t in tickers:
        try:
            df = yf.download(t, period='3y', interval='1wk', auto_adjust=True, progress=False, threads=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[['Open','High','Low','Close','Volume']].dropna()
            if len(df) >= 45:
                out[t] = df
        except Exception:
            pass
    return out

def evaluate(t, df, bench, resistance_weeks):
    c, v = df.Close.astype(float), df.Volume.astype(float)
    ma = c.rolling(30).mean()
    if len(c) < 45 or pd.isna(ma.iloc[-5]):
        return None
    price = float(c.iloc[-1]); avg = float(ma.iloc[-1]); slope = (avg / float(ma.iloc[-5]) - 1)*100
    resistance = float(df.High.shift(1).tail(resistance_weeks).max())
    avgvol = float(v.tail(10).mean()); volratio = float(v.iloc[-1]/avgvol) if avgvol else 0
    # Benchmark dates are aligned to avoid comparing mismatched weeks.
    aligned = pd.concat([c.rename('stock'), bench.Close.rename('benchmark')], axis=1, join='inner').dropna()
    if len(aligned) < 35: return None
    rs = aligned['stock']/aligned['benchmark']
    rs_ma = rs.rolling(26).mean()
    rs_strength = (float(rs.iloc[-1]/rs_ma.iloc[-1])-1)*100
    mom = (price/float(c.iloc[-13])-1)*100
    high52 = float(df.High.tail(52).max())
    # Ten transparent binary criteria, inspired by public Stage Analysis concepts, NOT official SATA formula.
    checks = {
        'Precio sobre MM30': price > avg,
        'MM30 ascendente': slope > 0,
        'MM30 acelerando': slope > (float(ma.iloc[-5]/ma.iloc[-9])-1)*100,
        'RS Mansfield positiva': rs_strength > 0,
        'RS mejorando (4 sem)': rs_strength > (float(rs.iloc[-5]/rs_ma.iloc[-5])-1)*100,
        'Momentum 12 sem positivo': mom > 0,
        'Volumen sobre promedio': volratio > 1,
        'Precio cerca de máximos 52 sem': price >= high52*.85,
        'Precio cerca de resistencia': price >= resistance*.95,
        'Ruptura de resistencia': price > resistance,
    }
    score = sum(checks.values())
    dist = (price/resistance-1)*100 if resistance else 0
    early = price >= resistance*.90 and price <= resistance*1.03 and slope > -.5 and rs_strength > -3 and score >= 5
    confirmed = price > avg and slope > 0 and rs_strength > 0 and score >= 7
    category = 'Etapa 2 confirmada' if confirmed else ('Inicio de Etapa 2' if early else 'Sin señal')
    return {'Ticker':t,'Clasificación':category,'SATA equivalente /10':score,'Precio USD':round(price,2),'MM30 USD':round(avg,2),'Pendiente MM30 %':round(slope,2),'Mansfield RS %':round(rs_strength,2),'Volumen / promedio':round(volratio,2),'Dist. resistencia %':round(dist,2),'Momentum 12 sem %':round(mom,2)}, checks

if run:
    symbols = list(dict.fromkeys(x.strip().upper() for x in tickers_text.replace('\n',',').split(',') if x.strip()))[:100]
    if not symbols:
        st.error('Ingresa al menos un ticker.')
    else:
        with st.spinner('Descargando y evaluando datos semanales...'):
            data = fetch(tuple(symbols+['SPY']))
            bench = data.get('SPY')
            if bench is None:
                st.error('No fue posible obtener el benchmark SPY. Intenta más tarde.')
            else:
                rows=[]; details={}
                for t in symbols:
                    if t not in data: continue
                    result=evaluate(t,data[t],bench,lookback)
                    if result:
                        row, checks=result
                        if row['Precio USD'] >= min_price and float(data[t].Volume.tail(10).mean()) >= min_vol:
                            rows.append(row); details[t]=checks
                if not rows:
                    st.warning('No se obtuvieron resultados con estos filtros. Revisa conexión, símbolos y mínimos.')
                else:
                    result_df=pd.DataFrame(rows)
                    a,b=st.tabs(['A · Inicio de Etapa 2','B · Etapa 2 confirmada'])
                    for tab,label in [(a,'Inicio de Etapa 2'),(b,'Etapa 2 confirmada')]:
                        with tab:
                            view=result_df[result_df['Clasificación']==label].sort_values('SATA equivalente /10',ascending=False)
                            st.dataframe(view, use_container_width=True, hide_index=True)
                            st.download_button('Descargar CSV',view.to_csv(index=False).encode('utf-8'),file_name=('inicio' if label.startswith('Inicio') else 'confirmada')+'.csv',mime='text/csv')
                    with st.expander('Todas las acciones y explicación de puntajes'):
                        st.dataframe(result_df.sort_values('SATA equivalente /10',ascending=False),use_container_width=True,hide_index=True)
                        selected=st.selectbox('Detalle del ticker',list(details))
                        st.write({k:('Cumple' if v else 'No cumple') for k,v in details[selected].items()})
                    missing=[t for t in symbols if t not in data]
                    if missing: st.info('Sin datos suficientes: '+', '.join(missing))
                    st.caption('Clasificación heurística: las etapas no pueden determinarse con certeza absoluta. Revisar gráficos y riesgos antes de invertir.')
else:
    st.info('Ingresa los tickers y pulsa «Actualizar análisis». La aplicación consulta precios reales cuando se ejecuta; no contiene resultados simulados.')
    st.markdown('**Importante:** para escanear automáticamente *todo* NYSE/Nasdaq se requiere un listado actualizado de símbolos, ejecución por lotes y una fuente de datos que permita ese volumen. Esta versión inicial analiza hasta 100 tickers por ejecución.')
