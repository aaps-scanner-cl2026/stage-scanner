import hmac
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title='Stage Scanner Privado 0.3', layout='wide')
st.title('Stage Scanner 0.3 | Weinstein + SATA equivalente + EMA')
st.caption('SATA heurístico propio, no indicador oficial. Datos Yahoo Finance. Solo velas cerradas.')
try:
    secret = str(st.secrets.get('SCANNER_PASSWORD', ''))
except Exception:
    secret = ''
if not secret:
    st.error('Configura SCANNER_PASSWORD en Streamlit Secrets.')
    st.stop()
entered = st.text_input('Clave privada', type='password')
if not entered:
    st.stop()
if not hmac.compare_digest(entered, secret):
    st.error('Contraseña incorrecta')
    st.stop()

st.sidebar.header('Universo y parámetros')
raw = st.sidebar.text_area('Tickers (separados por coma)', 'AAPL,MSFT,NVDA,AMZN,META,GOOGL,TSLA,AMD,AVGO,COST,PLTR,UBER,SPY,QQQ,XLF,XLK', height=110)
min_price = st.sidebar.number_input('Precio mínimo USD', min_value=0.0, value=5.0)
min_vol = st.sidebar.number_input('Volumen semanal promedio mínimo', min_value=0, value=1000000, step=100000)
lookback = st.sidebar.slider('Resistencia (semanas)', 12, 52, 26)
extension = st.sidebar.slider('Límite de extensión MM30 (%)', 5, 50, 15)
sata_window = st.sidebar.slider('Cruce SATA reciente (semanas)', 1, 12, 4)
ema_window = st.sidebar.slider('Cruce EMA reciente (sesiones)', 1, 30, 3)
only_double = st.sidebar.checkbox('Solo doble cruce alcista')
st.sidebar.checkbox('Usar solo velas cerradas', value=True, disabled=True)
run = st.sidebar.button('Actualizar análisis', type='primary')

@st.cache_data(ttl=86400, show_spinner=False)
def fetch(symbols):
    weekly, daily, errors = {}, {}, []
    today = pd.Timestamp.now(tz='America/New_York').date()
    this_week = pd.Timestamp(today).to_period('W-SUN').start_time
    for sym in symbols:
        try:
            d = yf.download(sym, period='5y', interval='1d', auto_adjust=True, progress=False, threads=False)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            d = d[['Open', 'High', 'Low', 'Close', 'Volume']].dropna().sort_index()
            idx = pd.DatetimeIndex(d.index)
            if idx.tz is not None:
                idx = idx.tz_convert('America/New_York').tz_localize(None)
            d.index = idx.normalize()
            d = d[d.index.date < today]
            w = d.resample('W-FRI').agg({'Open':'first','High':'max','Low':'min','Close':'last','Volume':'sum'}).dropna()
            # Excluir siempre la semana en curso; etiqueta W-FRI puede ser posterior al lunes.
            w = w[w.index < this_week]
            if len(d) < 260 or len(w) < 65:
                raise ValueError('Historial insuficiente')
            daily[sym], weekly[sym] = d, w
        except Exception as exc:
            errors.append(f'{sym}: {str(exc)[:80]}')
    return weekly, daily, errors

def last_cross(a, b, direction='up'):
    crossed = ((a > b) & (a.shift(1) <= b.shift(1))) if direction == 'up' else ((a < b) & (a.shift(1) >= b.shift(1)))
    hits = np.flatnonzero(crossed.fillna(False).to_numpy())
    if not len(hits):
        return None, None
    i = int(hits[-1])
    return len(a)-1-i, str(a.index[i].date())

def analyze(sym, w, d, benchmark, weeks, ext, sata_window, ema_window):
    c, v = w.Close.astype(float), w.Volume.astype(float)
    ma = c.rolling(30).mean()
    price, avg = float(c.iloc[-1]), float(ma.iloc[-1])
    if not np.isfinite(avg) or avg <= 0:
        return None
    slope_series = (ma / ma.shift(4) - 1) * 100
    slope = float(slope_series.iloc[-1])
    dist = (price / avg - 1) * 100
    resistance_series = w.High.shift(1).rolling(weeks).max()
    resistance = float(resistance_series.iloc[-1])
    vol_avg = v.shift(1).rolling(10).mean()
    volratio = float(v.iloc[-1] / vol_avg.iloc[-1]) if vol_avg.iloc[-1] > 0 else 0
    bc = benchmark.Close.reindex(c.index).ffill().astype(float)
    if bc.isna().iloc[-1] or (bc.dropna() <= 0).any():
        return None
    rs = c / bc
    rs_strength = (rs / rs.rolling(26).mean() - 1) * 100
    strength = float(rs_strength.iloc[-1])
    checks_sata = {
        'Precio sobre MM30': c > ma,
        'MM30 ascendente': slope_series > 0,
        'MM30 acelerando': slope_series > slope_series.shift(4),
        'RS Mansfield positiva': rs_strength > 0,
        'RS mejorando (4 semanas)': rs_strength > rs_strength.shift(4),
        'Momentum 12 semanas positivo': c > c.shift(12),
        'Volumen semanal sobre promedio': v > vol_avg,
        'Cerca de máximo de 52 semanas': c >= w.High.rolling(52).max() * .85,
        'Cerca de resistencia': c >= resistance_series * .95,
        'Ruptura de resistencia': c > resistance_series,
    }
    sata = pd.DataFrame(checks_sata).fillna(False).astype(int).sum(axis=1)
    score = int(sata.iloc[-1])
    level = pd.Series(6, index=sata.index)
    sata_age, sata_date = last_cross(sata, level, 'up')
    sata_down_age, sata_down_date = last_cross(sata, level, 'down')
    sata_recent = bool(score > 6 and sata_age is not None and sata_age < sata_window and (sata_down_age is None or sata_age < sata_down_age))
    dc = d.Close.astype(float)
    ema21 = dc.ewm(span=21, adjust=False, min_periods=21).mean()
    ema50 = dc.ewm(span=50, adjust=False, min_periods=50).mean()
    up_age, up_date = last_cross(ema21, ema50, 'up')
    down_age, down_date = last_cross(ema21, ema50, 'down')
    ema_up = bool(pd.notna(ema21.iloc[-1]) and pd.notna(ema50.iloc[-1]) and ema21.iloc[-1] > ema50.iloc[-1])
    ema_recent = bool(ema_up and up_age is not None and up_age < ema_window and (down_age is None or up_age < down_age))
    down_recent = bool(not ema_up and down_age is not None and down_age < ema_window and (up_age is None or down_age < up_age))
    ema_label = '🟢 Cruce alcista' if ema_recent else ('🟡 Alcista' if ema_up else ('🔴 Cruce bajista' if down_recent else '🔴 Bajista'))
    double = sata_recent and ema_recent
    confluence = '⭐⭐⭐ Doble cruce' if double else ('⭐⭐ Alcista' if score > 6 and ema_up else ('⭐ Vigilancia' if sata_recent or ema_recent else 'Sin confluencia'))
    confirmed_trend = price > avg and slope > 0 and strength > 0 and score >= 7
    early = price >= resistance*.90 and price <= resistance*1.03 and slope > -.5 and strength > -3 and score >= 5
    category = 'Etapa 2 confirmada' if confirmed_trend else ('Inicio de Etapa 2' if early else 'Sin señal')
    if dist > ext:
        category = 'Sobreextendida'
    entry_checks = {
        'Precio sobre MM30': price > avg,
        'Pendiente MM30 positiva': slope > 0,
        'Mansfield RS positiva': strength > 0,
        'SATA equivalente >= 7/10': score >= 7,
        'Ruptura de resistencia': price > resistance,
        'Volumen relativo >= 1.5': volratio >= 1.5,
        f'Distancia MM30 <= {ext}%': dist <= ext,
    }
    fulfilled = sum(entry_checks.values())
    activation = resistance*1.001
    stop = min(avg, float(w.Low.tail(5).min()))
    risk = (activation-stop)/activation*100 if activation > stop > 0 else np.nan
    target = activation + 2*(activation-stop) if np.isfinite(risk) else np.nan
    br = 2.0 if np.isfinite(risk) else None
    confirmed = fulfilled == 7 and np.isfinite(risk)
    if dist > ext:
        signal = '🔵 Esperar retroceso'
    elif confirmed:
        signal = '🟢 Entrada confirmada'
    elif early and price <= resistance:
        signal = '🟠 Esperar ruptura'
    elif confirmed_trend or sata_recent or ema_recent:
        signal = '🟡 Entrada en vigilancia'
    else:
        signal = '🔴 Sin entrada'
    group = 'A · Confirmadas' if confirmed else ('C · Formación' if sata_recent or ema_recent else ('B · Próximas' if signal.startswith(('🟡','🟠')) else 'D · Esperar'))
    color = '🟢' if fulfilled == 7 else '🟡' if fulfilled >= 5 else '🟠' if fulfilled >= 3 else '🔴'
    row = {
        'Símbolo':sym, 'Precio USD':round(price,2), 'Weinstein':category,
        'SATA semanal':f'{score}/10' + (' 🟢 Cruce' if sata_recent else (' 🟡 >6' if score > 6 else '')),
        'EMA 21/50 diaria':ema_label, 'Confluencia':confluence,
        'Distancia MM30 %':round(dist,2), 'Señal de entrada':signal,
        'Criterios cumplidos':f'{color} {fulfilled}/7', 'Activación USD':round(activation,2),
        'Beneficio/Riesgo':br,
    }
    detail = {
        'Grupo':group, 'SATA equivalente /10':score, 'Mansfield RS %':round(strength,2),
        'MM30 USD':round(avg,2), 'Pendiente MM30 %':round(slope,2),
        'Volumen / promedio':round(volratio,2), 'Resistencia USD':round(resistance,2),
        'EMA 21 USD':round(float(ema21.iloc[-1]),2), 'EMA 50 USD':round(float(ema50.iloc[-1]),2),
        'Semanas desde cruce SATA':sata_age, 'Sesiones desde cruce EMA alcista':up_age,
        'Sesiones desde cruce EMA bajista':down_age, 'Stop técnico USD':round(stop,2),
        'Riesgo %':round(risk,2) if np.isfinite(risk) else None,
        'Objetivo teórico 2R USD':round(target,2) if np.isfinite(target) else None,
        'Último cierre diario':str(d.index[-1].date()), 'Último cierre semanal':str(w.index[-1].date()),
        'Criterios de entrada':entry_checks,
        'Criterios SATA':{k:bool(series.iloc[-1]) for k,series in checks_sata.items()},
        'Fecha cruce SATA alcista':sata_date, 'Fecha cruce SATA bajista':sata_down_date,
        'Fecha cruce EMA alcista':up_date, 'Fecha cruce EMA bajista':down_date,
        'Cruce SATA vigente y reciente':sata_recent, 'Cruce EMA vigente y reciente':ema_recent,
        'Distancia MM30 exacta':dist, 'Límite MM30':ext,
        'Criterios cumplidos número':fulfilled,
    }
    return row, detail, double

st.info('Universo manual de NYSE, Nasdaq y ETF; el listado automático completo aún no está implementado.')
if not run:
    st.info('Ingresa símbolos y pulsa «Actualizar análisis». Hasta 100 símbolos por lote.')
    st.stop()
symbols = list(dict.fromkeys(x.strip().upper() for x in raw.replace('\n',',').split(',') if x.strip()))
if not symbols:
    st.warning('Ingresa al menos un ticker')
    st.stop()
if len(symbols) > 100:
    st.warning('Solo se procesan los primeros 100 símbolos')
    symbols = symbols[:100]
with st.spinner('Descargando precios y calculando indicadores...'):
    weekly, daily, errors = fetch(tuple(dict.fromkeys(symbols+['SPY'])))
if 'SPY' not in weekly:
    st.error('No se pudo obtener SPY como benchmark')
    st.stop()
rows, details, doubles = [], {}, set()
for sym in symbols:
    if sym not in weekly:
        continue
    try:
        item = analyze(sym, weekly[sym], daily[sym], weekly['SPY'], lookback, extension, sata_window, ema_window)
        if item:
            row, detail, double = item
            if row['Precio USD'] >= min_price and weekly[sym].Volume.tail(10).mean() >= min_vol:
                rows.append(row)
                details[sym] = detail
                if double:
                    doubles.add(sym)
    except Exception as exc:
        errors.append(f'{sym}: {str(exc)[:100]}')
if not rows:
    st.warning('No hay resultados con los filtros actuales')
else:
    results = pd.DataFrame(rows)
    results['_score'] = results['Símbolo'].map(lambda s: details[s]['SATA equivalente /10'])
    results['_rs'] = results['Símbolo'].map(lambda s: details[s]['Mansfield RS %'])
    results = results.sort_values(['_score','_rs'], ascending=False).drop(columns=['_score','_rs'])
    if only_double:
        results = results[results['Símbolo'].isin(doubles)]
    st.metric('Instrumentos mostrados', len(results))
    tabs = st.tabs(['🏆 Ranking general','⭐ Cruces SATA + EMA','🟢 Entradas confirmadas','🔍 Análisis individual','📅 Historial semanal'])
    with tabs[0]:
        for group in ['A · Confirmadas','B · Próximas','C · Formación','D · Esperar']:
            syms = [s for s in results['Símbolo'] if details[s]['Grupo'] == group]
            with st.expander(f'{group} ({len(syms)})', expanded=(group == 'A · Confirmadas')):
                st.dataframe(results[results['Símbolo'].isin(syms)].head(50), use_container_width=True, hide_index=True)
        st.download_button('Descargar ranking CSV', results.to_csv(index=False).encode('utf-8-sig'), 'stage_scanner_03.csv', 'text/csv')
    with tabs[1]:
        st.dataframe(results[results['Símbolo'].isin(doubles)].head(50), use_container_width=True, hide_index=True)
    with tabs[2]:
        syms = [s for s in results['Símbolo'] if details[s]['Grupo'] == 'A · Confirmadas']
        st.dataframe(results[results['Símbolo'].isin(syms)].head(50), use_container_width=True, hide_index=True)
    with tabs[3]:
        if len(results):
            sym = st.selectbox('Ticker', results['Símbolo'].tolist())
            detail = details[sym]
            st.subheader(f'Análisis individual | {sym}')
            a,b,c = st.columns(3)
            a.metric('Criterios cumplidos', f"{detail['Criterios cumplidos número']}/7")
            b.metric('Distancia a MM30', f"{detail['Distancia MM30 exacta']:.2f}%")
            c.metric('Límite permitido', f"{detail['Límite MM30']}%")
            dist = detail['Distancia MM30 exacta']
            limit = detail['Límite MM30']
            if dist > limit:
                # Precio que situaría la distancia justo en el límite, suponiendo MM30 constante.
                max_price = detail['MM30 USD']*(1+limit/100)
                current_price = float(results.loc[results['Símbolo']==sym,'Precio USD'].iloc[0])
                st.warning(f'Extensión excedida por {dist-limit:.2f} puntos porcentuales. Con MM30 constante, el precio tendría que bajar aproximadamente USD {max(0,current_price-max_price):.2f} hasta USD {max_price:.2f} para llegar al límite. La MM30 cambia cada semana.')
            else:
                st.success(f'Distancia dentro del límite. Margen disponible: {limit-dist:.2f} puntos porcentuales.')
            st.subheader('Los 7 criterios de entrada')
            checks = detail['Criterios de entrada']
            st.dataframe(pd.DataFrame([{'Criterio':k,'Estado':'✅ Cumple' if v else '❌ Pendiente'} for k,v in checks.items()]), use_container_width=True, hide_index=True)
            pending = [k for k,v in checks.items() if not v]
            if pending:
                st.error('Pendientes: ' + '; '.join(pending))
            else:
                st.success('Los 7 criterios técnicos están cumplidos. No garantiza una entrada rentable.')
            st.subheader('Fechas de los últimos cruces')
            crossing = [
                {'Indicador':'SATA semanal equivalente','Último cruce alcista':detail['Fecha cruce SATA alcista'] or 'No detectado','Último cruce bajista':detail['Fecha cruce SATA bajista'] or 'No detectado','Señal alcista reciente vigente':'✅ Sí' if detail['Cruce SATA vigente y reciente'] else '❌ No'},
                {'Indicador':'EMA 21/50 diaria','Último cruce alcista':detail['Fecha cruce EMA alcista'] or 'No detectado','Último cruce bajista':detail['Fecha cruce EMA bajista'] or 'No detectado','Señal alcista reciente vigente':'✅ Sí' if detail['Cruce EMA vigente y reciente'] else '❌ No'},
            ]
            st.dataframe(pd.DataFrame(crossing), use_container_width=True, hide_index=True)
            st.caption(f'Cruce SATA: hasta {sata_window} semanas cerradas. Cruce EMA: hasta {ema_window} sesiones cerradas. Un cruce bajista posterior invalida el alcista previo. SATA es una aproximación, no el indicador original.')
            st.subheader('Otros datos técnicos')
            hidden = {'Criterios de entrada','Criterios SATA','Fecha cruce SATA alcista','Fecha cruce SATA bajista','Fecha cruce EMA alcista','Fecha cruce EMA bajista','Cruce SATA vigente y reciente','Cruce EMA vigente y reciente','Distancia MM30 exacta','Límite MM30','Criterios cumplidos número'}
            st.write({k:v for k,v in detail.items() if k not in hidden})
            st.subheader('Los 10 criterios del SATA equivalente')
            st.write({k:'✅ Cumple' if v else '❌ No cumple' for k,v in detail['Criterios SATA'].items()})
            st.caption('Activación: resistencia +0,1%; stop: menor entre MM30 y mínimo de 5 semanas; objetivo 2R hipotético. B/R=2 es una hipótesis, no una proyección independiente.')
    with tabs[4]:
        st.warning('Historial persistente de cuatro semanas pendiente: descarga los CSV para conservar resultados. No existe almacenamiento permanente configurado.')
        st.download_button('Guardar CSV semanal', results.to_csv(index=False).encode('utf-8-sig'), f'scanner_{datetime.now().date()}.csv', 'text/csv')
if errors:
    with st.expander(f'Sin datos o errores ({len(errors)})'):
        st.write(errors)
st.caption('Cruces calculados con cierres históricos ajustados de Yahoo Finance; pueden diferir de TradingView por fuente, ajustes y configuración. No garantiza rentabilidad.')
