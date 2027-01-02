import hmac
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title='Stage Scanner Privado 0.4', layout='wide')
st.title('Stage Scanner | Weinstein + SATA equivalente + EMA + ADX + RSI')
st.caption('SATA heurístico, no oficial. Señales técnicas, no garantías. Datos Yahoo Finance ajustados; solo velas cerradas.')
try:
    password = str(st.secrets.get('SCANNER_PASSWORD', ''))
except Exception:
    password = ''
if not password:
    st.error('Configura SCANNER_PASSWORD en Streamlit Secrets.')
    st.stop()
entered = st.text_input('Clave privada', type='password')
if not entered:
    st.stop()
if not hmac.compare_digest(entered, password):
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
mode_filter = st.sidebar.selectbox('Modalidad de entrada', ['Todas', 'Temprana', 'Por ruptura'])
review_date = st.sidebar.date_input('Fecha de evaluación histórica (cierre)', value=datetime(2026, 12, 21).date(), min_value=datetime(2020, 1, 1).date(), max_value=datetime.now().date())
use_historical = st.sidebar.checkbox('Evaluar a fecha histórica', value=False)
run = st.sidebar.button('Actualizar análisis', type='primary')

@st.cache_data(ttl=86400, show_spinner=False)
def fetch(symbols):
    daily, errors = {}, []
    today = pd.Timestamp.now(tz='America/New_York').date()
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
            daily[sym] = d[d.index.date < today]
        except Exception as exc:
            errors.append(f'{sym}: {str(exc)[:90]}')
    return daily, errors

def weekly_closed(d, asof):
    # Weekly candles only if Friday has passed as of the evaluation date.
    w = d.resample('W-FRI').agg({'Open':'first', 'High':'max', 'Low':'min', 'Close':'last', 'Volume':'sum'}).dropna()
    return w[w.index.date <= asof]

def last_cross(a, b, direction='up'):
    hit = ((a > b) & (a.shift(1) <= b.shift(1))) if direction == 'up' else ((a < b) & (a.shift(1) >= b.shift(1)))
    ids = np.flatnonzero(hit.fillna(False).to_numpy())
    if not len(ids):
        return None, None
    i = int(ids[-1])
    return len(a)-1-i, str(a.index[i].date())

def indicators(d):
    c, h, l = d.Close.astype(float), d.High.astype(float), d.Low.astype(float)
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100/(1+rs)
    up, down = h.diff(), -l.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    # TradingView settings: DI length 11; ADX smoothing 10.
    atr = tr.ewm(alpha=1/11, adjust=False, min_periods=11).mean().replace(0, np.nan)
    pdi = 100*plus_dm.ewm(alpha=1/11, adjust=False, min_periods=11).mean()/atr
    mdi = 100*minus_dm.ewm(alpha=1/11, adjust=False, min_periods=11).mean()/atr
    dx = 100*(pdi-mdi).abs()/(pdi+mdi).replace(0, np.nan)
    adx = dx.ewm(alpha=1/10, adjust=False, min_periods=10).mean()
    return rsi, adx, pdi, mdi

def analyze(sym, w, d, benchmark, weeks, ext, sata_window, ema_window):
    c, v = w.Close.astype(float), w.Volume.astype(float)
    ma = c.rolling(30).mean()
    price, avg = float(c.iloc[-1]), float(ma.iloc[-1])
    if not np.isfinite(avg) or avg <= 0:
        return None
    slope_series = (ma/ma.shift(4)-1)*100
    slope = float(slope_series.iloc[-1])
    dist = (price/avg-1)*100
    resistance_series = w.High.shift(1).rolling(weeks).max()
    resistance = float(resistance_series.iloc[-1])
    vol_avg = v.shift(1).rolling(10).mean()
    volratio = float(v.iloc[-1]/vol_avg.iloc[-1]) if vol_avg.iloc[-1] > 0 else 0
    bc = benchmark.Close.reindex(c.index).ffill().astype(float)
    if bc.isna().iloc[-1] or (bc.dropna() <= 0).any():
        return None
    rs = c/bc
    strength_series = (rs/rs.rolling(26).mean()-1)*100
    strength = float(strength_series.iloc[-1])
    sata_checks = {
        'Precio sobre MM30':c>ma, 'MM30 ascendente':slope_series>0,
        'MM30 acelerando':slope_series>slope_series.shift(4),
        'RS Mansfield positiva':strength_series>0,
        'RS mejorando (4 semanas)':strength_series>strength_series.shift(4),
        'Momentum 12 semanas positivo':c>c.shift(12),
        'Volumen semanal sobre promedio':v>vol_avg,
        'Cerca de máximo de 52 semanas':c>=w.High.rolling(52).max()*.85,
        'Cerca de resistencia':c>=resistance_series*.95,
        'Ruptura de resistencia':c>resistance_series,
    }
    sata = pd.DataFrame(sata_checks).fillna(False).astype(int).sum(axis=1)
    score = int(sata.iloc[-1])
    six = pd.Series(6, index=sata.index)
    sata_age, sata_date = last_cross(sata, six, 'up')
    sata_down_age, sata_down_date = last_cross(sata, six, 'down')
    sata_recent = bool(score>6 and sata_age is not None and sata_age<sata_window and (sata_down_age is None or sata_age<sata_down_age))
    dc = d.Close.astype(float)
    ema21 = dc.ewm(span=21, adjust=False, min_periods=21).mean()
    ema50 = dc.ewm(span=50, adjust=False, min_periods=50).mean()
    up_age, up_date = last_cross(ema21, ema50, 'up')
    down_age, down_date = last_cross(ema21, ema50, 'down')
    ema_up = bool(pd.notna(ema21.iloc[-1]) and pd.notna(ema50.iloc[-1]) and ema21.iloc[-1]>ema50.iloc[-1])
    ema_valid = bool(ema_up and up_age is not None and (down_age is None or up_age<down_age))
    ema_recent = bool(ema_valid and up_age<ema_window)
    down_recent = bool(not ema_up and down_age is not None and down_age<ema_window and (up_age is None or down_age<up_age))
    ema_label = '🟢 Cruce alcista' if ema_recent else ('🟡 Alcista' if ema_up else ('🔴 Cruce bajista' if down_recent else '🔴 Bajista'))
    double = sata_recent and ema_recent
    confluence = '⭐⭐⭐ Doble cruce' if double else ('⭐⭐ Alcista' if score>6 and ema_up else ('⭐ Vigilancia' if sata_recent or ema_recent else 'Sin confluencia'))
    rsi, adx, pdi, mdi = indicators(d)
    rsi_now, adx_now, pdi_now, mdi_now = [float(s.iloc[-1]) for s in (rsi, adx, pdi, mdi)]
    rsi_rising = bool(np.isfinite(rsi_now) and rsi_now>float(rsi.shift(3).iloc[-1]))
    rsi_ok = bool(np.isfinite(rsi_now) and rsi_now>50)
    adx_rising = bool(np.isfinite(adx_now) and adx_now>float(adx.shift(3).iloc[-1]))
    adx_ok = bool(np.isfinite(adx_now) and adx_now>=20 and pdi_now>mdi_now)
    trend_ok = bool(price>avg and slope>0 and strength>0)
    confirmed_trend = trend_ok and score>=7
    early_stage = price>=resistance*.90 and price<=resistance*1.03 and slope>-.5 and strength>-3 and score>=5
    category = 'Etapa 2 confirmada' if confirmed_trend else ('Inicio de Etapa 2' if early_stage else 'Sin señal')
    if dist>ext:
        category = 'Sobreextendida'
    # Early signal is based on the actual recent crosses, not just score >=7.
    early_checks = {
        f'Cruce SATA >6 (últimas {sata_window} semanas)':sata_recent,
        f'Cruce EMA 21/50 (últimas {ema_window} sesiones)':ema_recent,
        'ADX(10/11) >=20 y +DI > -DI':adx_ok,
        'RSI 14 >50':rsi_ok,
        'Tendencia semanal favorable (MM30 y Mansfield)':trend_ok,
    }
    early_recent = all(early_checks.values())
    # Secondary alignment: EMA bullish but its cross is older than the recent window.
    early_checks_valid = dict(early_checks)
    early_checks_valid.pop(f'Cruce EMA 21/50 (últimas {ema_window} sesiones)')
    early_checks_valid['EMA 21/50 alcista vigente (cruce no necesariamente reciente)'] = ema_valid
    early_valid = all(early_checks_valid.values())
    early_confirmed = early_recent or early_valid
    breakout_checks = {
        'Precio sobre MM30':price>avg,
        'Pendiente MM30 positiva':slope>0,
        'Mansfield RS positiva':strength>0,
        'SATA equivalente >=7/10':score>=7,
        'Ruptura de resistencia':price>resistance,
        'Volumen relativo >=1.5':volratio>=1.5,
        f'Distancia MM30 <={ext}%':dist<=ext,
    }
    fulfilled = sum(breakout_checks.values())
    activation = resistance*1.001
    stop = min(avg, float(w.Low.tail(5).min()))
    risk = (activation-stop)/activation*100 if activation>stop>0 else np.nan
    target = activation+2*(activation-stop) if np.isfinite(risk) else np.nan
    breakout_confirmed = fulfilled==7 and np.isfinite(risk)
    if early_recent and breakout_confirmed:
        signal = '🟢 Temprana reciente + ruptura'
    elif early_recent:
        signal = '🟢 Entrada temprana reciente'
    elif early_valid and breakout_confirmed:
        signal = '🟡 Alcista vigente + ruptura'
    elif early_valid:
        signal = '🟡 Alcista vigente (vigilar entrada)'
    elif breakout_confirmed:
        signal = '🔵 Entrada por ruptura'
    elif dist>ext:
        signal = '🔵 Esperar retroceso'
    elif early_stage and price<=resistance:
        signal = '🟠 Esperar ruptura'
    elif confirmed_trend or sata_recent or ema_recent:
        signal = '🟡 Entrada en vigilancia'
    else:
        signal = '🔴 Sin entrada'
    group = 'A · Confirmadas' if (early_recent or breakout_confirmed) else ('C · Formación' if sata_recent or ema_recent else ('B · Próximas' if signal.startswith(('🟡','🟠')) else 'D · Esperar'))
    color = '🟢' if fulfilled==7 else '🟡' if fulfilled>=5 else '🟠' if fulfilled>=3 else '🔴'
    row = {
        'Símbolo':sym, 'Precio USD':round(price,2), 'Weinstein':category,
        'SATA semanal':f'{score}/10'+(' 🟢 Cruce' if sata_recent else (' 🟡 >6' if score>6 else '')),
        'EMA 21/50 diaria':ema_label, 'Confluencia':confluence,
        'Distancia MM30 %':round(dist,2), 'Señal de entrada':signal,
        'Criterios cumplidos':f'{color} {fulfilled}/7',
        'Activación USD':round(activation,2), 'Beneficio/Riesgo':2.0 if np.isfinite(risk) else None,
    }
    detail = {
        'Grupo':group, 'SATA equivalente /10':score, 'Mansfield RS %':round(strength,2),
        'MM30 USD':round(avg,2), 'Pendiente MM30 %':round(slope,2),
        'Volumen / promedio':round(volratio,2), 'Resistencia USD':round(resistance,2),
        'EMA 21 USD':round(float(ema21.iloc[-1]),2), 'EMA 50 USD':round(float(ema50.iloc[-1]),2),
        'RSI 14 diario':round(rsi_now,2), 'RSI aumentando frente a 3 sesiones':rsi_rising, 'ADX 10/11 diario':round(adx_now,2),
        '+DI 11':round(pdi_now,2), '-DI 11':round(mdi_now,2),
        'ADX aumentando frente a 3 sesiones':adx_rising, 'ADX nivel tendencia >=35':bool(adx_now>=35),
        'Semanas desde cruce SATA':sata_age, 'Sesiones desde cruce EMA alcista':up_age,
        'Sesiones desde cruce EMA bajista':down_age,
        'Stop técnico USD':round(stop,2), 'Riesgo %':round(risk,2) if np.isfinite(risk) else None,
        'Objetivo teórico 2R USD':round(target,2) if np.isfinite(target) else None,
        'Último cierre diario':str(d.index[-1].date()), 'Último cierre semanal':str(w.index[-1].date()),
        'Criterios de entrada':breakout_checks, 'Criterios tempranos':early_checks,
        'Criterios EMA vigente':early_checks_valid,
        'Criterios SATA':{k:bool(series.iloc[-1]) for k,series in sata_checks.items()},
        'Fecha cruce SATA alcista':sata_date, 'Fecha cruce SATA bajista':sata_down_date,
        'Fecha cruce EMA alcista':up_date, 'Fecha cruce EMA bajista':down_date,
        'Cruce SATA vigente y reciente':sata_recent, 'Cruce EMA vigente y reciente':ema_recent,
        'Distancia MM30 exacta':dist, 'Límite MM30':ext,
        'Entrada temprana':early_recent, 'Alineación alcista vigente':early_valid,
        'EMA alcista vigente':ema_valid, 'Sesiones desde último cruce EMA alcista':up_age,
        'Entrada por ruptura':breakout_confirmed,
    }
    return row, detail, double

def alignment_history(sym, full_daily, spy_daily, weeks, ext, sata_window, ema_window, sessions=100):
    """Recalculate each historical close without using subsequent daily or weekly bars.

    The alignment is SATA recent + bullish EMA still valid + ADX + RSI + weekly trend.
    A new alignment is a False->True transition, not the date of an individual cross.
    """
    dates = full_daily.index[-sessions:]
    records = []
    for date in dates:
        d = full_daily.loc[:date]
        bd = spy_daily.loc[:date]
        if len(d)<260 or len(bd)<260:
            continue
        w = weekly_closed(d, date.date())
        bw = weekly_closed(bd, date.date())
        if len(w)<65 or len(bw)<65:
            continue
        try:
            outcome = analyze(sym, w, d, bw, weeks, ext, sata_window, ema_window)
            if outcome is None:
                continue
            detail = outcome[1]
            records.append({
                'Fecha':date.date(),
                'Alineación':bool(detail['Alineación alcista vigente']),
                'Cruce EMA reciente':bool(detail['Cruce EMA vigente y reciente']),
                'SATA':bool(detail['Criterios EMA vigente'][f'Cruce SATA >6 (últimas {sata_window} semanas)']),
                'ADX':bool(next(v for k,v in detail['Criterios EMA vigente'].items() if k.startswith('ADX'))),
                'RSI':bool(next(v for k,v in detail['Criterios EMA vigente'].items() if k.startswith('RSI'))),
                'Tendencia':bool(next(v for k,v in detail['Criterios EMA vigente'].items() if k.startswith('Tendencia'))),
                'EMA vigente':bool(detail['EMA alcista vigente']),
            })
        except (ValueError, KeyError, IndexError, TypeError):
            continue
    if not records:
        return pd.DataFrame(), 'Sin historial suficiente', None, None
    history = pd.DataFrame(records)
    prior = history['Alineación'].shift(1)
    history['Evento'] = np.where(history['Alineación'] & prior.eq(False), '🟢 Primera alineación',
                          np.where(~history['Alineación'] & prior.eq(True), '🔴 Invalidación', ''))
    transitions = history.loc[history['Evento']!='']
    last_event = transitions.iloc[-1] if len(transitions) else None
    if history['Alineación'].iloc[-1]:
        if last_event is not None and last_event['Evento']=='🟢 Primera alineación':
            event_date = last_event['Fecha']
            age = len(history.loc[history['Fecha']>event_date])
            status = '🟢 Nueva alineación' if age<ema_window else '🟡 Alineación vigente'
        else:
            event_date = None
            status = '🟡 Alineación ya activa al inicio del historial revisado'
    else:
        event_date = last_event['Fecha'] if last_event is not None else None
        status = '🔴 Alineación invalidada' if last_event is not None and last_event['Evento']=='🔴 Invalidación' else 'Sin alineación detectada'
    return history, status, event_date, last_event['Evento'] if last_event is not None else None

st.info('Universo manual de NYSE, Nasdaq y ETF; el listado automático completo aún no está implementado.')
if not run:
    st.info('Ingresa símbolos y pulsa «Actualizar análisis». Hasta 100 símbolos por lote.')
    st.stop()
symbols = list(dict.fromkeys(x.strip().upper() for x in raw.replace('\n', ',').split(',') if x.strip()))
if not symbols:
    st.warning('Ingresa al menos un ticker.')
    st.stop()
if len(symbols)>100:
    st.warning('Solo se procesan los primeros 100 símbolos.')
    symbols = symbols[:100]
with st.spinner('Descargando precios y calculando indicadores...'):
    daily, errors = fetch(tuple(dict.fromkeys(symbols+['SPY'])))
# For a historical review, do not use daily or weekly candles after the chosen date.
asof = review_date if use_historical else pd.Timestamp.now(tz='America/New_York').date()
if use_historical:
    st.info(f'Evaluación histórica al {asof}. Se usan solo cierres diarios hasta esa fecha y semanas finalizadas hasta ese día. Los precios ajustados pueden reflejar ajustes posteriores.')
else:
    st.caption('Evaluación actual con el último cierre diario disponible y la última semana finalizada.')
for sym in list(daily):
    daily[sym] = daily[sym][daily[sym].index.date<=asof]
weekly = {sym:weekly_closed(d, asof) for sym,d in daily.items() if len(d)}
if 'SPY' not in weekly or len(weekly['SPY'])<65:
    st.error('No se pudo obtener suficiente historial de SPY como benchmark.')
    st.stop()
rows, details, doubles = [], {}, set()
for sym in symbols:
    if sym not in weekly:
        continue
    try:
        if len(daily[sym])<260 or len(weekly[sym])<65:
            raise ValueError('Historial insuficiente a la fecha elegida')
        item = analyze(sym, weekly[sym], daily[sym], weekly['SPY'], lookback, extension, sata_window, ema_window)
        if item:
            row, detail, double = item
            if row['Precio USD']>=min_price and weekly[sym].Volume.tail(10).mean()>=min_vol:
                rows.append(row)
                details[sym] = detail
                if double:
                    doubles.add(sym)
    except Exception as exc:
        errors.append(f'{sym}: {str(exc)[:100]}')
if not rows:
    st.warning('No hay resultados con los filtros actuales.')
else:
    results = pd.DataFrame(rows)
    results['_score'] = results['Símbolo'].map(lambda s:details[s]['SATA equivalente /10'])
    results['_rs'] = results['Símbolo'].map(lambda s:details[s]['Mansfield RS %'])
    results = results.sort_values(['_score','_rs'], ascending=False).drop(columns=['_score','_rs'])
    if only_double:
        results = results[results['Símbolo'].isin(doubles)]
    if mode_filter!='Todas':
        key = 'Entrada temprana' if mode_filter=='Temprana' else 'Entrada por ruptura'
        results = results[results['Símbolo'].map(lambda s:details[s][key])]
    st.metric('Instrumentos mostrados', len(results))
    tabs = st.tabs(['🏆 Ranking general','⭐ Cruces SATA + EMA','🟢 Entradas confirmadas','🔍 Análisis individual','📅 Historial semanal'])
    with tabs[0]:
        for group in ['A · Confirmadas','B · Próximas','C · Formación','D · Esperar']:
            syms = [s for s in results['Símbolo'] if details[s]['Grupo']==group]
            with st.expander(f'{group} ({len(syms)})', expanded=group=='A · Confirmadas'):
                st.dataframe(results[results['Símbolo'].isin(syms)].head(50), use_container_width=True, hide_index=True)
        st.download_button('Descargar ranking CSV', results.to_csv(index=False).encode('utf-8-sig'), 'stage_scanner_04.csv', 'text/csv')
    with tabs[1]:
        st.dataframe(results[results['Símbolo'].isin(doubles)].head(50), use_container_width=True, hide_index=True)
    with tabs[2]:
        syms = [s for s in results['Símbolo'] if details[s]['Entrada temprana'] or details[s]['Entrada por ruptura']]
        st.dataframe(results[results['Símbolo'].isin(syms)].head(50), use_container_width=True, hide_index=True)
    with tabs[3]:
        if len(results):
            sym = st.selectbox('Ticker', results['Símbolo'].tolist())
            detail = details[sym]
            st.subheader(f'Análisis individual | {sym}')
            col1,col2,col3 = st.columns(3)
            col1.metric('Ruptura: criterios cumplidos', f"{sum(detail['Criterios de entrada'].values())}/7")
            col2.metric('Distancia a MM30', f"{detail['Distancia MM30 exacta']:.2f}%")
            col3.metric('Límite permitido', f"{detail['Límite MM30']}%")
            dist, limit = detail['Distancia MM30 exacta'], detail['Límite MM30']
            if dist>limit:
                max_price = detail['MM30 USD']*(1+limit/100)
                current_price = float(results.loc[results['Símbolo']==sym,'Precio USD'].iloc[0])
                st.warning(f'Extensión excedida por {dist-limit:.2f} puntos porcentuales. Con MM30 constante, el precio tendría que bajar aproximadamente USD {max(0,current_price-max_price):.2f} hasta USD {max_price:.2f}. La MM30 cambia cada semana. Esta alerta no bloquea la modalidad temprana.')
            else:
                st.success(f'Distancia dentro del límite. Margen: {limit-dist:.2f} puntos porcentuales.')
            st.subheader('🟢 Modalidad A: entrada temprana')
            if detail['Entrada temprana']:
                st.success('Cruce reciente y condiciones cumplidas')
            else:
                st.info('Condiciones aún no alineadas')
            st.dataframe(pd.DataFrame([{'Criterio':k,'Estado':'✅ Cumple' if v else '❌ Pendiente'} for k,v in detail['Criterios tempranos'].items()]), use_container_width=True, hide_index=True)
            if detail['Alineación alcista vigente'] and not detail['Entrada temprana']:
                st.warning('🟡 Configuración alcista vigente: EMA 21/50 sigue alcista, pero el cruce no es reciente. Esto NO es una nueva señal de entrada.')
            st.write(f"**EMA 21/50:** {'🟢 Cruce reciente' if detail['Cruce EMA vigente y reciente'] else ('🟡 Alcista vigente' if detail['EMA alcista vigente'] else '🔴 Sin cruce alcista vigente')} | Sesiones desde cruce alcista: {detail['Sesiones desde último cruce EMA alcista'] if detail['Sesiones desde último cruce EMA alcista'] is not None else 'No detectado'}")
            st.dataframe(pd.DataFrame([{'Criterio':k,'Estado':'✅ Cumple' if v else '❌ Pendiente'} for k,v in detail['Criterios EMA vigente'].items()]), use_container_width=True, hide_index=True)
            st.caption('ADX 10/11: mínimo 20 y +DI sobre -DI; el aumento a 3 sesiones se informa por separado. Nivel 35 es referencia, no condición obligatoria. RSI >50 es obligatorio; su aumento se informa por separado. Se distingue señal temprana reciente de alineación alcista vigente. Solo la primera es una nueva señal; la segunda es seguimiento. No se exige ruptura ni volumen 1,5. MM30 sigue siendo advertencia de riesgo.')
            st.subheader('📅 Primera alineación histórica de los cinco criterios')
            st.caption('Se reconstruye cada cierre diario con la última semana terminada, sin utilizar velas posteriores. Alineación: SATA reciente + EMA alcista vigente + ADX + RSI + tendencia. Una alineación vigente no equivale a una recomendación de compra.')
            history, state, first_date, last_event = alignment_history(sym, daily[sym], daily['SPY'], lookback, extension, sata_window, ema_window)
            st.write(f'**Estado histórico:** {state}')
            st.write(f"**Fecha del último cambio detectado:** {first_date if first_date else 'No identificada dentro del período revisado'}")
            if len(history):
                events = history[history['Evento']!='']
                if len(events):
                    st.dataframe(events[['Fecha','Evento','SATA','EMA vigente','ADX','RSI','Tendencia']].tail(12), use_container_width=True, hide_index=True)
                else:
                    st.info('No se identificaron cambios de alineación en las sesiones examinadas.')
                key_dates = [datetime(2026,12,18).date(), datetime(2026,12,21).date()]
                comparison = history[history['Fecha'].isin(key_dates)]
                if len(comparison):
                    st.markdown('**Comprobación de PLTR: 18 y 21 de diciembre de 2026**' if sym=='PLTR' else '**Fechas de referencia: 18 y 21 de diciembre de 2026**')
                    st.dataframe(comparison[['Fecha','Alineación','Cruce EMA reciente','SATA','EMA vigente','ADX','RSI','Tendencia','Evento']], use_container_width=True, hide_index=True)
            st.caption('La primera fecha identificada está limitada al período reconstruido. Yahoo Finance y el SATA heurístico pueden diferir de TradingView; los datos ajustados pueden cambiar retrospectivamente.')
            st.subheader('🔵 Modalidad B: entrada por ruptura')
            if detail['Entrada por ruptura']:
                st.success('Siete criterios cumplidos')
            else:
                st.info('Criterios pendientes')
            st.dataframe(pd.DataFrame([{'Criterio':k,'Estado':'✅ Cumple' if v else '❌ Pendiente'} for k,v in detail['Criterios de entrada'].items()]), use_container_width=True, hide_index=True)
            pending = [k for k,v in detail['Criterios de entrada'].items() if not v]
            if pending:
                st.error('Pendientes: '+'; '.join(pending))
            st.subheader('Fechas de los últimos cruces')
            crossing = [
                {'Indicador':'SATA semanal equivalente','Último alcista':detail['Fecha cruce SATA alcista'] or 'No detectado','Último bajista':detail['Fecha cruce SATA bajista'] or 'No detectado','Alcista reciente vigente':'✅ Sí' if detail['Cruce SATA vigente y reciente'] else '❌ No'},
                {'Indicador':'EMA 21/50 diaria','Último alcista':detail['Fecha cruce EMA alcista'] or 'No detectado','Último bajista':detail['Fecha cruce EMA bajista'] or 'No detectado','Alcista reciente vigente':'✅ Sí' if detail['Cruce EMA vigente y reciente'] else '❌ No'},
            ]
            st.dataframe(pd.DataFrame(crossing), use_container_width=True, hide_index=True)
            st.caption(f'Cruce SATA: {sata_window} semanas; EMA reciente: {ema_window} sesiones. Cruces bajistas posteriores invalidan cruces alcistas. Los cruces SATA equivalentes pueden diferir de TradingView.')
            st.subheader('Otros datos técnicos')
            hidden = {'Criterios EMA vigente','Criterios de entrada','Criterios tempranos','Criterios SATA','Fecha cruce SATA alcista','Fecha cruce SATA bajista','Fecha cruce EMA alcista','Fecha cruce EMA bajista','Cruce SATA vigente y reciente','Cruce EMA vigente y reciente','Distancia MM30 exacta','Límite MM30','Entrada temprana','Entrada por ruptura','Alineación alcista vigente','EMA alcista vigente'}
            st.write({k:v for k,v in detail.items() if k not in hidden})
            st.subheader('Los 10 criterios del SATA equivalente')
            st.write({k:'✅ Cumple' if v else '❌ No cumple' for k,v in detail['Criterios SATA'].items()})
            st.caption('Activación por ruptura: resistencia +0,1%; stop: menor entre MM30 y mínimo de 5 semanas; objetivo 2R hipotético. El B/R=2 no es una predicción. La entrada temprana requiere un plan de riesgo propio.')
    with tabs[4]:
        st.warning('Historial persistente de cuatro semanas pendiente: descarga los CSV para conservar resultados. No existe almacenamiento permanente configurado.')
        st.download_button('Guardar CSV semanal', results.to_csv(index=False).encode('utf-8-sig'), f'scanner_{asof}.csv', 'text/csv')
if errors:
    with st.expander(f'Sin datos o errores ({len(errors)})'):
        st.write(errors)
st.caption('Las señales se calculan con datos ajustados de Yahoo Finance y pueden diferir de TradingView. ADX usa DI 11, suavizado 10, niveles 20/35 (aproximación Wilder); RSI usa período 14. No garantiza rentabilidad.')
