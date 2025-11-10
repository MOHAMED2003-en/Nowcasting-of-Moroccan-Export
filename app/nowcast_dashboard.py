from __future__ import annotations

import json
import ast
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from typing import Any, cast

# Optional: use native xgboost if available
XGBRegressor = None
GBDTRegressor = None
try:
    from xgboost import XGBRegressor as _XGBRegressor
    XGBRegressor = _XGBRegressor  # type: ignore[assignment]
    HAVE_XGB = True
except Exception:  # pragma: no cover
    from sklearn.ensemble import GradientBoostingRegressor as _GBDTRegressor
    GBDTRegressor = _GBDTRegressor  # type: ignore[assignment]
    HAVE_XGB = False

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = ROOT / 'reports' / 'tables'
FIG_DIR = ROOT / 'reports' / 'figures'

TABLES = {
    'arima': TABLES_DIR / 'arima',
    'sarima': TABLES_DIR / 'sarima',
    'xgboost': TABLES_DIR / 'xgboost',
}

# ---------- Helpers ----------

def _load_target_series() -> pd.Series:
    """Load Morocco exports monthly target series as a pd.Series with MS freq.
    Tries feature splits first, then master tables.
    """
    TARGET_COL = 'Morocco__Exports_(MMDH)'
    # Try from feature splits
    try:
        train = pd.read_csv(TABLES_DIR / 'nowcast_features_train.csv', parse_dates=['date']).set_index('date')
        val   = pd.read_csv(TABLES_DIR / 'nowcast_features_val.csv',   parse_dates=['date']).set_index('date')
        test  = pd.read_csv(TABLES_DIR / 'nowcast_features_test.csv',  parse_dates=['date']).set_index('date')
        y = pd.concat([train[TARGET_COL], val[TARGET_COL], test[TARGET_COL]]).asfreq('MS')
        return y
    except Exception:
        pass

    # Fallback to master tables (try several known filenames)
    candidates = [
        TABLES_DIR / 'master_monthly_2007_onward.csv',
        TABLES_DIR / 'master_monthly_2007_interpolated.csv',
        TABLES_DIR / 'master_monthly_cleaned.csv',
        TABLES_DIR / 'master_monthly_ffill.csv',
    ]
    for p in candidates:
        if p.exists():
            df = pd.read_csv(p, parse_dates=['date']).set_index('date')
            s = df[TARGET_COL].asfreq('MS')
            return s
    raise FileNotFoundError('Impossible de charger la série cible des exportations.')


def _parse_best_sarima_from_grid(grid_path: Path) -> tuple[tuple[int,int,int], tuple[int,int,int,int]]:
    """Parse best SARIMA orders from a grid file with flexible column names."""
    grid = pd.read_csv(grid_path)
    score_col = next((c for c in ['AIC','aic','AICc','aicc','BIC','bic'] if c in grid.columns), None)
    if score_col is None:
        num_cols = [c for c in grid.columns if pd.api.types.is_numeric_dtype(grid[c])]
        score_col = num_cols[0] if num_cols else None
    if score_col is None:
        raise ValueError('Colonne de score non trouvée dans la grille SARIMA.')

    if set(['p','d','q','P','D','Q','s']).issubset(grid.columns):
        best = grid.sort_values(score_col, ascending=True).iloc[0]
        order = (int(best['p']), int(best['d']), int(best['q']))
        seasonal_order = (int(best['P']), int(best['D']), int(best['Q']), int(best['s']))
        return order, seasonal_order

    if 'order' in grid.columns and ('seasonal_order' in grid.columns or 'seasonal' in grid.columns):
        best = grid.sort_values(score_col, ascending=True).iloc[0]
        order = tuple(ast.literal_eval(str(best['order'])))
        seas_key = 'seasonal_order' if 'seasonal_order' in grid.columns else 'seasonal'
        seasonal_order = tuple(ast.literal_eval(str(best[seas_key])))
        return order, seasonal_order

    # Try find tuple-like columns
    best = grid.sort_values(score_col, ascending=True).iloc[0]
    tuple_cols = [c for c in grid.columns if grid[c].astype(str).str.contains('\\(').any()]
    if len(tuple_cols) >= 2:
        order = tuple(ast.literal_eval(str(best[tuple_cols[0]])))
        seasonal_order = tuple(ast.literal_eval(str(best[tuple_cols[1]])))
        return order, seasonal_order

    # Sensible default
    return (0,1,1), (1,1,1,12)


def sarima_nowcast_next_month(y: pd.Series) -> dict:
    """Fit SARIMA on all data and forecast the next month (1-step ahead)."""
    grid_path = TABLES['sarima'] / 'sarima_grid_aic.csv'
    order, seasonal_order = _parse_best_sarima_from_grid(grid_path) if grid_path.exists() else ((0,1,1),(1,1,1,12))

    model = SARIMAX(y, order=order, seasonal_order=seasonal_order,
                    enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)
    fc = res.get_forecast(steps=1)
    mean = float(fc.predicted_mean.iloc[0])
    ci = fc.conf_int(alpha=0.05)
    lower = float(ci.iloc[0,0])
    upper = float(ci.iloc[0,1])
    next_month = (y.index.max() + pd.offsets.MonthBegin(1))
    return {
        'target_month': next_month,
        'y_pred': mean,
        'lower': lower,
        'upper': upper,
        'order': order,
        'seasonal_order': seasonal_order,
    }


def load_feature_splits():
    """Load feature splits and return X, y, feature_cols. If not found, return None."""
    TARGET_COL = 'Morocco__Exports_(MMDH)'
    try:
        train = pd.read_csv(TABLES_DIR / 'nowcast_features_train.csv', parse_dates=['date']).set_index('date')
        val   = pd.read_csv(TABLES_DIR / 'nowcast_features_val.csv',   parse_dates=['date']).set_index('date')
        test  = pd.read_csv(TABLES_DIR / 'nowcast_features_test.csv',  parse_dates=['date']).set_index('date')
    except Exception:
        return None
    feature_cols = [c for c in train.columns if c != TARGET_COL]
    X = pd.concat([train[feature_cols], val[feature_cols], test[feature_cols]])
    y = pd.concat([train[TARGET_COL], val[TARGET_COL], test[TARGET_COL]])
    return X, y, feature_cols


def _default_exog_row(
    feature_cols: list[str],
    X_hist: pd.DataFrame,
    y_hist: pd.Series,
    target_month: pd.Timestamp,
) -> pd.Series:
    """Build sensible default values for a SARIMAX exogenous row.

    - One-hot months m_2..m_12 and quarters q_2..q_4 are set from target_month.
    - exports_lag_k pulled from last available y values.
    - time_index incremented by 1 vs last row if present.
    - month/quarter numeric columns set from target_month.
    - others default to last observed X value.
    """
    last_row = X_hist.iloc[-1] if len(X_hist) else pd.Series(dtype=float)
    out: dict[str, float] = {}

    month_num = int(target_month.month)
    quarter_num = int((month_num - 1) // 3) + 1

    # Pre-fill with last values
    for c in feature_cols:
        try:
            out[c] = float(last_row.get(c, 0.0))
        except Exception:
            out[c] = 0.0

    # One-hot months m_2..m_12
    for k in range(2, 13):
        col = f"m_{k}"
        if col in out:
            out[col] = 1.0 if month_num == k else 0.0

    # One-hot quarters q_2..q_4
    for k in range(2, 5):
        col = f"q_{k}"
        if col in out:
            out[col] = 1.0 if quarter_num == k else 0.0

    # Numeric month / quarter columns
    if 'month' in out:
        out['month'] = float(month_num)
    if 'quarter' in out:
        out['quarter'] = float(quarter_num)

    # time_index
    if 'time_index' in out:
        try:
            out['time_index'] = float(X_hist['time_index'].iloc[-1] + 1)
        except Exception:
            out['time_index'] = float(out.get('time_index', 0.0) + 1)

    # exports_lag_k
    for c in feature_cols:
        if c.startswith('exports_lag_'):
            try:
                k = int(c.split('_')[-1])
                # For nowcasting t+1, lag k = y at t+1-k
                val = y_hist.iloc[-k]
                out[c] = float(val)
            except Exception:
                pass

    return pd.Series(out)[feature_cols]


def sarimax_nowcast_manual(
    y_hist: pd.Series,
    X_hist: pd.DataFrame,
    feature_cols: list[str],
    exog_next: pd.Series,
) -> dict:
    """Fit SARIMAX(y ~ exog) on history and forecast 1-step with provided exog_next.

    Returns dict with y_pred, lower, upper and orders used.
    """
    grid_path = TABLES['sarima'] / 'sarima_grid_aic.csv'
    order, seasonal_order = _parse_best_sarima_from_grid(grid_path) if grid_path.exists() else ((0,1,1),(1,1,1,12))

    exog_train = X_hist[feature_cols].astype(float)
    model = SARIMAX(y_hist, exog=exog_train, order=order, seasonal_order=seasonal_order,
                    enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)

    exog_next_df = exog_next[feature_cols].to_frame().T.astype(float)
    fc = res.get_forecast(steps=1, exog=exog_next_df)
    mean = float(fc.predicted_mean.iloc[0])
    ci = fc.conf_int(alpha=0.05)
    lower = float(ci.iloc[0,0]); upper = float(ci.iloc[0,1])
    return {
        'y_pred': mean,
        'lower': lower,
        'upper': upper,
        'order': order,
        'seasonal_order': seasonal_order,
    }

def xgb_nowcast_manual(features_one_row: pd.Series, X_hist: pd.DataFrame, y_hist: pd.Series) -> float:
    if HAVE_XGB and XGBRegressor is not None:
        model = cast(Any, XGBRegressor)(
            n_estimators=600,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
        )
        model.fit(X_hist, y_hist, verbose=False)
    else:
        # GradientBoostingRegressor params (closest alternatives)
        assert GBDTRegressor is not None, "GradientBoostingRegressor indisponible"
        model = cast(Any, GBDTRegressor)(
            n_estimators=600,
            learning_rate=0.05,
            max_depth=4,
            random_state=42,
        )
        model.fit(X_hist, y_hist)
    pred = float(model.predict(features_one_row.to_frame().T)[0])
    return pred

# ---------- UI ----------
st.set_page_config(page_title='Nowcasting Exportations Maroc — Mensuel', layout='wide')
st.title('Nowcasting des Exportations Marocaines (Mensuel)')

y: pd.Series | None = None
try:
    y = _load_target_series()
except Exception as e:
    st.error(f"Chargement de la série cible impossible: {e}")
    st.stop()
assert y is not None

last_month = y.index.max()
next_month = (last_month + pd.offsets.MonthBegin(1))

# Sidebar controls
st.sidebar.header('Paramètres')
mode = st.sidebar.radio('Méthode de nowcasting', ['SARIMA (automatique)','XGBoost (entrées manuelles)'])
# Streamlit n'accepte pas un format fixe de jour; utiliser un format de date standard
selected_date = st.sidebar.date_input('Mois à nowcaster', value=next_month.date(), format='YYYY-MM-DD')
if isinstance(selected_date, (list, tuple)):
    selected_date = selected_date[0]
selected_month = pd.Timestamp(selected_date)

# Main chart
fig = px.line(y.reset_index(), x='date', y=y.name or 'value', title='Exportations marocaines (MMDH) — Historique')
fig.update_layout(margin=dict(l=10,r=10,t=40,b=10))
st.plotly_chart(fig, use_container_width=True)

# Table view (last 36 months)
st.subheader('Tableau des valeurs mensuelles (36 derniers mois)')
st.dataframe(y.tail(36).reset_index().rename(columns={'date':'Date', y.name or 'value':'Exports (MMDH)'}), use_container_width=True)

# Nowcast block
st.subheader('Nowcasting du mois non publié')

if mode.startswith('SARIMA'):
    with st.spinner('Calcul SARIMA…'):
        out = sarima_nowcast_next_month(y)
    tag_month = selected_month.to_period('M').to_timestamp()
    # Si l'utilisateur a choisi un autre mois que next, on avance en one-step multi
    if tag_month != out['target_month']:
        # refit et prévoir un horizon H = diff en mois
        H = (pd.Period(tag_month, 'M') - pd.Period(y.index.max(), 'M')).n
        if H < 1:
            H = 1
        order, seas = out['order'], out['seasonal_order']
        res = SARIMAX(y, order=order, seasonal_order=seas,
                      enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        fc = res.get_forecast(steps=H)
        mean = float(fc.predicted_mean.iloc[-1])
        ci = fc.conf_int(alpha=0.05)
        lower = float(ci.iloc[-1,0]); upper = float(ci.iloc[-1,1])
        out.update({'target_month': tag_month, 'y_pred': mean, 'lower': lower, 'upper': upper})

    st.metric(label=f"Prévision SARIMA — {out['target_month'].strftime('%Y-%m')}", value=f"{out['y_pred']:.2f} MMDH")
    st.caption(f"IC 95%: [{out['lower']:.2f}, {out['upper']:.2f}] | ordre: {out['order']} saisonnier: {out['seasonal_order']}")

else:
    # XGBoost (entrées manuelles)
    loaded = load_feature_splits()
    if loaded is None:
        st.warning("Je n'ai pas trouvé les fichiers de features (nowcast_features_*). Utilisez SARIMA en attendant.")
    else:
        X_hist, y_hist, feature_cols = loaded
        st.write("Entrez les valeurs des indicateurs pour le mois à nowcaster. Par défaut, je pré-remplis avec la dernière valeur observée.")
        last_row = X_hist.iloc[-1]
        with st.form('manual_features_form'):
            cols = st.columns(3)
            inputs = {}
            for i, col in enumerate(feature_cols):
                default_val = float(last_row.get(col, 0.0))
                with cols[i % 3]:
                    inputs[col] = st.number_input(col, value=default_val, step=0.01, format='%.4f')
            submitted = st.form_submit_button('Calculer la prévision XGBoost')
        if submitted:
            x_row = pd.Series(inputs)
            with st.spinner('Entraînement rapide et prévision XGBoost…'):
                pred = xgb_nowcast_manual(x_row, X_hist, y_hist)
            st.metric(label=f"Prévision XGB — {selected_month.strftime('%Y-%m')}", value=f"{pred:.2f} MMDH")
            st.caption('Cette prévision dépend fortement des valeurs saisies manuellement. Une API de collecte automatisée est recommandée.')

st.divider()
st.caption("Astuce: en attendant l'automatisation, utilisez SARIMA pour un nowcast automatique et XGBoost si vous pouvez saisir les indicateurs manuellement.")
