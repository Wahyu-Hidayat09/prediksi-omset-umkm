import io
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    mean_absolute_percentage_error
)
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dropout, Dense

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Prediksi Omset UMKM Kuliner",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="auto"
)

# --- CUSTOM CSS DASHBOARD GELAP & RESPONSIF HP ---
st.markdown("""
    <style>
    .stApp {
        background-color: #0e1117;
        color: #f0f2f6;
    }
    section[data-testid="stSidebar"] {
        background-color: #161a22;
        border-right: 1px solid #262b36;
    }
    .app-header-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #f0f2f6;
        margin: 0 0 0.75rem 0;
        line-height: 1.25;
    }
    /* Grid KPI: 4 kolom di desktop, otomatis 2x2 di HP */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 10px;
        margin-bottom: 0.5rem;
    }
    .top-kpi-card {
        background-color: #171b24;
        border: 1px solid #2a303c;
        border-radius: 10px;
        padding: 12px 14px;
        line-height: 1.3;
    }
    .top-kpi-label {
        font-size: 0.78rem;
        color: #9aa4b2;
        margin-bottom: 4px;
    }
    .top-kpi-val {
        font-size: 1.15rem;
        font-weight: 700;
        color: #ffffff;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .top-kpi-sub {
        font-size: 0.76rem;
        color: #4ade80;
        margin-top: 2px;
    }
    /* Ukuran tombol ramah sentuhan jari */
    div.stButton > button,
    div.stFormSubmitButton > button,
    div.stDownloadButton > button {
        min-height: 46px;
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.95rem;
    }
    /* Mencegah auto-zoom browser HP saat mengetik di input */
    input, textarea, select {
        font-size: 16px !important;
    }
    @media (max-width: 768px) {
        .block-container {
            padding-top: 2.6rem !important;
            padding-left: 0.75rem !important;
            padding-right: 0.75rem !important;
            padding-bottom: 2rem !important;
        }
        .app-header-title {
            font-size: 1.22rem !important;
            margin-bottom: 0.6rem !important;
        }
        .kpi-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 8px;
        }
        .top-kpi-card {
            padding: 10px 12px;
        }
        .top-kpi-val {
            font-size: 1.02rem !important;
        }
        /* Cegah kolom Streamlit terlalu sempit di layar HP */
        div[data-testid="column"] {
            min-width: 100% !important;
            width: 100% !important;
        }
    }
    </style>
""", unsafe_allow_html=True)

# --- FUNGSI HELPER GRAFIK, KPI, ADF & EKSPOR ---
def render_kpi_grid(steps, acc_lstm, mape_lstm, acc_arima, mape_arima, best_model):
    lstm_val = f"{acc_lstm:.1f}%" if acc_lstm is not None else "-"
    lstm_sub = f"(MAPE: {mape_lstm:.1f}%)" if mape_lstm is not None else "(MAPE: -)"
    arima_val = f"{acc_arima:.1f}%" if acc_arima is not None else "-"
    arima_sub = f"(MAPE: {mape_arima:.1f}%)" if mape_arima is not None else "(MAPE: -)"
    best_val = best_model if best_model is not None else "-"

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="top-kpi-card">
                <div class="top-kpi-label">Estimasi Omset</div>
                <div class="top-kpi-val">{steps} Periode</div>
                <div class="top-kpi-sub">↗ Horizon</div>
            </div>
            <div class="top-kpi-card">
                <div class="top-kpi-label">Akurasi LSTM</div>
                <div class="top-kpi-val">{lstm_val}</div>
                <div class="top-kpi-sub">{lstm_sub}</div>
            </div>
            <div class="top-kpi-card">
                <div class="top-kpi-label">Akurasi ARIMA</div>
                <div class="top-kpi-val">{arima_val}</div>
                <div class="top-kpi-sub">{arima_sub}</div>
            </div>
            <div class="top-kpi-card">
                <div class="top-kpi-label">Model Terbaik</div>
                <div class="top-kpi-val">{best_val}</div>
                <div class="top-kpi-sub">Otomatis</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

def style_dashboard_chart(fig, title):
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#f0f2f6"), x=0.02),
        xaxis_title="",
        yaxis_title="",
        plot_bgcolor="#11151d",
        paper_bgcolor="#171b24",
        font=dict(color="#cfd6e0", size=11),
        height=330,
        margin=dict(l=8, r=8, t=68, b=18),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(23,27,36,0.75)",
            bordercolor="#2d3545",
            borderwidth=1,
            font=dict(size=10)
        ),
        hovermode="x unified"
    )
    fig.update_xaxes(showgrid=True, gridcolor="#222834", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#222834", zeroline=False)
    return fig

def run_adf_test(series_values):
    clean_vals = pd.Series(series_values).dropna().values
    if len(clean_vals) < 6:
        return {"stat": np.nan, "p_value": np.nan, "stationary": False}
    stat, p_val, _, _, _, _ = adfuller(clean_vals)
    return {
        "stat": float(stat),
        "p_value": float(p_val),
        "stationary": bool(p_val < 0.05)
    }

def convert_df_to_excel(df_export):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df_export.to_excel(writer, index=False, sheet_name="Prediksi_Omset")
    return output.getvalue()

def get_future_dates(index, steps):
    last_dt = pd.Timestamp(index[-1])
    inferred = pd.infer_freq(index)

    if inferred is not None:
        try:
            rng = pd.date_range(start=last_dt, periods=steps + 1, freq=inferred)
            return rng[1:]
        except Exception:
            pass

    if len(index) >= 2:
        median_delta = pd.Series(index).diff().dropna().median()
        if pd.notna(median_delta) and median_delta > pd.Timedelta(0):
            return pd.date_range(start=last_dt + median_delta, periods=steps, freq=median_delta)

    return pd.date_range(start=last_dt + pd.Timedelta(days=7), periods=steps, freq="7D")

# --- SISTEM LOGIN ---
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

if "nama_usaha" not in st.session_state:
    st.session_state["nama_usaha"] = "Yomicious Truck"

if not st.session_state["logged_in"]:
    st.markdown(
        """
        <style>
        div[data-testid="stForm"] {
            max-width: 400px;
            margin: 0 auto;
            background-color: #171b24;
            border: 1px solid #2a303c;
            border-radius: 12px;
            padding: 1.25rem 1.25rem 1rem 1.25rem;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div style="text-align:center; margin-top:0.5rem; margin-bottom:1rem;">
            <div style="font-size:1.35rem; font-weight:700; color:#f0f2f6;">🍽️ Prediksi Omset UMKM Kuliner</div>
            <div style="font-size:0.82rem; color:#9aa4b2; margin-top:2px;">Aplikasi Estimasi Penjualan Usaha Kuliner Kota Padang</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    with st.form("login_form"):
        st.markdown("##### 🔐 Masuk Akun Usaha")
        nama_input = st.text_input("Nama Usaha", value=st.session_state["nama_usaha"])
        username = st.text_input("Username", placeholder="Masukkan username...")
        password = st.text_input("Password", type="password", placeholder="Masukkan password...")
        submit_button = st.form_submit_button("🚀 Masuk Aplikasi", use_container_width=True)
        if submit_button:
            if username == "admin" and password == "admin123":
                st.session_state["logged_in"] = True
                st.session_state["nama_usaha"] = nama_input.strip() or "Yomicious Truck"
                st.rerun()
            else:
                st.error("Username atau Password salah!")
    st.stop()

# --- SIDEBAR KIRI ---
with st.sidebar:
    st.markdown(f"### 👤 {st.session_state['nama_usaha']}")
    st.markdown("---")

    uploaded_file = st.file_uploader(
        "📂 Upload File (CSV / XLSX)",
        type=["csv", "xlsx", "xls"],
        key="sidebar_uploader"
    )

    if uploaded_file is not None and st.session_state.get("last_file_name") != uploaded_file.name:
        st.session_state["last_file_name"] = uploaded_file.name
        st.session_state.pop("forecast_result", None)

    st.markdown("---")

    nav_items = [
        ("perbandingan", "📈 Hasil Prediksi & Perbandingan"),
        ("masa_depan", "🔮 Prediksi Omset Masa Depan"),
        ("laporan", "📋 Laporan Rangkuman Omset"),
        ("data", "📊 Data Penjualan"),
        ("saran", "💡 Saran & Rekomendasi Usaha"),
    ]
    if "active_nav" not in st.session_state:
        st.session_state["active_nav"] = "perbandingan"

    for key, label in nav_items:
        is_active = (st.session_state["active_nav"] == key)
        if st.button(
            label,
            key=f"nav_{key}",
            use_container_width=True,
            type="primary" if is_active else "secondary"
        ):
            st.session_state["active_nav"] = key
            st.rerun()

    st.markdown("---")
    if st.button("🚪 Keluar", use_container_width=True, key="sidebar_logout"):
        st.session_state["logged_in"] = False
        st.session_state.pop("forecast_result", None)
        st.rerun()

# --- LOAD & VALIDASI DATA ---
@st.cache_data
def load_sales_data(file_bytes, file_name):
    bio = io.BytesIO(file_bytes)
    if file_name.lower().endswith(".csv"):
        return pd.read_csv(bio)
    return pd.read_excel(bio)

def find_best_column(df, keywords):
    for col in df.columns:
        for kw in keywords:
            if kw in str(col).lower():
                return col
    return df.columns[0]

if "forecast_steps" not in st.session_state:
    st.session_state["forecast_steps"] = 7

# --- HEADER UTAMA ---
st.markdown('<div class="app-header-title">🍽️ Prediksi Omset UMKM Kuliner</div>', unsafe_allow_html=True)

df = None
raw_df = None
prep_summary = {}

if uploaded_file is not None:
    try:
        raw_df = load_sales_data(uploaded_file.getvalue(), uploaded_file.name)
        default_date = find_best_column(raw_df, ["tanggal", "date", "waktu", "periode", "hari"])
        default_value = find_best_column(raw_df, ["omset", "penjualan", "total", "pendapatan", "rp", "sales", "jumlah"])

        with st.expander("⚙️ Pengaturan Kolom & Parameter AI", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                date_col = st.selectbox("Kolom Tanggal", raw_df.columns, index=list(raw_df.columns).index(default_date))
            with c2:
                value_col = st.selectbox("Kolom Omset", raw_df.columns, index=list(raw_df.columns).index(default_value))
            p = st.number_input("ARIMA (p)", min_value=0, max_value=5, value=1)
            d = st.number_input("ARIMA (d)", min_value=0, max_value=2, value=1)
            q = st.number_input("ARIMA (q)", min_value=0, max_value=5, value=1)
            epochs = st.slider("LSTM Epochs", min_value=10, max_value=200, value=50, step=10)
            look_back = st.slider("LSTM Look Back", min_value=1, max_value=12, value=4)

        raw_rows = len(raw_df)
        temp_df = raw_df[[date_col, value_col]].copy()
        temp_df.columns = ["Tanggal", "Omset"]
        temp_df["Tanggal"] = pd.to_datetime(temp_df["Tanggal"], errors="coerce")
        temp_df["Omset"] = pd.to_numeric(temp_df["Omset"], errors="coerce")
        temp_df = temp_df.dropna(subset=["Tanggal"]).sort_values("Tanggal")

        missing_before_interp = int(temp_df["Omset"].isna().sum())
        temp_df["Omset"] = temp_df["Omset"].interpolate(method="linear", limit_direction="both")
        temp_df = temp_df.dropna(subset=["Omset"])
        df = temp_df.groupby("Tanggal", as_index=True)["Omset"].mean().sort_index().to_frame(name="Omset")

        adf_raw = run_adf_test(df["Omset"].values)
        diff_series = pd.Series(df["Omset"].values).diff(d).dropna() if d > 0 else pd.Series(df["Omset"].values)
        adf_diff = run_adf_test(diff_series.values)

        prep_summary = {
            "raw_rows": raw_rows,
            "clean_rows": len(df),
            "missing_interp": missing_before_interp,
            "adf_raw": adf_raw,
            "adf_diff": adf_diff
        }
    except Exception as e:
        st.error(f"Gagal membaca file: {e}")

if df is not None and len(df) >= 15:
    @st.cache_resource
    def train_models(data_index, data_values, p_val, d_val, q_val, ep_val, lb_val):
        series_df = pd.DataFrame({"Omset": data_values}, index=pd.DatetimeIndex(data_index))
        train_size = int(len(series_df) * 0.8)
        train_df = series_df.iloc[:train_size]
        test_df = series_df.iloc[train_size:]

        # Pelatihan ARIMA pada data latih
        model_arima = ARIMA(train_df["Omset"].values, order=(p_val, d_val, q_val)).fit()
        pred_arima = model_arima.predict(start=len(train_df), end=len(series_df) - 1)

        # Scaler di-fit HANYA pada data latih untuk mencegah data leakage
        scaler = MinMaxScaler(feature_range=(0, 1))
        train_scaled = scaler.fit_transform(train_df["Omset"].values.reshape(-1, 1))
        test_scaled = scaler.transform(test_df["Omset"].values.reshape(-1, 1))

        # Susun window data latih
        X_train, y_train = [], []
        for i in range(len(train_scaled) - lb_val):
            X_train.append(train_scaled[i:(i + lb_val), 0])
            y_train.append(train_scaled[i + lb_val, 0])

        # Susun window data uji dengan konteks ekor data latih
        combined_for_test = np.vstack([train_scaled[-lb_val:], test_scaled])
        X_test = []
        for i in range(len(test_scaled)):
            X_test.append(combined_for_test[i:(i + lb_val), 0])

        X_train = np.array(X_train).reshape(-1, lb_val, 1) if len(X_train) > 0 else np.empty((0, lb_val, 1))
        y_train = np.array(y_train)
        X_test = np.array(X_test).reshape(-1, lb_val, 1) if len(X_test) > 0 else np.empty((0, lb_val, 1))

        np.random.seed(42)
        tf.keras.utils.set_random_seed(42)
        model_lstm = Sequential([
            LSTM(32, activation="relu", input_shape=(lb_val, 1)),
            Dropout(0.2),
            Dense(1)
        ])
        model_lstm.compile(optimizer="adam", loss="mean_squared_error")
        if len(X_train) > 0:
            model_lstm.fit(X_train, y_train, epochs=ep_val, batch_size=4, verbose=0)

        if len(X_test) > 0:
            pred_lstm = scaler.inverse_transform(model_lstm.predict(X_test, verbose=0)).flatten()
        else:
            pred_lstm = np.array([])

        # Model ARIMA penuh & window terakhir terukur untuk prediksi masa depan
        model_arima_full = ARIMA(series_df["Omset"].values, order=(p_val, d_val, q_val)).fit()
        all_scaled = scaler.transform(series_df["Omset"].values.reshape(-1, 1)).flatten()
        last_window_scaled = all_scaled[-lb_val:] if len(all_scaled) >= lb_val else np.pad(
            all_scaled, (lb_val - len(all_scaled), 0), mode="edge"
        )

        return model_arima, model_arima_full, model_lstm, scaler, last_window_scaled, pred_arima, pred_lstm, test_df

    with st.spinner("Memproses model ARIMA & LSTM..."):
        (
            model_arima_fit,
            model_arima_full,
            model_lstm_fit,
            lstm_scaler,
            last_window_scaled,
            pred_arima,
            pred_lstm,
            test_df,
        ) = train_models(
            tuple(df.index), tuple(df["Omset"].values), p, d, q, epochs, look_back
        )

    m_len = min(len(pred_arima), len(pred_lstm), len(test_df))
    actual_vals = test_df["Omset"].values[-m_len:]
    pred_arima_eval = pred_arima[-m_len:]
    pred_lstm_eval = pred_lstm[-m_len:]
    eval_dates = test_df.index[-m_len:]

    # Hitung Metrik Evaluasi (MAE, RMSE, MAPE, dan Akurasi)
    mae_lstm = mean_absolute_error(actual_vals, pred_lstm_eval)
    rmse_lstm = root_mean_squared_error(actual_vals, pred_lstm_eval)
    mape_lstm = mean_absolute_percentage_error(actual_vals, pred_lstm_eval) * 100

    mae_arima = mean_absolute_error(actual_vals, pred_arima_eval)
    rmse_arima = root_mean_squared_error(actual_vals, pred_arima_eval)
    mape_arima = mean_absolute_percentage_error(actual_vals, pred_arima_eval) * 100

    acc_lstm = max(0.0, 100.0 - mape_lstm)
    acc_arima = max(0.0, 100.0 - mape_arima)
    best_model = "LSTM" if acc_lstm >= acc_arima else "ARIMA"

    render_kpi_grid(
        st.session_state["forecast_steps"],
        acc_lstm,
        mape_lstm,
        acc_arima,
        mape_arima,
        best_model
    )

    st.markdown("---")

    active_nav = st.session_state["active_nav"]

    if active_nav == "data":
        st.markdown("#### 📋 Data Penjualan")
        st.dataframe(raw_df, use_container_width=True, hide_index=True)

    elif active_nav == "laporan":
        st.markdown("#### 📈 Laporan Rangkuman Omset")
        c_m1, c_m2, c_m3 = st.columns(3)
        c_m1.metric("Total Omset", f"Rp {df['Omset'].sum():,.0f}")
        c_m2.metric("Rata-Rata Omset", f"Rp {round(df['Omset'].mean()):,.0f}")
        c_m3.metric("Omset Tertinggi", f"Rp {df['Omset'].max():,.0f}")

        fig_rep = go.Figure()
        fig_rep.add_trace(go.Scatter(
            x=df.index, y=df["Omset"],
            mode="lines+markers", name="Data Aktual",
            line=dict(color="#10b981", width=2.2)
        ))
        fig_rep = style_dashboard_chart(fig_rep, "Grafik Rangkuman Omset")
        st.plotly_chart(fig_rep, use_container_width=True, config={"displayModeBar": False})

        st.markdown("#### 🧪 Uji Stasioneritas (ADF Test) & Prapemrosesan")
        adf_raw = prep_summary.get("adf_raw", {})
        adf_diff = prep_summary.get("adf_diff", {})
        adf_df = pd.DataFrame({
            "Tahap": ["Data Awal (Level)", f"Differencing Orde d={d}"],
            "ADF Statistic": [
                f"{adf_raw.get('stat', np.nan):.4f}" if pd.notna(adf_raw.get("stat")) else "-",
                f"{adf_diff.get('stat', np.nan):.4f}" if pd.notna(adf_diff.get("stat")) else "-"
            ],
            "p-value": [
                f"{adf_raw.get('p_value', np.nan):.4f}" if pd.notna(adf_raw.get("p_value")) else "-",
                f"{adf_diff.get('p_value', np.nan):.4f}" if pd.notna(adf_diff.get("p_value")) else "-"
            ],
            "Status (p < 0.05)": [
                "Stasioner" if adf_raw.get("stationary") else "Non-Stasioner",
                "Stasioner" if adf_diff.get("stationary") else "Non-Stasioner"
            ]
        })
        st.dataframe(adf_df, use_container_width=True, hide_index=True)
        st.caption(
            f"Baris awal: {prep_summary.get('raw_rows', 0)} | "
            f"Interpolasi linier: {prep_summary.get('missing_interp', 0)} nilai kosong | "
            f"Data siap uji/latih: {prep_summary.get('clean_rows', 0)} baris (80:20)."
        )

    elif active_nav == "masa_depan":
        st.markdown("#### 🔮 Prediksi Omset Masa Depan")
        col_f1, col_f2 = st.columns([2, 1])
        with col_f1:
            steps_val = st.slider(
                "Pilih jumlah periode ke depan:",
                min_value=1,
                max_value=30,
                value=st.session_state["forecast_steps"]
            )
        with col_f2:
            model_choice = st.selectbox(
                "Pilih model prediksi:",
                options=["Terbaik Otomatis", "ARIMA", "LSTM"],
                index=0
            )
        st.session_state["forecast_steps"] = steps_val

        selected_model = best_model if model_choice == "Terbaik Otomatis" else model_choice

        if st.button("✨ Hitung Perkiraan Omset", use_container_width=True):
            if selected_model == "ARIMA":
                fc_vals = np.asarray(model_arima_full.forecast(steps=steps_val), dtype=float)
            else:
                current_window = last_window_scaled.copy()
                fc_scaled = []
                for _ in range(steps_val):
                    x_input = current_window.reshape(1, look_back, 1)
                    next_val = float(model_lstm_fit.predict(x_input, verbose=0)[0, 0])
                    fc_scaled.append(next_val)
                    current_window = np.append(current_window[1:], next_val)
                fc_vals = lstm_scaler.inverse_transform(np.array(fc_scaled).reshape(-1, 1)).flatten()

            fut_dates = get_future_dates(df.index, steps_val)

            disp_df = pd.DataFrame({
                "Tanggal": fut_dates.strftime("%Y-%m-%d"),
                "Model": selected_model,
                "Perkiraan Omset": np.round(fc_vals, 0).astype(int)
            })
            st.session_state["forecast_result"] = {
                "steps": steps_val,
                "model": selected_model,
                "total": int(round(np.sum(fc_vals))),
                "disp_df": disp_df,
                "fut_dates": fut_dates,
                "fc_vals": fc_vals
            }

        if "forecast_result" in st.session_state:
            res = st.session_state["forecast_result"]
            st.success(
                f"Total estimasi {res['steps']} periode ke depan (**{res['model']}**): "
                f"**Rp {res['total']:,.0f}**"
            )
            st.dataframe(res["disp_df"], use_container_width=True, hide_index=True)

            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "📥 Unduh CSV",
                    data=res["disp_df"].to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"prediksi_omset_{res['model'].lower()}_{res['steps']}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            with d2:
                st.download_button(
                    "📊 Unduh Excel",
                    data=convert_df_to_excel(res["disp_df"]),
                    file_name=f"prediksi_omset_{res['model'].lower()}_{res['steps']}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True
                )

    elif active_nav == "saran":
        st.markdown("#### 💡 Saran & Rekomendasi Usaha")
        st.markdown(
            f"""
            Rekomendasi berbasis hasil pemodelan (**{best_model}**, akurasi **{max(acc_lstm, acc_arima):.1f}%**) untuk **{st.session_state["nama_usaha"]}**:

            1. **📦 Pembelian Bahan Baku Tepat Jumlah** — Sesuaikan belanja bahan baku segar dengan proyeksi omset agar stok tercukupi tanpa banyak terbuang.
            2. **👨‍🍳 Penjadwalan Karyawan** — Tambah kesiapan staf dapur dan layanan pada periode puncak penjualan.
            3. **🏷️ Promo Periode Sepi** — Siapkan paket hemat atau promo pesan-antar pada periode yang cenderung melandai.
            """
        )

    else:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df.index, y=df["Omset"],
            mode="lines+markers", name="Data Aktual",
            line=dict(color="#10b981", width=2.2),
            fill="tozeroy", fillcolor="rgba(16, 185, 129, 0.08)"
        ))
        fig.add_trace(go.Scatter(
            x=eval_dates, y=pred_lstm_eval,
            mode="lines+markers", name="Prediksi LSTM",
            line=dict(color="#f59e0b", width=2)
        ))
        fig.add_trace(go.Scatter(
            x=eval_dates, y=pred_arima_eval,
            mode="lines+markers", name="Prediksi ARIMA",
            line=dict(color="#f87171", width=2, dash="dash")
        ))
        fig = style_dashboard_chart(fig, "Perbandingan Aktual vs LSTM & ARIMA")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        st.markdown("#### 📐 Ringkasan Metrik Evaluasi Model (Data Uji)")
        eval_metrics_df = pd.DataFrame({
            "Model": ["LSTM", f"ARIMA({p},{d},{q})"],
            "MAE (Rp)": [f"Rp {mae_lstm:,.0f}", f"Rp {mae_arima:,.0f}"],
            "RMSE (Rp)": [f"Rp {rmse_lstm:,.0f}", f"Rp {rmse_arima:,.0f}"],
            "MAPE (%)": [f"{mape_lstm:.2f}%", f"{mape_arima:.2f}%"],
            "Akurasi (%)": [f"{acc_lstm:.2f}%", f"{acc_arima:.2f}%"]
        })
        st.dataframe(eval_metrics_df, use_container_width=True, hide_index=True)

else:
    render_kpi_grid(st.session_state["forecast_steps"], None, None, None, None, None)

    st.markdown("---")
    if uploaded_file is None:
        st.info("👈 Buka menu sidebar lalu unggah file catatan penjualan (`.csv` atau `.xlsx`).")
    else:
        valid_rows = len(df) if df is not None else 0
        st.warning(
            f"Data valid setelah pembersihan hanya **{valid_rows} baris** (minimal **15 baris** diperlukan). "
            "Periksa apakah format tanggal dan angka omset sudah valid tanpa teks atau simbol mata uang."
        )
