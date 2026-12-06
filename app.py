import io
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_percentage_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Prediksi Omset UMKM Kuliner",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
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
    .top-kpi-card {
        background-color: #171b24;
        border: 1px solid #2a303c;
        border-radius: 8px;
        padding: 10px 14px;
        line-height: 1.25;
    }
    .top-kpi-label {
        font-size: 0.78rem;
        color: #9aa4b2;
        margin-bottom: 2px;
    }
    .top-kpi-val {
        font-size: 1.15rem;
        font-weight: 700;
        color: #ffffff;
    }
    .top-kpi-sub {
        font-size: 0.75rem;
        color: #4ade80;
    }
    div.stButton > button,
    div.stFormSubmitButton > button,
    div.stDownloadButton > button {
        min-height: 44px;
        border-radius: 8px;
        font-weight: 600;
    }
    @media (max-width: 768px) {
        .block-container {
            padding-top: 1rem !important;
            padding-left: 0.8rem !important;
            padding-right: 0.8rem !important;
        }
        h1 {
            font-size: 1.35rem !important;
        }
        .top-kpi-val {
            font-size: 1rem !important;
        }
    }
    </style>
""", unsafe_allow_html=True)

# --- FUNGSI HELPER GRAFIK & EKSPOR ---
def style_dashboard_chart(fig, title):
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#f0f2f6")),
        xaxis_title="",
        yaxis_title="",
        plot_bgcolor="#11151d",
        paper_bgcolor="#171b24",
        font=dict(color="#cfd6e0"),
        height=410,
        margin=dict(l=10, r=10, t=45, b=20),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=0.98,
            xanchor="right",
            x=0.99,
            bgcolor="rgba(23,27,36,0.85)",
            bordercolor="#2d3545",
            borderwidth=1,
            font=dict(size=11)
        ),
        hovermode="x unified"
    )
    fig.update_xaxes(showgrid=True, gridcolor="#222834", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#222834", zeroline=False)
    return fig

def convert_df_to_excel(df_export):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df_export.to_excel(writer, index=False, sheet_name="Prediksi_Omset")
    return output.getvalue()

# --- SISTEM LOGIN ---
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

if "nama_usaha" not in st.session_state:
    st.session_state["nama_usaha"] = "Yomicious Truck"

if not st.session_state["logged_in"]:
    st.title("🍽️ Prediksi Omset UMKM Kuliner")
    st.caption("Aplikasi Estimasi Penjualan Usaha Kuliner Kota Padang")
    st.markdown("---")
    with st.form("login_form"):
        st.subheader("🔐 Masuk Akun Usaha")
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

# --- SIDEBAR KIRI (SATU-SATUNYA MENU NAVIGASI) ---
with st.sidebar:
    st.markdown(f"### 👤 {st.session_state['nama_usaha']}")
    st.markdown("---")

    nav_items = [
        ("data", "📊 Data Penjualan"),
        ("perbandingan", "📈 Hasil Prediksi & Perbandingan"),
        ("laporan", "📋 Laporan Rangkuman Omset"),
        ("masa_depan", "🔮 Prediksi Omset Masa Depan"),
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
    uploaded_file = st.file_uploader(
        "Upload File (CSV / XLSX)",
        type=["csv", "xlsx", "xls"],
        key="sidebar_uploader"
    )

    if uploaded_file is not None and st.session_state.get("last_file_name") != uploaded_file.name:
        st.session_state["last_file_name"] = uploaded_file.name
        st.session_state.pop("forecast_result", None)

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

# --- HEADER UTAMA + KPI KANAN ATAS ---
head_left, head_right = st.columns([5, 5])
with head_left:
    st.markdown("## 🍽️ Prediksi Omset UMKM Kuliner")

df = None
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

        temp_df = raw_df[[date_col, value_col]].copy()
        temp_df.columns = ["Tanggal", "Omset"]
        temp_df["Tanggal"] = pd.to_datetime(temp_df["Tanggal"], errors="coerce")
        temp_df["Omset"] = pd.to_numeric(temp_df["Omset"], errors="coerce")
        temp_df.dropna(inplace=True)
        temp_df.sort_values("Tanggal", inplace=True)
        temp_df.set_index("Tanggal", inplace=True)
        df = temp_df
    except Exception as e:
        st.error(f"Gagal membaca file: {e}")

if df is not None and len(df) >= 15:
    @st.cache_resource
    def train_models(data_index, data_values, p_val, d_val, q_val, ep_val, lb_val):
        series_df = pd.DataFrame({"Omset": data_values}, index=pd.DatetimeIndex(data_index))
        train_size = int(len(series_df) * 0.8)
        train_df = series_df.iloc[:train_size]
        test_df = series_df.iloc[train_size:]

        model_arima = ARIMA(train_df["Omset"].values, order=(p_val, d_val, q_val)).fit()
        pred_arima = model_arima.predict(start=len(train_df), end=len(series_df) - 1)

        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_vals = scaler.fit_transform(series_df["Omset"].values.reshape(-1, 1))

        X_all, y_all = [], []
        for i in range(len(scaled_vals) - lb_val):
            X_all.append(scaled_vals[i:(i + lb_val), 0])
            y_all.append(scaled_vals[i + lb_val, 0])
        X_all = np.array(X_all).reshape(-1, lb_val, 1)
        y_all = np.array(y_all)

        train_len_lstm = max(1, train_size - lb_val)
        X_train, y_train = X_all[:train_len_lstm], y_all[:train_len_lstm]
        X_test = X_all[train_len_lstm:]

        tf.keras.utils.set_random_seed(42)
        model_lstm = Sequential([
            LSTM(32, activation="relu", input_shape=(lb_val, 1)),
            Dense(1)
        ])
        model_lstm.compile(optimizer="adam", loss="mean_squared_error")
        model_lstm.fit(X_train, y_train, epochs=ep_val, batch_size=4, verbose=0)

        pred_lstm = scaler.inverse_transform(model_lstm.predict(X_test, verbose=0)).flatten()
        return model_arima, pred_arima, pred_lstm, test_df

    with st.spinner("Memproses model ARIMA & LSTM..."):
        model_arima_fit, pred_arima, pred_lstm, test_df = train_models(
            tuple(df.index), tuple(df["Omset"].values), p, d, q, epochs, look_back
        )

    m_len = min(len(pred_arima), len(pred_lstm), len(test_df))
    actual_vals = test_df["Omset"].values[-m_len:]
    pred_arima_eval = pred_arima[-m_len:]
    pred_lstm_eval = pred_lstm[-m_len:]
    eval_dates = test_df.index[-m_len:]

    mape_lstm = mean_absolute_percentage_error(actual_vals, pred_lstm_eval) * 100
    mape_arima = mean_absolute_percentage_error(actual_vals, pred_arima_eval) * 100
    acc_lstm = max(0.0, 100.0 - mape_lstm)
    acc_arima = max(0.0, 100.0 - mape_arima)
    best_model = "LSTM" if acc_lstm >= acc_arima else "ARIMA"

    with head_right:
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(
                f"""<div class="top-kpi-card">
                    <div class="top-kpi-label">Estimasi Omset</div>
                    <div class="top-kpi-val">{st.session_state["forecast_steps"]} Periode</div>
                    <div class="top-kpi-sub">↗ Horizon</div>
                </div>""",
                unsafe_allow_html=True
            )
        with k2:
            st.markdown(
                f"""<div class="top-kpi-card">
                    <div class="top-kpi-label">Akurasi LSTM</div>
                    <div class="top-kpi-val">{acc_lstm:.1f}%</div>
                    <div class="top-kpi-sub">(MAPE: {mape_lstm:.1f}%)</div>
                </div>""",
                unsafe_allow_html=True
            )
        with k3:
            st.markdown(
                f"""<div class="top-kpi-card">
                    <div class="top-kpi-label">Akurasi ARIMA</div>
                    <div class="top-kpi-val">{acc_arima:.1f}%</div>
                    <div class="top-kpi-sub">(MAPE: {mape_arima:.1f}%)</div>
                </div>""",
                unsafe_allow_html=True
            )
        with k4:
            st.markdown(
                f"""<div class="top-kpi-card">
                    <div class="top-kpi-label">Model Terbaik:</div>
                    <div class="top-kpi-val">{best_model}</div>
                    <div class="top-kpi-sub">&nbsp;</div>
                </div>""",
                unsafe_allow_html=True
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

    elif active_nav == "masa_depan":
        st.markdown("#### 🔮 Prediksi Omset Masa Depan")
        steps_val = st.slider(
            "Pilih jumlah periode ke depan:",
            min_value=1,
            max_value=30,
            value=st.session_state["forecast_steps"]
        )
        st.session_state["forecast_steps"] = steps_val

        if st.button("✨ Hitung Perkiraan Omset", use_container_width=True):
            fc_vals = model_arima_fit.forecast(steps=steps_val)
            last_dt = df.index[-1]
            freq = pd.infer_freq(df.index) or "7D"
            step_days = 7 if "7D" in str(freq) or "W" in str(freq) else 1
            fut_dates = pd.date_range(start=last_dt + pd.Timedelta(days=step_days), periods=steps_val, freq=freq)

            disp_df = pd.DataFrame({
                "Tanggal": fut_dates.strftime("%Y-%m-%d"),
                "Perkiraan Omset": np.round(fc_vals, 0).astype(int)
            })
            st.session_state["forecast_result"] = {
                "steps": steps_val,
                "total": int(round(np.sum(fc_vals))),
                "disp_df": disp_df,
                "fut_dates": fut_dates,
                "fc_vals": fc_vals
            }

        if "forecast_result" in st.session_state:
            res = st.session_state["forecast_result"]
            st.success(f"Total estimasi {res['steps']} periode ke depan: **Rp {res['total']:,.0f}**")
            st.dataframe(res["disp_df"], use_container_width=True, hide_index=True)

            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "📥 Unduh CSV",
                    data=res["disp_df"].to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"prediksi_omset_{res['steps']}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            with d2:
                st.download_button(
                    "📊 Unduh Excel",
                    data=convert_df_to_excel(res["disp_df"]),
                    file_name=f"prediksi_omset_{res['steps']}.xlsx",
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
        fig = style_dashboard_chart(fig, "Perbandingan Data Aktual vs Prediksi LSTM & ARIMA")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

else:
    with head_right:
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown("""<div class="top-kpi-card"><div class="top-kpi-label">Estimasi Omset</div><div class="top-kpi-val">7 Periode</div><div class="top-kpi-sub">↗ Horizon</div></div>""", unsafe_allow_html=True)
        k2.markdown("""<div class="top-kpi-card"><div class="top-kpi-label">Akurasi LSTM</div><div class="top-kpi-val">-</div><div class="top-kpi-sub">(MAPE: -)</div></div>""", unsafe_allow_html=True)
        k3.markdown("""<div class="top-kpi-card"><div class="top-kpi-label">Akurasi ARIMA</div><div class="top-kpi-val">-</div><div class="top-kpi-sub">(MAPE: -)</div></div>""", unsafe_allow_html=True)
        k4.markdown("""<div class="top-kpi-card"><div class="top-kpi-label">Model Terbaik:</div><div class="top-kpi-val">-</div><div class="top-kpi-sub">&nbsp;</div></div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.info("👈 Silakan unggah file catatan penjualan (`.csv` atau `.xlsx`) pada panel **Upload File** di sidebar kiri.")