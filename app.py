import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

# Konfigurasi Halaman
st.set_page_config(
    page_title="E-Commerce Sales & Promo Impact Dashboard",
    page_icon="📊",
    layout="wide"
)

# Load Data & Filter ke periode fokus (1 Jan - 25 Mar 2024)
@st.cache_data
def load_data():
    df = pd.read_csv('ecommerce_customer_behavior_dataset_v2.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df_focus = df[(df['Date'] >= '2024-01-01') & (df['Date'] <= '2024-03-25')].copy()
    df_focus['Bulan'] = df_focus['Date'].dt.to_period('M').astype(str)
    df_focus['Promo_Status'] = np.where(df_focus['Discount_Amount'] > 0, 'Berdiskon', 'Tanpa Diskon')
    return df_focus

# Latih Model Random Forest Regressor Langsung dari df_focus (tanpa file .joblib)
@st.cache_resource
def train_model(df_focus):
    features = [
        'Age', 'Gender', 'City', 'Product_Category', 'Discount_Amount',
        'Payment_Method', 'Device_Type', 'Session_Duration_Minutes',
        'Pages_Viewed', 'Is_Returning_Customer', 'Delivery_Time_Days', 'Customer_Rating'
    ]
    X = df_focus[features]
    y = df_focus['Total_Amount']

    num_cols = X.select_dtypes(include=['int64', 'float64', 'bool']).columns.tolist()
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', 'passthrough', num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
        ]
    )

    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        ))
    ])
    model.fit(X, y)
    return model, features

df_focus = load_data()
model, features = train_model(df_focus)

# Sidebar Filter
st.sidebar.header("Filter Data")

# Filter Tanggal (Default: 1 Jan 2024 - 25 Mar 2024)
min_date = df_focus['Date'].min().date()
max_date = df_focus['Date'].max().date()

date_range = st.sidebar.date_input(
    "Pilih Rentang Tanggal (Q1 2024):",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)
selected_city = st.sidebar.multiselect(
    "Pilih Kota (City):",
    options=sorted(df_focus['City'].unique()),
    default=sorted(df_focus['City'].unique())
)
selected_cat = st.sidebar.multiselect(
    "Pilih Kategori Produk:",
    options=sorted(df_focus['Product_Category'].unique()),
    default=sorted(df_focus['Product_Category'].unique())
)

# Tangani kondisi saat pengguna baru memilih 1 tanggal di kalender
if len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date = end_date = date_range[0]

df_filtered = df_focus[
    (df_focus['Date'].dt.date >= start_date) &
    (df_focus['Date'].dt.date <= end_date) &
    (df_focus['City'].isin(selected_city)) &
    (df_focus['Product_Category'].isin(selected_cat))
]
if df_filtered.empty:
    st.warning("Tidak ada transaksi pada rentang tanggal dan filter yang dipilih.")
    st.stop()

# Judul Utama
st.title("📊 E-Commerce Sales & Promotional Impact Dashboard")
st.caption("Analisis Transaksi & Efektivitas Diskon Periode 1 Januari – 25 Maret 2024 (10 Kota di Turki)")

# KPI Metrics
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Transaksi", f"{len(df_filtered):,}")
col2.metric("Total Penjualan (Total_Amount)", f"{df_filtered['Total_Amount'].sum():,.2f}")
col3.metric("Rata-rata Diskon", f"{df_filtered['Discount_Amount'].mean():,.2f}")
col4.metric("Rata-rata Rating", f"{df_filtered['Customer_Rating'].mean():.2f} / 5")

st.divider()

# Tabs Navigasi
tab1, tab2, tab3 = st.tabs([
    "📈 Ringkasan & Tren Penjualan",
    "🎯 Efektivitas Diskon & Rating",
    "🤖 Prediksi Total_Amount (ML)"
])

# ================= TAB 1: TREN & DISTRIBUSI =================
with tab1:
    st.subheader("1. Tren Transaksi & Nilai Penjualan Bulanan")
    monthly = df_filtered.groupby('Bulan').agg(
        Total_Transaksi=('Order_ID', 'count'),
        Total_Penjualan=('Total_Amount', 'sum')
    ).reset_index()

    fig1, ax1 = plt.subplots(figsize=(9, 4))
    sns.barplot(data=monthly, x='Bulan', y='Total_Penjualan', color='steelblue', ax=ax1)
    ax1.set_title("Total Nilai Penjualan per Bulan")
    ax1.set_ylabel("Total_Amount")
    st.pyplot(fig1)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("2. Penjualan per Kategori Produk")
        cat_sales = df_filtered.groupby('Product_Category')['Total_Amount'].sum().sort_values(ascending=False)
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        sns.barplot(x=cat_sales.values, y=cat_sales.index, palette='viridis', ax=ax2)
        ax2.set_xlabel("Total_Amount")
        st.pyplot(fig2)

    with c2:
        st.subheader("3. Penjualan per Kota")
        city_sales = df_filtered.groupby('City')['Total_Amount'].sum().sort_values(ascending=False)
        fig3, ax3 = plt.subplots(figsize=(7, 4))
        sns.barplot(x=city_sales.values, y=city_sales.index, palette='mako', ax=ax3)
        ax3.set_xlabel("Total_Amount")
        st.pyplot(fig3)

# ================= TAB 2: EFEKTIVITAS DISKON =================
with tab2:
    st.subheader("4. Perbandingan Transaksi Berdiskon vs Tanpa Diskon")
    promo_comp = df_filtered.groupby('Promo_Status').agg(
        Jumlah_Transaksi=('Order_ID', 'count'),
        Rata2_Total_Amount=('Total_Amount', 'mean'),
        Rata2_Quantity=('Quantity', 'mean'),
        Rata2_Rating=('Customer_Rating', 'mean')
    ).reset_index()
    st.dataframe(promo_comp, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Rata-rata Total_Amount: Diskon vs Non-Diskon")
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        sns.barplot(data=promo_comp, x='Promo_Status', y='Rata2_Total_Amount', palette='Set2', ax=ax4)
        st.pyplot(fig4)

    with c4:
        st.subheader("Korelasi Diskon, Kuantitas & Kepuasan")
        corr_cols = ['Discount_Amount', 'Quantity', 'Total_Amount', 'Is_Returning_Customer', 'Customer_Rating']
        fig5, ax5 = plt.subplots(figsize=(6, 4))
        sns.heatmap(df_filtered[corr_cols].corr(), annot=True, cmap='coolwarm', fmt='.2f', ax=ax5)
        st.pyplot(fig5)

# ================= TAB 3: PREDIKSI ML =================
with tab3:
    st.subheader("Simulasi Prediksi Nilai Transaksi (Random Forest Regressor)")
    st.write("Model dilatih langsung menggunakan **Random Forest Regressor** dengan 12 fitur tanpa `Unit_Price` dan `Quantity` untuk menghindari *data leakage*.")

    with st.form("prediction_form"):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            age = st.number_input("Usia (Age)", min_value=18, max_value=75, value=32)
            gender = st.selectbox("Gender", sorted(df_focus['Gender'].unique()))
            city = st.selectbox("Kota (City)", sorted(df_focus['City'].unique()))
            category = st.selectbox("Kategori Produk", sorted(df_focus['Product_Category'].unique()))
        with col_b:
            discount = st.number_input("Nominal Diskon (Discount_Amount)", min_value=0.0, max_value=7000.0, value=150.0)
            payment = st.selectbox("Metode Pembayaran", sorted(df_focus['Payment_Method'].unique()))
            device = st.selectbox("Perangkat (Device_Type)", sorted(df_focus['Device_Type'].unique()))
            is_returning = st.selectbox("Pelanggan Lama?", [True, False])
        with col_c:
            session_dur = st.number_input("Durasi Sesi (Menit)", min_value=1, max_value=60, value=16)
            pages = st.number_input("Halaman Dilihat (Pages_Viewed)", min_value=1, max_value=30, value=11)
            delivery = st.number_input("Lama Pengiriman (Hari)", min_value=1, max_value=30, value=5)
            rating = st.slider("Rating Pelanggan", min_value=1, max_value=5, value=4)

        submitted = st.form_submit_button("Prediksi Total_Amount")

    if submitted:
        input_data = pd.DataFrame([{
            'Age': age,
            'Gender': gender,
            'City': city,
            'Product_Category': category,
            'Discount_Amount': discount,
            'Payment_Method': payment,
            'Device_Type': device,
            'Session_Duration_Minutes': session_dur,
            'Pages_Viewed': pages,
            'Is_Returning_Customer': is_returning,
            'Delivery_Time_Days': delivery,
            'Customer_Rating': rating
        }])[features]

        hasil_prediksi = model.predict(input_data)[0]
        st.success(f"💰 Estimasi Prediksi **Total_Amount**: **{hasil_prediksi:,.2f}**")