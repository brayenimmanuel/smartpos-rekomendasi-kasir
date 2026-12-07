import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="SmartPOS — Rekomendasi Cross-Selling Kasir",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS untuk mempercantik tampilan kartu & tipografi
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1E3A8A 0%, #2563EB 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.5rem;
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.8rem;
        font-weight: 700;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        font-size: 0.95rem;
        opacity: 0.9;
    }
    .rec-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-top: 4px solid #3B82F6;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .rec-rank {
        font-size: 0.8rem;
        font-weight: 700;
        color: #60A5FA;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .rec-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0.3rem 0;
    }
    .rec-prob {
        font-size: 1.8rem;
        font-weight: 800;
        color: #34D399;
    }
    .rec-lift {
        display: inline-block;
        background-color: rgba(52, 211, 153, 0.15);
        color: #34D399;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-top: 0.4rem;
    }
</style>
""", unsafe_allow_html=True)

TARGET_PRODUCTS = [
    "mineral water", "eggs", "spaghetti", "french fries", "chocolate",
    "green tea", "milk", "ground beef", "frozen vegetables", "pancakes",
    "burgers", "cake", "cookies", "olive oil", "tomatoes"
]

# ==============================================================================
# PIPELINE PREPROCESSING & MODELLING
# ==============================================================================
@st.cache_resource(show_spinner="Menyiapkan model Multi-Target...")
def load_and_train_models():
    df_raw = pd.read_csv("Market_Basket_Optimisation.csv", header=None)
    
    transactions = []
    for _, row in df_raw.iterrows():
        items = set()
        for val in row.dropna():
            cleaned = str(val).strip().lower()
            if cleaned and cleaned != "nan":
                items.add(cleaned)
        transactions.append(list(items))
    
    all_unique_items = sorted(list(set(item for t in transactions for item in t)))
    encoded_rows = [{item: (1 if item in t else 0) for item in all_unique_items} for t in transactions]
    df_encoded = pd.DataFrame(encoded_rows)
    
    min_support_count = int(np.ceil(0.01 * len(df_encoded)))
    item_counts = df_encoded.sum()
    frequent_items = item_counts[item_counts >= min_support_count].index.tolist()
    df_filtered = df_encoded[frequent_items].copy()
    
    df_filtered["jumlah_item_keranjang"] = df_filtered.sum(axis=1)
    scaler = MinMaxScaler()
    df_filtered["jumlah_item_norm"] = scaler.fit_transform(df_filtered[["jumlah_item_keranjang"]])
    
    baseline_prob = (df_filtered[frequent_items].sum() / len(df_filtered)).to_dict()
    train_df, _ = train_test_split(df_filtered, test_size=0.20, random_state=42)
    
    valid_targets = [t for t in TARGET_PRODUCTS if t in frequent_items]
    feature_cols = frequent_items + ["jumlah_item_norm"]
    
    models_lr = {}
    models_rf = {}
    
    for target in valid_targets:
        X_train = train_df[feature_cols].copy()
        X_train[target] = 0
        y_train = train_df[target]
        
        lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        lr.fit(X_train, y_train)
        models_lr[target] = lr
        
        rf = RandomForestClassifier(
            n_estimators=100, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1
        )
        rf.fit(X_train, y_train)
        models_rf[target] = rf
        
    return frequent_items, valid_targets, scaler, baseline_prob, models_lr, models_rf

try:
    frequent_items, valid_targets, scaler, baseline_prob, models_lr, models_rf = load_and_train_models()
except FileNotFoundError:
    st.error("❌ File `Market_Basket_Optimisation.csv` tidak ditemukan di folder yang sama dengan `app.py`.")
    st.stop()

# ==============================================================================
# HEADER BANNER
# ==============================================================================
st.markdown("""
<div class="main-header">
    <h1>🛒 SmartPOS — Sistem Rekomendasi Cross-Selling Kasir</h1>
    <p>Implementasi Multi-Target Supervised Classification (CRISP-DM Deployment) untuk Meningkatkan Basket Size Transaksi Ritel</p>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# SIDEBAR PENGATURAN
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Konfigurasi Model")
    algo_choice = st.radio(
        "Algoritma Klasifikasi:",
        ["Logistic Regression (Balanced)", "Random Forest (Balanced)"],
        help="Menggunakan class_weight='balanced' untuk mengatasi ketimpangan kelas."
    )
    
    mode_choice = st.radio(
        "Mode Prediksi Kasir:",
        ["Otomatis (Top 3 Rekomendasi)", "Cek Target Produk Spesifik"]
    )
    
    specific_target = None
    if mode_choice == "Cek Target Produk Spesifik":
        specific_target = st.selectbox(
            "Pilih Produk Target:",
            options=valid_targets,
            format_func=lambda x: x.title()
        )
        
    st.divider()
    st.markdown("### 📖 Panduan Metrik")
    st.info(
        "**1. Kecenderungan (%):**\n"
        "Probabilitas pelanggan akan membeli produk tersebut berdasarkan isi keranjang saat ini.\n\n"
        "**2. Lift Ratio (x):**\n"
        "Rasio kenaikan peluang dibanding rata-rata normal. Nilai **> 1.0x** menandakan asosiasi positif yang kuat."
    )
    st.caption("Dataset: Market Basket Optimisation (75 Produk Utama | 15 Target Unggulan)")

# ==============================================================================
# KONTEN UTAMA
# ==============================================================================
col_input, col_output = st.columns([1, 1.45], gap="large")

with col_input:
    st.subheader("1️⃣ Keranjang Belanja Saat Ini")
    
    if "basket_items" not in st.session_state:
        st.session_state["basket_items"] = [
            i for i in ["spaghetti", "olive oil"] if i in frequent_items
        ]

    selected_basket = st.multiselect(
        "Pilih atau ketik barang yang dibeli pelanggan:",
        options=frequent_items,
        default=st.session_state["basket_items"],
        format_func=lambda x: x.title(),
        placeholder="Cari dari 75 produk utama..."
    )
    st.session_state["basket_items"] = selected_basket
    
    st.markdown("**⚡ Skenario Uji Coba Cepat:**")
    p1, p2, p3, p4 = st.columns(4)
    if p1.button("🍝 Pasta", width="stretch"):
        st.session_state["basket_items"] = [i for i in ["spaghetti", "olive oil"] if i in frequent_items]
        st.rerun()
    if p2.button("🍔 Burger", width="stretch"):
        st.session_state["basket_items"] = [i for i in ["burgers", "french fries"] if i in frequent_items]
        st.rerun()
    if p3.button("☕ Tea Time", width="stretch"):
        st.session_state["basket_items"] = [i for i in ["black tea"] if i in frequent_items]
        st.rerun()
    if p4.button("🗑️ Kosong", width="stretch"):
        st.session_state["basket_items"] = []
        st.rerun()

    st.divider()
    # Tampilan Struk Mini
    with st.container(border=True):
        st.markdown("#### 🧾 Ringkasan Struk Kasir")
        if len(selected_basket) == 0:
            st.caption("Belum ada item dipilih (0 item).")
        else:
            for idx, item in enumerate(selected_basket, 1):
                st.write(f"**{idx}.** {item.title()}")
            st.caption(f"Total Item di Keranjang: **{len(selected_basket)} produk**")

with col_output:
    st.subheader("2️⃣ Rekomendasi Produk Tambahan")
    
    if len(selected_basket) == 0:
        st.warning(
            "⚠️ **Keranjang masih kosong!**\n\n"
            "Sesuai aturan validasi sistem, silakan pilih **minimal 1 barang** di panel sebelah kiri "
            "untuk menjalankan prediksi rekomendasi."
        )
    else:
        input_dict = {item: (1 if item in selected_basket else 0) for item in frequent_items}
        total_items = len(selected_basket)
        norm_count = scaler.transform(pd.DataFrame({"jumlah_item_keranjang": [total_items]}))[0][0]
        input_dict["jumlah_item_norm"] = norm_count
        
        feature_cols = frequent_items + ["jumlah_item_norm"]
        X_input = pd.DataFrame([input_dict])[feature_cols]
        
        active_models = models_lr if "Logistic" in algo_choice else models_rf
        
        results = []
        for target in valid_targets:
            if target in selected_basket:
                continue
                
            X_curr = X_input.copy()
            X_curr[target] = 0
            
            prob = active_models[target].predict_proba(X_curr)[0][1]
            base = baseline_prob[target]
            lift = prob / base if base > 0 else 0.0
            
            results.append({
                "Produk Rekomendasi": target.title(),
                "Skor Kecenderungan (%)": round(prob * 100, 1),
                "Peluang Normal (%)": round(base * 100, 1),
                "Lift Ratio": round(lift, 2),
                "Keterangan": "🔥 Sangat Kuat" if lift >= 1.5 else ("✅ Positif" if lift > 1.0 else "➖ Lemah")
            })
            
        df_res = pd.DataFrame(results).sort_values(
            by=["Lift Ratio", "Skor Kecenderungan (%)"], ascending=False
        )
        
        if mode_choice == "Otomatis (Top 3 Rekomendasi)":
            df_top3 = df_res.head(3)
            st.success(f"💡 **Saran Penawaran Kasir** (berdasarkan {total_items} item di keranjang):")
            
            c1, c2, c3 = st.columns(3)
            cols = [c1, c2, c3]
            for idx, (_, row) in enumerate(df_top3.iterrows()):
                with cols[idx]:
                    st.markdown(f"""
                    <div class="rec-card">
                        <div class="rec-rank">Rekomendasi #{idx+1}</div>
                        <div class="rec-title">{row['Produk Rekomendasi']}</div>
                        <div class="rec-prob">{row['Skor Kecenderungan (%)']}%</div>
                        <div class="rec-lift">↑ Lift {row['Lift Ratio']}x</div>
                    </div>
                    """, unsafe_allow_html=True)
            
            st.markdown("")
            tab_chart, tab_table = st.tabs(["📊 Grafik Lift Ratio Kandidat", "📋 Tabel Detail Lengkap"])
            
            with tab_chart:
                chart_data = df_res.head(10).set_index("Produk Rekomendasi")[["Lift Ratio"]]
                st.bar_chart(chart_data, color="#3B82F6")
                st.caption("Menampilkan 10 produk target dengan rasio kenaikan peluang (Lift) tertinggi.")
                
            with tab_table:
                st.dataframe(df_res, width="stretch", hide_index=True)
                
        else:
            if specific_target in selected_basket:
                st.info(f"ℹ️ **{specific_target.title()}** sudah ada di dalam keranjang pelanggan.")
            else:
                target_row = df_res[df_res["Produk Rekomendasi"] == specific_target.title()].iloc[0]
                m1, m2, m3 = st.columns(3)
                m1.metric("Produk Target", target_row["Produk Rekomendasi"])
                m2.metric("Skor Kecenderungan", f"{target_row['Skor Kecenderungan (%)']}%")
                m3.metric("Lift Ratio", f"{target_row['Lift Ratio']}x", delta=target_row["Keterangan"])