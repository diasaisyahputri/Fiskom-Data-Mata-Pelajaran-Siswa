import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================================
# KONFIGURASI HALAMAN
# ==========================================================
st.set_page_config(page_title="Dashboard Nilai Akademik", layout="wide")

# ==========================================================
# HEADER RESMI
# ==========================================================
st.markdown("""
## PEMERINTAH DAERAH
### DINAS PENDIDIKAN
### LAPORAN ANALISIS NILAI AKADEMIK SISWA MIPA
""")

st.markdown("""
**Nama : Dias Aisyah Putri**  
**NIM  : 06111282429060**  
**Tahun : 2026**
""")

st.divider()

# ==========================================================
# LOAD DATA
# ==========================================================
uploaded_file = st.file_uploader("Upload File Excel Nilai Siswa", type=["xlsx"])

if uploaded_file is not None:
    df = pd.read_excel(uploaded_file)

    nilai = df.select_dtypes(include=np.number)

    # ==========================================================
    # KPI NILAI AKADEMIK
    # ==========================================================
    mean_scores = nilai.mean()
    rata_rata_total = mean_scores.mean()

    def kategori_nilai(x):
        if x >= 85: return "Sangat Baik"
        elif x >= 75: return "Baik"
        elif x >= 65: return "Cukup"
        else: return "Kurang"

    col1, col2, col3 = st.columns(3)
    col1.metric("📈 Rata-rata Total", f"{rata_rata_total:.2f}")
    col2.metric("🏷️ Kategori Akademik", kategori_nilai(rata_rata_total))
    col3.metric("👥 Jumlah Siswa", len(df))

    st.divider()

    # ==========================================================
    # ANALISIS GAP (KKM 75)
    # ==========================================================
    st.header("📊 Analisis Selisih terhadap KKM")

    KKM = 75
    gap = mean_scores - KKM

    fig_gap, ax_gap = plt.subplots()
    ax_gap.bar(gap.index, gap.values)
    ax_gap.axhline(0, linestyle="--")
    ax_gap.set_title("Selisih Nilai Rata-rata terhadap KKM")
    plt.xticks(rotation=45)

    st.pyplot(fig_gap)

    st.divider()

    # ==========================================================
    # KORELASI
    # ==========================================================
    st.header("📌 Korelasi Antar Mata Pelajaran")

    corr = nilai.corr()

    fig_corr, ax_corr = plt.subplots()
    im = ax_corr.imshow(corr)
    plt.colorbar(im)

    ax_corr.set_xticks(range(len(corr.columns)))
    ax_corr.set_yticks(range(len(corr.columns)))
    ax_corr.set_xticklabels(corr.columns, rotation=45)
    ax_corr.set_yticklabels(corr.columns)

    st.pyplot(fig_corr)

    st.divider()

    # ==========================================================
    # REGRESI
    # ==========================================================
    st.header("📈 Analisis Regresi")

    X = sm.add_constant(nilai.iloc[:, :-1])
    y = nilai.iloc[:, -1]

    model = sm.OLS(y, X).fit()

    st.text(model.summary())

    st.divider()

    # ==========================================================
    # SEGMENTASI SISWA
    # ==========================================================
    st.header("🎯 Segmentasi Siswa")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(nilai)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    cluster = kmeans.fit_predict(X_scaled)

    df["Cluster"] = cluster

    st.dataframe(df.groupby("Cluster").mean())

    st.success("Dashboard berhasil dijalankan ✅")

else:
    st.info("Silakan upload file Excel terlebih dahulu.")
