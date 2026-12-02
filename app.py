 import streamlit as st
import pandas as pd
import joblib

# Konfigurasi Halaman Web
st.set_page_config(
    page_title="Loan Payback Prediction — Kelompok 5 (DSRINA)",
    page_icon="🏦",
    layout="wide"
)

# Memuat model pipeline yang sudah dilatih
@st.cache_resource
def load_model():
    return joblib.load("loan_payback_model.joblib")

model = load_model()

# =========================
# Sidebar
# =========================
st.sidebar.title("🏦 Credit Risk Analytics")
st.sidebar.info(
    """
Aplikasi ini memprediksi peluang pelunasan pinjaman calon debitur berdasarkan profil finansial, demografi, dan karakteristik kredit.
"""
)
st.sidebar.success(
    """
**Pipeline Model:**
- Scaler: `StandardScaler`
- Encoder: `OneHotEncoder`
- Classifier: `DecisionTreeClassifier`
"""
)
st.sidebar.caption("Final Project Data Science Batch 66\nKelompok 5 (DSRINA)")

# =========================
# Header
# =========================
st.title("🏦 Sistem Prediksi Pelunasan Pinjaman")
st.markdown(
    """
**Final Project Data Science Batch 66 — Kelompok 5 (DSRINA)**

Lengkapi profil finansial dan pengajuan kredit calon debitur di bawah ini, lalu klik **Prediksi Status Pelunasan**.
"""
)

# =========================
# Form Input Pengguna
# =========================
with st.expander("📝 Informasi Profil & Pengajuan Pinjaman Debitur", expanded=True):

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 💰 Data Finansial & Pinjaman")

        annual_income = st.number_input(
            "Pendapatan Tahunan (Annual Income - $)",
            min_value=1000.0,
            max_value=500000.0,
            value=48000.0,
            step=1000.0
        )

        debt_to_income_ratio = st.slider(
            "Rasio Utang terhadap Pendapatan (DTI)",
            min_value=0.01,
            max_value=0.70,
            value=0.12,
            step=0.01
        )

        credit_score = st.slider(
            "Skor Kredit (Credit Score)",
            min_value=300,
            max_value=850,
            value=680,
            step=5
        )

        loan_amount = st.number_input(
            "Jumlah Pinjaman (Loan Amount - $)",
            min_value=500.0,
            max_value=50000.0,
            value=15000.0,
            step=500.0
        )

        interest_rate = st.slider(
            "Suku Bunga (Interest Rate - %)",
            min_value=3.0,
            max_value=25.0,
            value=12.3,
            step=0.1
        )

    with col2:
        st.markdown("#### 👤 Data Demografi & Karakteristik Kredit")

        gender = st.radio(
            "Jenis Kelamin (Gender)",
            options=["Female", "Male", "Other"],
            horizontal=True
        )

        marital_status = st.selectbox(
            "Status Pernikahan (Marital Status)",
            ["Single", "Married", "Divorced", "Widowed"]
        )

        education_level = st.selectbox(
            "Tingkat Pendidikan (Education Level)",
            ["High School", "Bachelor's", "Master's", "PhD", "Other"],
            index=1
        )

        employment_status = st.selectbox(
            "Status Pekerjaan (Employment Status)",
            ["Employed", "Self-employed", "Retired", "Student", "Unemployed"]
        )

        loan_purpose = st.selectbox(
            "Tujuan Pinjaman (Loan Purpose)",
            [
                "Debt consolidation",
                "Credit card",
                "Home",
                "Car",
                "Medical",
                "Education",
                "Business",
                "Vacation",
                "Other"
            ]
        )

        grade_subgrade = st.selectbox(
            "Peringkat Kredit (Grade - Subgrade)",
            [
                "A1", "A2", "A3", "A4", "A5",
                "B1", "B2", "B3", "B4", "B5",
                "C1", "C2", "C3", "C4", "C5",
                "D1", "D2", "D3", "D4", "D5",
                "E1", "E2", "E3", "E4", "E5",
                "F1", "F2", "F3", "F4", "F5"
            ],
            index=12  # Default: C3
        )

# =========================
# Tombol & Hasil Prediksi
# =========================
if st.button("🚀 Prediksi Status Pelunasan", type="primary", use_container_width=True):

    # Susun input ke dalam DataFrame sesuai urutan kolom training
    input_data = pd.DataFrame([{
        "annual_income": annual_income,
        "debt_to_income_ratio": debt_to_income_ratio,
        "credit_score": credit_score,
        "loan_amount": loan_amount,
        "interest_rate": interest_rate,
        "gender": gender,
        "marital_status": marital_status,
        "education_level": education_level,
        "employment_status": employment_status,
        "loan_purpose": loan_purpose,
        "grade_subgrade": grade_subgrade
    }])

    with st.spinner("Menganalisis kelayakan kredit debitur..."):
        prediction = model.predict(input_data)[0]
        proba = model.predict_proba(input_data)[0]
        prob_paid_back = float(proba[1])
        prob_default = float(proba[0])

    st.divider()
    st.subheader("📊 Hasil Analisis & Prediksi Model")

    res_col1, res_col2 = st.columns([1, 1])

    with res_col1:
        if prediction == 1:
            st.success("✅ **PINJAMAN DIPREDIKSI LUNAS (Loan Paid Back = 1)**")
            st.balloons()
        else:
            st.error("⚠️ **BERISIKO GAGAL BAYAR (Loan Paid Back = 0)**")

        m1, m2 = st.columns(2)
        m1.metric(
            label="Peluang Lunas (Paid Back)",
            value=f"{prob_paid_back:.2%}"
        )
        m2.metric(
            label="Risiko Gagal Bayar (Default)",
            value=f"{prob_default:.2%}"
        )

        st.markdown("**Indikator Tingkat Keyakinan Pelunasan:**")
        st.progress(prob_paid_back)

    with res_col2:
        st.markdown("### 📋 Ringkasan Profil Debitur")

        summary_df = pd.DataFrame({
            "Parameter": [
                "Annual Income",
                "Debt-to-Income (DTI)",
                "Credit Score",
                "Loan Amount",
                "Interest Rate",
                "Gender",
                "Marital Status",
                "Education Level",
                "Employment Status",
                "Loan Purpose",
                "Grade - Subgrade"
            ],
            "Nilai Input": [
                f"${annual_income:,.2f}",
                f"{debt_to_income_ratio:.2f}",
                str(credit_score),
                f"${loan_amount:,.2f}",
                f"{interest_rate:.1f}%",
                gender,
                marital_status,
                education_level,
                employment_status,
                loan_purpose,
                grade_subgrade
            ]
        })

        st.dataframe(
            summary_df,
            hide_index=True,
            use_container_width=True
        )

st.markdown("---")
st.caption("Developed with Streamlit | Decision Tree Pipeline (StandardScaler + OneHotEncoder) | Kelompok 5 (DSRINA) — Digital Skola Batch 66")