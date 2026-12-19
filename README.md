# Loan Payback Prediction App

Aplikasi web interaktif berbasis **Streamlit** untuk memprediksi peluang pelunasan pinjaman (*loan payback*) calon debitur menggunakan pipeline **scikit-learn** (`StandardScaler`, `OneHotEncoder`, dan `DecisionTreeClassifier`) yang dimuat dari `loan_payback_model.joblib`. Proyek ini merupakan *Final Project* **Digital Skola Data Science Bootcamp Batch 66**.

- **Live App:** `[https://masekonih-loan-payback.streamlit.app](https://masekonih-loan-payback.streamlit.app)`
- **Repository:** `[https://github.com/masekonih/loan-payback-streamlit](https://github.com/masekonih/loan-payback-streamlit)`

## Ringkasan Pemodelan

- **Konteks Proyek:** *Final Project* Kelompok 5 (DSRINA) — Data Science Bootcamp Batch 66 Digital Skola
- **Target:** Peluang pelunasan pinjaman (*loan payback* vs *default*)
- **Pipeline & Model:** `StandardScaler` + `OneHotEncoder` + `DecisionTreeClassifier` (`loan_payback_model.joblib`)
- **Pendekatan:** Prediksi biner disertai probabilitas `prob_paid_back` dan `prob_default` untuk *screening* awal kredit

## Isi Repositori

- `app.py` — Antarmuka Streamlit untuk pengisian profil finansial/demografi debitur dan ringkasan hasil prediksi.
- `loan_payback_model.joblib` — Artefak pipeline model pelunasan pinjaman.
- `requirements.txt` — Daftar dependensi paket Python (`streamlit>=1.38.0`, `pandas>=2.2.0`, `numpy>=1.26.0`, `scikit-learn==1.6.1`, `joblib>=1.4.0`).

## 1. Tujuan, Cara Menjalankan & Versi Library

### Tujuan
Membantu proses *screening* awal kelayakan kredit dengan memperkirakan apakah calon debitur berpeluang melunasi pinjaman (`Paid Back`) atau berisiko gagal bayar (`Default`), lengkap dengan probabilitas dan ringkasan profil.

### Prasyarat Lingkungan
- **Python:** `3.12.x` (disarankan agar selaras dengan lingkungan Streamlit & scikit-learn)
- **Dependencies (`requirements.txt`):**
  - `streamlit>=1.38.0`
  - `pandas>=2.2.0`
  - `numpy>=1.26.0`
  - `scikit-learn==1.6.1`
  - `joblib>=1.4.0`

### Menjalankan Secara Lokal
```bash
git clone https://github.com/masekonih/loan-payback-streamlit.git
cd loan-payback-streamlit
pip install -r requirements.txt
streamlit run app.py
```

> Catatan kompatibilitas: `scikit-learn` dipin pada `1.6.1` agar artefak `loan_payback_model.joblib` dapat dimuat tanpa konflik versi.

## 2. Data Dictionary

| Kolom / Input | Tipe di UI | Satuan / Rentang | Makna Bisnis |
| :--- | :--- | :--- | :--- |
| `annual_income` | Number input | USD (`1,000`–`500,000`) | Pendapatan tahunan debitur |
| `debt_to_income_ratio` | Slider | Rasio (`0.01`–`0.70`) | Rasio beban utang terhadap pendapatan |
| `credit_score` | Slider | Poin (`300`–`850`) | Skor kredit historis debitur |
| `loan_amount` | Number input | USD (`500`–`50,000`) | Nominal pinjaman yang diajukan |
| `interest_rate` | Slider | Persen (`3.0`–`25.0%`) | Tingkat suku bunga pinjaman |
| `gender` | Radio | `Female`, `Male`, `Other` | Jenis kelamin debitur |
| `marital_status` | Selectbox | `Single`, `Married`, `Divorced`, `Widowed` | Status pernikahan |
| `education_level` | Selectbox | `High school`, `Bachelor's`, `Master's`, `PhD`, `Other` | Tingkat pendidikan terakhir |
| `employment_status` | Selectbox | `Employed`, `Self-employed`, `Retired`, `Student`, `Unemployed` | Status pekerjaan |
| `loan_purpose` | Selectbox | Kategori tujuan kredit | Tujuan penggunaan dana (mis. *Debt consolidation*, *Home*, *Business*) |
| `grade_subgrade` | Selectbox | `A1`–`F5` | Peringkat risiko/kualitas kredit |

- **Output Model:** Kelas prediksi (`1` = diprediksi lunas / *paid back*, `0` = berisiko gagal bayar / *default*) beserta probabilitas `prob_paid_back` dan `prob_default`.

## 3. Asumsi dan Keterbatasan

- **Mata uang & skala:** Nilai pendapatan dan pinjaman pada antarmuka mengikuti skala USD sesuai skema fitur pelatihan; konversi ke IDR atau mata uang lain memerlukan kalibrasi ulang.
- **Bukan keputusan kredit final:** Hasil prediksi berfungsi sebagai alat bantu *screening* analitik, bukan pengganti komite kredit, verifikasi agunan, pengecekan BI/SLIK, maupun tinjauan *covenant*.
- **Sensitivitas model & drift:** `DecisionTreeClassifier` dapat dipengaruhi oleh batas ambang (*threshold*) serta pergeseran kondisi ekonomi dibanding data latih.
- **Konsistensi label input:** Pastikan penulisan kategori/label dan *key* fitur di `app.py` selaras dengan *encoder* saat pelatihan agar tidak terjadi *mismatch* saat *inference*.

## 4. Hasil Evaluasi Model dan Cara Membacanya

- **Cara membaca probabilitas:** Evaluasi `prob_paid_back` dan `prob_default` berdampingan dengan label `0/1`, terutama untuk kasus *borderline* yang layak ditinjau analis.
- **Metrik validasi notebook:** Cantumkan nilai aktual dari *notebook* pelatihan Kelompok 5 (seperti *ROC-AUC*, *Precision/Recall* kelas *default*, dan *Confusion Matrix*) di bagian ini agar pembaca memahami *trade-off* antara meloloskan debitur berisiko (*false negative*) dan menolak debitur layak (*false positive*).

## 5. Langkah Berikutnya Setelah Hand Over

1. **Benchmarking & kalibrasi:** Bandingkan *Decision Tree* dengan model *ensemble* (Random Forest, Gradient Boosting, atau XGBoost) serta lakukan *threshold tuning* berbasis estimasi kerugian.
2. **Monitoring & validasi data:** Tambahkan *input validation* dan pemantauan *drift* pada `credit_score`, `debt_to_income_ratio`, dan `grade_subgrade`.
3. **Tata kelola rilis:** Tautkan *notebook* eksperimen, catat versi artefak `loan_payback_model.joblib`, dan dokumentasikan perubahan fitur setiap rilis.
