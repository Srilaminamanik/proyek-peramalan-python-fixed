# Peramalan Bisnis dengan XGBoost (Python + Streamlit)

Seluruh logika sekarang ditulis dengan Python. Tidak ada lagi JavaScript, HTML, atau CSS terpisah.

| File | Fungsi |
|---|---|
| `app.py` | Tampilan web (Streamlit): unggah file, parameter, grafik, tabel, unduh CSV |
| `model.py` | Algoritma XGBoost sederhana (Python murni) + metrik + peramalan berantai |
| `loader.py` | Pembaca Excel/CSV dan pencari deret data bulanan |
| `requirements.txt` | Daftar library yang dipasang |

## Menjalankan di komputer (VS Code)
```
pip install -r requirements.txt
streamlit run app.py
```
Browser akan terbuka di http://localhost:8501.

## Hosting gratis (Streamlit Community Cloud)
1. Unggah isi folder ini ke repository GitHub (app.py, model.py, loader.py, requirements.txt, .streamlit/).
2. Buka https://share.streamlit.io, pilih repository, file utama `app.py`, lalu Deploy.

## Cara memakai
1. Unggah file Excel/CSV (atau tempel nilai di kotak teks), atau klik "Muat data contoh".
2. Pilih sheet dan baris/kolom data, lalu atur parameter di sidebar. Hasil dihitung ulang otomatis.
3. Klik **Unduh ramalan (CSV)** di atas tabel ramalan. Pilih format "Excel Indonesia" agar kolom rapi di Excel berbahasa Indonesia.

Dengan pengaturan default (eta 0,3, lambda 1, gamma 0, min child weight 3, 10 ronde, kedalaman 1): MAPE data latih 3,40% dan ramalan Jan 2027 sekitar 221,21.

## Catatan
- Ini implementasi XGBoost buatan sendiri (bukan library `xgboost`), fiturnya lebih sederhana.
- Jika "Data uji" = 0, metrik dihitung pada data latih dan cenderung terlalu optimis. Isi 6 atau 12 untuk penilaian lebih jujur.
