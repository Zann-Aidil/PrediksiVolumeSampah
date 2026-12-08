# Prediksi Volume Sampah Harian

Pipeline praproses data dan pelatihan model regresi berbasis Python untuk memperkirakan timbulan sampah harian (kg) per zona kelurahan. Proyek ini membaca catatan jumlah KK terlayani, curah hujan (mm), dan armada aktif dari berkas CSV, lalu menerjemahkan kode zona (`ZN-PSR-01`, `ZN-PMK-02`, `ZN-KMP-03`, `ZN-PKM-04`) dan kode hari kegiatan (`HK-PSR-PAGI`, `HK-AKH-PKN`, `HK-KRJ-REG`, `HK-LBR-NAS`) menjadi fitur numerik terstruktur sebelum melatih `LinearRegression` dan `RandomForestRegressor`.

Pada dataset sampel `data/riwayat_volume_sampah.csv` (72 baris harian dari 4 zona, dibagi 54 baris latih dan 18 baris uji dengan `random_state=42`), evaluasi terukur pada `notebooks/prediksi_timbulan_sampah.ipynb` menghasilkan `MAE=52.96 kg`, `RMSE=67.25 kg`, `R2=0.9849` untuk `LinearRegression` dan `MAE=57.06 kg`, `RMSE=70.22 kg`, `R2=0.9835` untuk `RandomForestRegressor`. Angka tersebut berasal dari data sampel terbatas, sehingga pelatihan ulang disarankan ketika memakai log operasional jangka panjang dari dinas kebersihan daerah.

## Perangkat dan Pustaka

- Python 3.10+
- `pandas` dan `numpy` untuk pembersihan tabel CSV dan rekayasa fitur
- `scikit-learn` untuk `LinearRegression`, `RandomForestRegressor`, dan metrik MAE, RMSE, serta R2
- `jupyter` dan `unittest` untuk notebook eksperimen dan pengujian unit pipeline

## Struktur Modul

| Jalur Berkas | Keterangan |
|---|---|
| `data/riwayat_volume_sampah.csv` | Tabel sampel 72 baris timbulan sampah harian lintas 4 zona selama 18 hari |
| `src/praproses_volume.py` | Validasi kolom wajib, pembersihan nilai cacat, dan ringkasan statistik per zona |
| `src/pola_fitur_zona.py` | Penerjemah kode zona dan kode hari kegiatan menjadi fitur numerik model regresi |
| `src/latih_regresi.py` | Pelatihan dan evaluasi pembanding `LinearRegression` dan `RandomForestRegressor` |
| `notebooks/prediksi_timbulan_sampah.ipynb` | Notebook analisis distribusi zona, hasil metrik terukur, dan simulasi hari pasar |
| `tests/test_volume_sampah.py` | 7 skenario pengujian unit penerjemahan kode zona, pembersihan CSV, dan regresi |

## Cara Menjalankan

```bash
pip install -r requirements.txt
python -m src.latih_regresi
python -m unittest discover -s tests -v
```

Untuk meninjau langkah eksperimen interaktif, buka `notebooks/prediksi_timbulan_sampah.ipynb` menggunakan Jupyter.

## Lisensi

Proyek ini dirilis dengan lisensi MIT. Lihat berkas `LICENSE` untuk rincian hak cipta `Copyright (c) 2026 Fauzan Aidil Luthfi`.
