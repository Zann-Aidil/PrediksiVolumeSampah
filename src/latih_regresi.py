"""Pelatihan dan evaluasi pembanding LinearRegression dan RandomForestRegressor."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from src.pola_fitur_zona import KOLOM_FITUR_MODEL, terapkan_fitur_zona
from src.praproses_volume import muat_dan_bersihkan_riwayat


@dataclass(frozen=True)
class HasilEvaluasiModel:
    nama_model: str
    mae_kg: float
    rmse_kg: float
    r2: float


@dataclass
class BundelPelatihan:
    jumlah_baris: int
    jumlah_latih: int
    jumlah_uji: int
    evaluasi: list[HasilEvaluasiModel]
    model_linear: LinearRegression
    model_random_forest: RandomForestRegressor
    bobot_fitur_rf: dict[str, float]


def siapkan_dataset_model(jalur_csv: str | Path) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Memuat CSV riwayat sampah dan menerjemahkan kolom teks menjadi matriks fitur numerik."""
    df_bersih = muat_dan_bersihkan_riwayat(jalur_csv)
    df_lengkap = terapkan_fitur_zona(df_bersih)
    X = df_lengkap.loc[:, list(KOLOM_FITUR_MODEL)]
    y = df_lengkap["volume_sampah_kg"]
    return X, y, df_lengkap


def _hitung_metrik(nama_model: str, y_asli: pd.Series, y_pred: np.ndarray) -> HasilEvaluasiModel:
    return HasilEvaluasiModel(
        nama_model=nama_model,
        mae_kg=round(float(mean_absolute_error(y_asli, y_pred)), 2),
        rmse_kg=round(float(root_mean_squared_error(y_asli, y_pred)), 2),
        r2=round(float(r2_score(y_asli, y_pred)), 4),
    )


def latih_dan_evaluasi(
    jalur_csv: str | Path,
    proporsi_uji: float = 0.25,
    random_state: int = 42,
) -> BundelPelatihan:
    """Melatih model LinearRegression dan RandomForestRegressor pada data riwayat zona."""
    X, y, _ = siapkan_dataset_model(jalur_csv)
    X_latih, X_uji, y_latih, y_uji = train_test_split(
        X, y, test_size=proporsi_uji, random_state=random_state
    )

    model_lr = LinearRegression()
    model_lr.fit(X_latih, y_latih)
    pred_lr = model_lr.predict(X_uji)

    model_rf = RandomForestRegressor(
        n_estimators=150,
        max_depth=8,
        random_state=random_state,
    )
    model_rf.fit(X_latih, y_latih)
    pred_rf = model_rf.predict(X_uji)

    evaluasi = [
        _hitung_metrik("LinearRegression", y_uji, pred_lr),
        _hitung_metrik("RandomForestRegressor", y_uji, pred_rf),
    ]

    bobot_fitur_rf = {
        nama: round(float(nilai), 4)
        for nama, nilai in sorted(
            zip(KOLOM_FITUR_MODEL, model_rf.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        )
    }

    return BundelPelatihan(
        jumlah_baris=len(X),
        jumlah_latih=len(X_latih),
        jumlah_uji=len(X_uji),
        evaluasi=evaluasi,
        model_linear=model_lr,
        model_random_forest=model_rf,
        bobot_fitur_rf=bobot_fitur_rf,
    )


def prediksi_skenario(model: Any, fitur_baris: dict[str, float | int]) -> float:
    """Menghitung prediksi volume timbulan sampah (kg) untuk satu skenario harian."""
    df_satu = pd.DataFrame([{kolom: fitur_baris[kolom] for kolom in KOLOM_FITUR_MODEL}])
    return round(float(model.predict(df_satu)[0]), 1)


if __name__ == "__main__":
    akar = Path(__file__).resolve().parent.parent
    bundel = latih_dan_evaluasi(akar / "data" / "riwayat_volume_sampah.csv")
    print(f"Total baris: {bundel.jumlah_baris} (latih={bundel.jumlah_latih}, uji={bundel.jumlah_uji})")
    for hasil in bundel.evaluasi:
        print(f"{hasil.nama_model}: MAE={hasil.mae_kg} kg, RMSE={hasil.rmse_kg} kg, R2={hasil.r2}")
    print("Pentingnya fitur RandomForest:", bundel.bobot_fitur_rf)
