"""Pemuatan dan pembersihan tabel riwayat timbulan sampah harian."""

from pathlib import Path
from typing import Iterable

import pandas as pd

KOLOM_WAJIB: tuple[str, ...] = (
    "tanggal",
    "kode_zona",
    "kode_hari_kegiatan",
    "jumlah_kk_terlayani",
    "curah_hujan_mm",
    "armada_aktif",
    "volume_sampah_kg",
)


def validasi_kolom_riwayat(df: pd.DataFrame, kolom_wajib: Iterable[str] = KOLOM_WAJIB) -> None:
    """Memastikan seluruh kolom utama tersedia sebelum tahap praproses."""
    kolom_hilang = [kolom for kolom in kolom_wajib if kolom not in df.columns]
    if kolom_hilang:
        daftar = ", ".join(kolom_hilang)
        raise ValueError(f"Kolom wajib tidak ditemukan pada dataset: {daftar}")


def muat_dan_bersihkan_riwayat(jalur_csv: str | Path) -> pd.DataFrame:
    """Membaca berkas CSV riwayat sampah, membersihkan baris cacat, dan mengurutkan tanggal."""
    jalur = Path(jalur_csv)
    if not jalur.exists():
        raise FileNotFoundError(f"Berkas riwayat sampah tidak ditemukan: {jalur}")

    df = pd.read_csv(jalur)
    validasi_kolom_riwayat(df)

    df = df.copy()
    df["tanggal"] = pd.to_datetime(df["tanggal"], errors="coerce")
    df["kode_zona"] = df["kode_zona"].astype(str).str.strip().str.upper()
    df["kode_hari_kegiatan"] = df["kode_hari_kegiatan"].astype(str).str.strip().str.upper()

    kolom_numerik = (
        "jumlah_kk_terlayani",
        "curah_hujan_mm",
        "armada_aktif",
        "volume_sampah_kg",
    )
    for kolom in kolom_numerik:
        df[kolom] = pd.to_numeric(df[kolom], errors="coerce")

    df = df.dropna(subset=["tanggal", "kode_zona", "kode_hari_kegiatan", *kolom_numerik])
    df = df[
        (df["jumlah_kk_terlayani"] > 0)
        & (df["curah_hujan_mm"] >= 0)
        & (df["armada_aktif"] > 0)
        & (df["volume_sampah_kg"] > 0)
    ]

    df = df.sort_values(["tanggal", "kode_zona"]).reset_index(drop=True)
    return df


def ringkas_statistik_zona(df: pd.DataFrame) -> pd.DataFrame:
    """Menghitung rata-rata dan rentang volume sampah per kode zona."""
    validasi_kolom_riwayat(df, ("kode_zona", "volume_sampah_kg", "jumlah_kk_terlayani"))
    ringkasan = (
        df.groupby("kode_zona", as_index=False)
        .agg(
            jumlah_hari=("volume_sampah_kg", "count"),
            rata_kk=("jumlah_kk_terlayani", "mean"),
            rata_volume_kg=("volume_sampah_kg", "mean"),
            maks_volume_kg=("volume_sampah_kg", "max"),
        )
        .sort_values("rata_volume_kg", ascending=False)
        .reset_index(drop=True)
    )
    return ringkasan.round(2)
