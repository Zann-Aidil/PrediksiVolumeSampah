"""Penerjemah kode zona dan kode hari kegiatan menjadi fitur numerik model regresi."""

import re
from dataclasses import dataclass

import pandas as pd

POLA_KODE_ZONA = re.compile(r"^ZN-(PSR|PMK|KMP|PKM)-(\d{2})$")
POLA_KODE_HARI = re.compile(r"^HK-(PSR|AKH|KRJ|LBR)-([A-Z]{3,5})$")

PROFIL_ZONA: dict[str, tuple[str, float, int]] = {
    "PSR": ("Zona Pasar Tradisional", 2.85, 1),
    "PMK": ("Zona Permukiman Padat", 1.95, 0),
    "KMP": ("Zona Kawasan Kampus", 1.75, 1),
    "PKM": ("Zona Permukiman Menengah", 1.65, 0),
}

PROFIL_HARI: dict[str, tuple[int, int, int, float]] = {
    "PSR": (1, 0, 0, 1.28),
    "AKH": (0, 1, 0, 1.12),
    "LBR": (0, 0, 1, 1.18),
    "KRJ": (0, 0, 0, 1.00),
}

KOLOM_FITUR_MODEL: tuple[str, ...] = (
    "jumlah_kk_terlayani",
    "curah_hujan_mm",
    "armada_aktif",
    "bobot_kepadatan_zona",
    "indeks_komersial",
    "is_hari_pasar",
    "is_akhir_pekan",
    "is_hari_libur",
    "pengali_aktivitas_hari",
)


@dataclass(frozen=True)
class FiturTerjemahanBaris:
    nama_zona: str
    bobot_kepadatan_zona: float
    indeks_komersial: int
    is_hari_pasar: int
    is_akhir_pekan: int
    is_hari_libur: int
    pengali_aktivitas_hari: float


def terjemahkan_kode_zona_dan_hari(kode_zona: str, kode_hari_kegiatan: str) -> FiturTerjemahanBaris:
    """Memetakan kode teks mentah dari tabel CSV menjadi fitur numerik terstruktur."""
    zona_bersih = kode_zona.strip().upper()
    hari_bersih = kode_hari_kegiatan.strip().upper()

    cocok_zona = POLA_KODE_ZONA.match(zona_bersih)
    if not cocok_zona:
        raise ValueError(f"Format kode_zona tidak dikenal: '{kode_zona}'")

    cocok_hari = POLA_KODE_HARI.match(hari_bersih)
    if not cocok_hari:
        raise ValueError(f"Format kode_hari_kegiatan tidak dikenal: '{kode_hari_kegiatan}'")

    kelompok_zona = cocok_zona.group(1)
    kelompok_hari = cocok_hari.group(1)

    nama_zona, bobot_zona, indeks_komersial = PROFIL_ZONA[kelompok_zona]
    is_pasar, is_akhir_pekan, is_libur, pengali_hari = PROFIL_HARI[kelompok_hari]

    return FiturTerjemahanBaris(
        nama_zona=nama_zona,
        bobot_kepadatan_zona=bobot_zona,
        indeks_komersial=indeks_komersial,
        is_hari_pasar=is_pasar,
        is_akhir_pekan=is_akhir_pekan,
        is_hari_libur=is_libur,
        pengali_aktivitas_hari=pengali_hari,
    )


def terapkan_fitur_zona(df: pd.DataFrame) -> pd.DataFrame:
    """Menambahkan kolom fitur numerik hasil penerjemahan kode zona dan hari ke DataFrame."""
    hasil = df.copy()
    rekaman = [
        terjemahkan_kode_zona_dan_hari(str(zona), str(hari)).__dict__
        for zona, hari in zip(hasil["kode_zona"], hasil["kode_hari_kegiatan"])
    ]
    df_fitur = pd.DataFrame(rekaman, index=hasil.index)
    for kolom in df_fitur.columns:
        hasil[kolom] = df_fitur[kolom]
    return hasil
