"""Pengujian unit untuk praproses, penerjemahan kode zona, dan pelatihan regresi."""

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

AKAR_PROYEK = Path(__file__).resolve().parent.parent
if str(AKAR_PROYEK) not in sys.path:
    sys.path.insert(0, str(AKAR_PROYEK))

from src.latih_regresi import latih_dan_evaluasi, prediksi_skenario, siapkan_dataset_model
from src.pola_fitur_zona import (
    KOLOM_FITUR_MODEL,
    terapkan_fitur_zona,
    terjemahkan_kode_zona_dan_hari,
)
from src.praproses_volume import muat_dan_bersihkan_riwayat, ringkas_statistik_zona


class TestVolumeSampah(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.jalur_csv = AKAR_PROYEK / "data" / "riwayat_volume_sampah.csv"

    def test_penerjemahan_kode_zona_pasar_dan_hari_pasar(self) -> None:
        hasil = terjemahkan_kode_zona_dan_hari("zn-psr-01", "hk-psr-pagi")
        self.assertEqual(hasil.nama_zona, "Zona Pasar Tradisional")
        self.assertEqual(hasil.indeks_komersial, 1)
        self.assertEqual(hasil.is_hari_pasar, 1)
        self.assertEqual(hasil.is_akhir_pekan, 0)
        self.assertAlmostEqual(hasil.pengali_aktivitas_hari, 1.28)

    def test_tolak_format_kode_zona_tidak_valid(self) -> None:
        with self.assertRaises(ValueError):
            terjemahkan_kode_zona_dan_hari("ZONA-BEBAS", "HK-KRJ-REG")

    def test_muat_dan_bersihkan_riwayat_menyaring_baris_cacat(self) -> None:
        konten_csv = (
            "tanggal,kode_zona,kode_hari_kegiatan,jumlah_kk_terlayani,curah_hujan_mm,armada_aktif,volume_sampah_kg\n"
            "2026-10-01,zn-pmk-02,hk-krj-reg,1100,4.5,4,2150.0\n"
            "2026-10-02,ZN-PMK-02,HK-AKH-PKN,-10,2.0,3,1800.0\n"
            "tanggal_rusak,ZN-KMP-03,HK-KRJ-REG,500,0.0,2,900.0\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            jalur_tmp = Path(tmpdir) / "uji.csv"
            jalur_tmp.write_text(konten_csv, encoding="utf-8")
            df_bersih = muat_dan_bersihkan_riwayat(jalur_tmp)
            self.assertEqual(len(df_bersih), 1)
            self.assertEqual(df_bersih.loc[0, "kode_zona"], "ZN-PMK-02")


if __name__ == '__main__':
    unittest.main()
