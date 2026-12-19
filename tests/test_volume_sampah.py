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

    def test_siapkan_dataset_model_memuat_semua_baris_dan_kolom_fitur(self) -> None:
        X, y, df_lengkap = siapkan_dataset_model(self.jalur_csv)
        self.assertGreaterEqual(len(X), 60)
        self.assertEqual(list(X.columns), list(KOLOM_FITUR_MODEL))
        self.assertEqual(len(y), len(df_lengkap))
        self.assertFalse(X.isna().any().any())

    def test_ringkasan_statistik_zona_memuat_empat_zona(self) -> None:
        df = muat_dan_bersihkan_riwayat(self.jalur_csv)
        ringkas = ringkas_statistik_zona(df)
        self.assertEqual(len(ringkas), 4)
        self.assertIn("ZN-PSR-01", set(ringkas["kode_zona"]))

    def test_latih_regresi_dan_prediksi_skenario_baru(self) -> None:
        bundel = latih_dan_evaluasi(self.jalur_csv, proporsi_uji=0.25, random_state=42)
        self.assertEqual(bundel.jumlah_baris, 72)
        self.assertEqual(len(bundel.evaluasi), 2)
        for metrik in bundel.evaluasi:
            self.assertGreater(metrik.mae_kg, 0.0)
            self.assertGreater(metrik.r2, 0.7)

        fitur_terjemahan = terjemahkan_kode_zona_dan_hari("ZN-PSR-01", "HK-PSR-PAGI")
        prediksi = prediksi_skenario(
            bundel.model_random_forest,
            {
                "jumlah_kk_terlayani": 650,
                "curah_hujan_mm": 6.0,
                "armada_aktif": 4,
                "bobot_kepadatan_zona": fitur_terjemahan.bobot_kepadatan_zona,
                "indeks_komersial": fitur_terjemahan.indeks_komersial,
                "is_hari_pasar": fitur_terjemahan.is_hari_pasar,
                "is_akhir_pekan": fitur_terjemahan.is_akhir_pekan,
                "is_hari_libur": fitur_terjemahan.is_hari_libur,
                "pengali_aktivitas_hari": fitur_terjemahan.pengali_aktivitas_hari,
            },
        )
        self.assertGreater(prediksi, 1000.0)

    def test_terapkan_fitur_zona_mempertahankan_indeks(self) -> None:
        df_awal = pd.DataFrame(
            [
                {
                    "kode_zona": "ZN-KMP-03",
                    "kode_hari_kegiatan": "HK-AKH-PKN",
                }
            ],
            index=[15],
        )
        df_hasil = terapkan_fitur_zona(df_awal)
        self.assertEqual(df_hasil.index.tolist(), [15])
        self.assertEqual(int(df_hasil.loc[15, "is_akhir_pekan"]), 1)

    def test_penerjemahan_hari_libur_nasional(self) -> None:
        libur = terjemahkan_kode_zona_dan_hari("ZN-PKM-04", "HK-LBR-NAS")
        self.assertEqual(libur.is_hari_libur, 1)
        self.assertEqual(libur.is_hari_pasar, 0)


if __name__ == "__main__":
    unittest.main()
