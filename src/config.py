"""Konfigurasi global proyek WhatsApp CRM DM (Grand Design K-Means)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT_DIR / "config"
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_INTERMEDIATE_DIR = ROOT_DIR / "data" / "intermediate"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
FIGURE_DIR = ARTIFACTS_DIR / "figures"

SLANG_DICT_PATH = CONFIG_DIR / "slang_dict.json"

RANDOM_SEED = 42
N_SESSIONS = 3000
REFERENCE_DATE = "2026-03-31 23:59:59"

CLASS_LABELS: List[str] = ["sales", "loker", "magang", "general"]
CLASS_DISPLAY: Dict[str, str] = {
    "sales": "Sales",
    "loker": "Loker",
    "magang": "Magang",
    "general": "General",
}
CLASS_DISTRIBUTION: Dict[str, float] = {
    "sales": 0.40,
    "general": 0.28,
    "loker": 0.17,
    "magang": 0.15,
}
CLASS_COUNTS: Dict[str, int] = {
    "sales": 1200,
    "general": 840,
    "loker": 510,
    "magang": 450,
}

# Fitur engagement (skema contact_engagement.csv)
RAW_FEATURES: List[str] = [
    "incoming_msgs",
    "outgoing_msgs",
    "follow_up_count",
    "response_rate",
    "active_days",
    "days_since_last_interaction",
]
FEATURE_DISPLAY: Dict[str, str] = {
    "incoming_msgs": "Jumlah Pesan Masuk",
    "outgoing_msgs": "Jumlah Pesan Keluar",
    "follow_up_count": "Jumlah Follow-up",
    "response_rate": "Tingkat Respons",
    "active_days": "Jumlah Hari Aktif",
    "days_since_last_interaction": "Hari Sejak Interaksi Terakhir",
}
FEATURE_SHORT: Dict[str, str] = {
    "incoming_msgs": "incoming",
    "outgoing_msgs": "outgoing",
    "follow_up_count": "follow_up",
    "response_rate": "response_rate",
    "active_days": "active_days",
    "days_since_last_interaction": "recency",
}

K_MIN = 2
K_MAX = 7
K_RANGE: List[int] = list(range(K_MIN, K_MAX + 1))
ARI_SEEDS: List[int] = list(range(RANDOM_SEED, RANDOM_SEED + 10))

TARGET_MACRO_F1 = 0.80
TARGET_SALES_RECALL = 0.85
TARGET_SILHOUETTE = 0.25
TARGET_ARI = 0.80

# Persona / profil segmen bisnis
PERSONA_FRESH = "High-Engagement / Fresh Lead"
PERSONA_MODERATE = "Moderate-Engagement"
PERSONA_OUTREACH = "High Outreach, Low Response"
PERSONA_DORMANT = "Dormant / Inactive"

PERSONA_ORDER: List[str] = [
    PERSONA_FRESH,
    PERSONA_MODERATE,
    PERSONA_OUTREACH,
    PERSONA_DORMANT,
]

# Vektor jangkar (anchor) median fitur mentah tiap persona untuk pencocokan centroid.
PERSONA_ANCHORS: Dict[str, Dict[str, float]] = {
    PERSONA_FRESH: {
        "incoming_msgs": 55.0,
        "outgoing_msgs": 45.0,
        "follow_up_count": 6.0,
        "response_rate": 0.86,
        "active_days": 22.0,
        "days_since_last_interaction": 2.5,
    },
    PERSONA_MODERATE: {
        "incoming_msgs": 22.0,
        "outgoing_msgs": 20.0,
        "follow_up_count": 4.0,
        "response_rate": 0.62,
        "active_days": 12.0,
        "days_since_last_interaction": 9.0,
    },
    PERSONA_OUTREACH: {
        "incoming_msgs": 7.0,
        "outgoing_msgs": 52.0,
        "follow_up_count": 11.0,
        "response_rate": 0.16,
        "active_days": 8.0,
        "days_since_last_interaction": 10.0,
    },
    PERSONA_DORMANT: {
        "incoming_msgs": 2.0,
        "outgoing_msgs": 4.0,
        "follow_up_count": 1.0,
        "response_rate": 0.08,
        "active_days": 2.0,
        "days_since_last_interaction": 25.0,
    },
}

PERSONA_META: Dict[str, Dict[str, str]] = {
    PERSONA_FRESH: {
        "priority": "P1",
        "priority_label": "P1 - Follow-up Segera",
        "action": (
            "Hubungi hari ini melalui pesan personal, kirim penawaran/katalog terbaru, "
            "dan arahkan langsung ke langkah closing."
        ),
        "reason": "Aktivitas masif, respons tinggi, dan interaksi sangat mutakhir.",
    },
    PERSONA_MODERATE: {
        "priority": "P2",
        "priority_label": "P2 - Nurturing Terjadwal",
        "action": (
            "Jadwalkan follow-up setiap 2-3 hari, kirim konten edukasi atau promo, "
            "dan tawarkan bundling untuk meningkatkan nilai transaksi."
        ),
        "reason": "Interaksi berkala dan stabil dengan respons moderat.",
    },
    PERSONA_OUTREACH: {
        "priority": "P3",
        "priority_label": "P3 - Optimasi Pesan",
        "action": (
            "Kurangi frekuensi broadcast, ganti dengan pendekatan personal, "
            "dan evaluasi hambatan yang membuat kontak jarang merespons."
        ),
        "reason": "Tim CS sangat aktif menghubungi, tetapi respons kontak rendah.",
    },
    PERSONA_DORMANT: {
        "priority": "P4",
        "priority_label": "P4 - Reaktivasi Berkala",
        "action": (
            "Kirim kampanye reaktivasi berkala dengan insentif comeback; "
            "arsipkan kontak apabila tetap tidak merespons."
        ),
        "reason": "Tidak ada interaksi aktif dalam periode terbaru.",
    },
}

# Kata kunci/frasa multitafsir untuk Ambiguity Gate (dalam bentuk teks ternormalisasi)
AMBIGUOUS_PHRASES: List[str] = [
    "penawaran harga",
    "kebutuhan kantor",
    "pengadaan barang",
    "vendor baru",
    "akun crm",
    "kerja sama promosi",
    "program magang batch",
    "slot magang",
    "surat balasan magang",
    "kerja sama sponsor",
    "branding produk",
    "posisi sales",
    "kerja sama program magang",
    "promosi produk",
    "magang di bagian admin",
    "vendor katering",
    "magang di divisi sales",
    "rekrutmen admin",
    "jurusan marketing",
    "magang di bagian sales",
    "posisi admin",
    "lowongan staff admin",
    "formasi admin",
    "magang di divisi customer service",
    "divisi admin",
    "tim sales",
    "kebutuhan proyek",
    "katering untuk rapat kantor",
    "lowongan posisi marketing",
    "rekrutmen vendor",
    "seragam kantor",
    "buat kantor",
    "lamar posisi customer service",
    "ke bagian customer service",
    "lowongan posisi customer service",
    "tanda tangan laporan",
    "katalog harga",
    "penawaran produk",
    "seragam karyawan untuk perusahaan",
    "pengadaan perusahaan",
    "tagihan produk",
    "divisi marketing",
    "hadiah klien",
    "praktik kerja lapangan di bagian sales",
    "transfer untuk pesanan",
    "proposal magang",
]

ROUTING_MAP: Dict[str, str] = {
    "sales": "Sales Lead -> Simpan ke CRM & Segmentasi K-Means",
    "loker": "Teruskan ke HR (Rekrutmen)",
    "magang": "Teruskan ke HR (Program Magang/PKL)",
    "general": "Teruskan ke Admin / Operasional Umum",
    "ambiguous": "Review Manual CS (Antrean Verifikasi)",
}
