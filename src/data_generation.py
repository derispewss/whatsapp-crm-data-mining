"""Generator 4 dataset sintetis sesuai Grand Design WhatsApp CRM.

Dataset:
1. sessions.csv            (~3.000 sesi unik, 1-3 sesi per kontak)
2. ambiguous_sessions.csv  (sampel leksikon tumpang-tindih untuk validasi Ambiguity Gate)
3. contact_engagement.csv  (6 fitur engagement kontak sales, jendela 30 hari)
4. hard_test.csv           (40 pesan tulisan tangan, 10 per kelas)

File intermediate nonsales_engagement_shadow.csv dihasilkan khusus untuk simulasi
kontaminasi klaster pada Eksperimen C (bukan bagian dari 4 dataset utama).
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import (
    CLASS_COUNTS,
    CLASS_LABELS,
    DATA_INTERMEDIATE_DIR,
    DATA_RAW_DIR,
    N_SESSIONS,
    PERSONA_DORMANT,
    PERSONA_FRESH,
    PERSONA_MODERATE,
    PERSONA_ORDER,
    PERSONA_OUTREACH,
    RAW_FEATURES,
    RANDOM_SEED,
    REFERENCE_DATE,
)

# ---------------------------------------------------------------------------
# Bank slot & template pesan sintetis
# ---------------------------------------------------------------------------

PRODUCTS = [
    "kaos polos", "sepatu sneakers", "tas kanvas", "jaket hoodie", "botol minum",
    "mouse wireless", "keyboard mechanical", "serum wajah", "kopi bubuk", "paket snack",
    "meja lipat", "lampu meja", "power bank", "kaos kaki", "topi baseball",
    "casing hp", "charger fast charging", "madu hutan", "keripik singkong", "pulpen gel",
    "map plastik", "sandal jepit", "jam tangan", "kacamata hitam", "dompet kulit",
    "tas ransel", "kemeja flanel", "celana cargo", "buku catatan", "tumbler stainless",
    "sprei katun", "handuk mandi", "sajadah travel", "mukena", "sepatu anak",
    "mainan edukasi", "rak sepatu", "kipas angin mini", "rice cooker", "blender portable",
]
VARIANTS = [
    "terbaru", "premium", "original", "limited edition", "ukuran besar", "warna hitam",
    "model terbaru", "edisi spesial", "kualitas import", "bahan tebal",
]
QTYS = ["2", "3", "5", "10", "12", "20", "24", "50", "100"]
CITIES = [
    "Semarang", "Jakarta", "Bandung", "Surabaya", "Yogyakarta", "Solo", "Malang",
    "Denpasar", "Medan", "Makassar", "Bekasi", "Depok", "Tangerang", "Bogor",
]
SIZES = ["S", "M", "L", "XL", "XXL", "40", "41", "42", "43", "all size"]
COLORS = ["hitam", "putih", "navy", "abu", "merah", "hijau", "cream", "coklat"]
EVENTS = [
    "arisan", "wisuda", "ulang tahun", "seminar", "pengajian", "acara kantor", "bazar",
    "reuni", "pernikahan", "lomba", "acara keluarga", "open house",
]
DAYS = ["Jumat", "Senin", "besok", "minggu depan", "tanggal 20", "akhir bulan"]
NEEDS = ["hadiah", "dipakai harian", "usaha", "koleksi", "toko", "proyek", "acara keluarga"]

POSITIONS = [
    "admin", "staff admin", "customer service", "sales", "marketing", "kasir", "gudang",
    "kurir", "operator produksi", "akuntan", "desainer grafis", "programmer", "driver",
    "security", "barista", "teknisi", "front office", "hrd", "finance",
    "social media specialist", "staff gudang", "operator mesin",
]
MAJORS = [
    "teknik informatika", "sistem informasi", "akuntansi", "manajemen", "teknik mesin",
    "teknik elektro", "desain komunikasi visual", "administrasi perkantoran",
    "ilmu komunikasi", "perhotelan", "multimedia", "teknik komputer",
    "pendidikan ekonomi", "sastra inggris", "psikologi", "teknik industri",
]
YEARS = ["1", "2", "3", "5"]
CAMPUSES = [
    "Undip", "Unnes", "Udinus", "Polines", "Unissula", "UIN Walisongo",
    "Unika Soegijapranata", "Universitas Brawijaya", "UGM", "Universitas Dian Nuswantoro",
    "Politeknik Negeri Semarang", "Universitas Negeri Semarang",
]
SEMESTERS = ["4", "5", "6", "7", "8"]
BATCHES = ["1", "2", "3", "4", "ganjil", "genap"]

COMPANIES = [
    "PT Maju Jaya", "CV Sumber Rejeki", "PT Nusantara Digital", "CV Karya Mandiri",
    "PT Sentosa Abadi", "Toko Berkah Jaya", "PT Global Teknologi", "Yayasan Cendekia",
    "PT Prima Logistik", "CV Tiga Putra", "PT Cahaya Timur", "CV Mandiri Sejahtera",
]
GOODS = [
    "alat tulis kantor", "kebutuhan pantry", "perangkat komputer", "mebel kantor",
    "seragam karyawan", "jasa kebersihan", "katering", "ATK", "percetakan",
    "jasa keamanan", "perlengkapan rapat", "mesin fotokopi",
]
INVOICE_NUMBERS = [
    "INV-2026-001", "INV-2026-014", "INV-2026-027", "INV-2026-033",
    "INV-2026-048", "INV-2026-052", "INV-2026-067", "INV-2026-071",
]
EMAILS = [
    "user@perusahaan.co.id", "admin@tokoberkah.id", "finance@majujaya.com",
    "it@nusantara.id", "ops@sentosa.co.id", "vendor@karya.id", "hrd@globaltech.co.id",
]
PLATFORMS = ["Instagram", "TikTok", "website", "media online", "radio", "YouTube", "portal berita"]
COMMUNITIES = [
    "Himpunan Mahasiswa", "Komunitas UMKM Semarang", "Komunitas Blogger",
    "Yayasan Peduli", "Komunitas Startup", "BEM Fakultas", "Karang Taruna",
]

TEMPLATES: Dict[str, List[str]] = {
    "sales": [
        "Halo kak, saya mau tanya harga {produk} yang {varian}. Masih ada stok?",
        "Permisi min, {produk} nya ready gak? Kalau ready saya mau order {qty} pcs",
        "Kak mau tanya harga {produk} untuk {qty} pcs, ada diskon kalau ambil banyak?",
        "Siang, saya minat beli {produk}. Bisa kirim katalog dan daftar harganya?",
        "Mau order {produk} dong, ongkir ke {kota} berapa ya?",
        "Halo, produk {produk} ada ukuran {ukuran}? Saya mau beli {qty} biji",
        "Kak, harga {produk} berapa? Kalau COD bisa? Saya mau ambil {qty}",
        "Permisi, saya mau jadi reseller. Gimana syarat dan harga grosirnya?",
        "Min, minta pricelist {produk} dong. Saya butuh {qty} untuk pengadaan proyek",
        "Selamat pagi, saya mau pesan {produk} {qty} pcs. Pembayaran via transfer bisa?",
        "Halo kak, stok {produk} warna {warna} masih tersedia? Saya minat beli",
        "Kak saya mau beli {produk} buat {acara}. Bisa dikirim sebelum {hari}?",
        "Minta info harga dan stok {produk} dong, mau order buat dijual lagi",
        "Halo, apakah menerima pesanan grosir {produk}? Saya butuh {qty} pcs",
        "Kak, produk {produk} ini cocok buat {kebutuhan}? Saya mau beli 2",
        "Permisi kak, mau tanya harga paket {produk}, ada promo atau gratis ongkir?",
        "Saya lihat katalog {produk} di status. Mau order {qty} pcs kak",
        "Pagi, saya mau minta sample {produk} dulu, kalau cocok nanti beli banyak",
        "Kak, bisa bantu cek harga {produk} ukuran {ukuran}? Mau beli hari ini",
        "Halo min, saya berminat dengan {produk}. Berapa harga dan berapa lama pengiriman?",
        "Permisi, saya mau pesan {produk} custom {qty} pcs, bisa produksi berapa lama?",
        "Kak, apakah {produk} ready stock? Saya mau bayar langsung via transfer",
        "Mau tanya dong, harga {produk} untuk reseller berapa? Saya mau ambil grosir",
        "Halo, saya mau beli {produk} {qty} pcs. Bisa kirim ke alamat saya di {kota}?",
        "Kak min, ada diskon untuk pembelian {produk} {qty} pcs? Saya mau order sekarang",
        "Selamat sore, saya mau tanya ketersediaan dan harga {produk} ukuran {ukuran}",
        "Min, saya order {produk} {qty} pcs ya. Tolong info total pembayaran dan ongkir",
        "Halo kak, saya mau tanya produk {produk} yang varian {varian}. Bisa COD?",
        "Permisi, saya cari {produk} untuk dijual lagi. Ada harga khusus reseller?",
        "Kak, saya mau beli {produk} {qty} pcs untuk acara {acara}, stoknya cukup gak?",
        "Siang min, mau pesan {produk} dong. Berapa total harga plus ongkir ke {kota}?",
        "Halo, saya mau tanya harga {produk} dan cara pembayarannya. Saya minat order {qty}",
        "Kak, produk {produk} ada yang ukuran {ukuran}? Mau beli buat hadiah",
        "Minta dong katalog dan harga {produk}. Saya mau order untuk toko saya",
        "Permisi kak, {produk} nya ready? Saya butuh {qty} pcs cepat, bisa kirim hari ini?",
        "Selamat siang, saya mau tanya harga grosir {produk} untuk usaha saya",
        "Kak, saya sudah lihat katalognya. Mau order {produk} {qty} pcs, totalnya berapa?",
        "Halo, apakah bisa kirim {produk} ke {kota}? Saya mau beli {qty} pcs",
        "Min, produk {produk} warna {warna} ready gak? Mau pesan buat {acara}",
        "Kak, saya mau beli {produk} untuk dijual lagi di toko saya, harga grosirnya berapa?",
    ],
    "loker": [
        "Halo kak, saya mau tanya lowongan kerja untuk posisi {posisi}. Masih dibuka?",
        "Permisi, saya lihat info loker {posisi}. Bagaimana cara melamar?",
        "Selamat pagi, saya mau kirim lamaran untuk posisi {posisi}. Kirim CV ke mana?",
        "Kak, apakah perusahaan sedang rekrutmen {posisi}? Saya lulusan {jurusan}",
        "Halo, saya mau apply kerja di posisi {posisi}. Syaratnya apa saja?",
        "Permisi min, ada lowongan {posisi} untuk fresh graduate? Saya minat melamar",
        "Siang, saya mau tanya jadwal walk-in interview untuk posisi {posisi}",
        "Halo kak, saya sudah kirim CV via email. Mohon dicek lamaran saya untuk {posisi}",
        "Kak, lowongan {posisi} masih tersedia? Saya punya pengalaman {tahun} tahun",
        "Permisi, saya mau melamar kerja sebagai {posisi}. Apakah bisa via WhatsApp?",
        "Halo, saya baca loker {posisi} di Instagram. Apa saja kualifikasi yang dicari?",
        "Pagi kak, saya fresh graduate {jurusan}. Ada lowongan yang cocok untuk saya?",
        "Kak, saya mau tanya gaji dan benefit untuk posisi {posisi} yang dibuka",
        "Permisi, saya sudah melamar posisi {posisi} minggu lalu. Kapan pengumumannya?",
        "Halo min, saya mau daftar lowongan kerja {posisi}. Form pendaftarannya di mana?",
        "Kak, saya lulusan SMK {jurusan}. Bisa melamar posisi {posisi}?",
        "Selamat sore, saya mau tanya loker untuk {posisi} di cabang {kota}. Ada?",
        "Permisi kak, saya tertarik dengan lowongan {posisi}. Apakah harus bawa CV langsung?",
        "Halo, saya mau apply posisi {posisi}. Pengalaman saya {tahun} tahun di bidang itu",
        "Kak min, info rekrutmen {posisi} untuk penempatan {kota} masih ada?",
        "Mau tanya dong, syarat melamar posisi {posisi} apa aja? Saya mau kirim lamaran",
        "Halo kak, saya mau melamar jadi {posisi}. Apakah dibuka untuk lulusan baru?",
        "Permisi, saya lihat ada hiring {posisi}. Boleh info detail pekerjaan dan gajinya?",
        "Pagi, saya mau tanya cara melamar lowongan {posisi} lewat WhatsApp",
        "Kak, saya dapat info loker {posisi} dari teman. Apakah masih dibuka?",
        "Halo, saya mau kirim CV untuk posisi {posisi}. Apa alamat email rekrutmennya?",
        "Permisi min, saya lulusan S1 {jurusan} dan mau melamar kerja posisi {posisi}",
        "Selamat pagi kak, saya mau tanya apakah lowongan {posisi} masih open?",
        "Kak, saya mau apply kerja bagian {posisi}. Apa saja dokumen yang harus dikirim?",
        "Halo, saya sedang mencari pekerjaan dan tertarik posisi {posisi}. Bisa melamar sekarang?",
        "Min, saya mau tanya lowongan {posisi} full time. Saya siap interview kapan saja",
        "Permisi kak, saya mau daftar rekrutmen {posisi}. Apakah ada batas usia?",
        "Kak, saya lulusan {jurusan} dengan pengalaman {tahun} tahun, ada posisi {posisi}?",
        "Halo, saya mau melamar posisi {posisi} yang diiklankan. Mohon info selanjutnya",
        "Siang min, apakah masih membuka lowongan {posisi}? Saya mau kirim lamaran hari ini",
        "Kak, saya lihat iklan loker {posisi} di jobstreet. Masih aktif?",
        "Selamat sore, saya mau tanya formasi {posisi} untuk penempatan {kota}",
        "Halo min, saya mau tanya kapan batas akhir pendaftaran lowongan {posisi}?",
        "Permisi, saya mau mengajukan lamaran kerja untuk posisi {posisi}. Prosedurnya bagaimana?",
        "Kak, saya punya pengalaman {tahun} tahun sebagai {posisi}. Apakah masih dibuka?",
    ],
    "magang": [
        "Halo kak, saya mahasiswa {jurusan} mau tanya program magang di perusahaan ini",
        "Permisi, apakah perusahaan menerima magang/PKL untuk mahasiswa {jurusan}?",
        "Selamat pagi, saya mahasiswa {kampus} mau ajukan magang untuk semester {semester}",
        "Kak, saya butuh tempat magang untuk PKL. Apakah bisa di sini?",
        "Permisi min, saya mau daftar magang MBKM. Apa syarat dan berkasnya?",
        "Halo, saya mahasiswa tingkat akhir butuh tempat internship untuk tugas akhir",
        "Kak, apakah ada program magang untuk posisi {posisi}? Saya mahasiswa {jurusan}",
        "Siang, saya mau tanya prosedur pengajuan magang dan surat pengantar kampus",
        "Permisi, saya mau minta tanda tangan dosen pembimbing magang di sini bisa?",
        "Halo kak, saya cari tempat magang untuk mengisi libur semester. Ada slot?",
        "Kak, saya mahasiswa {kampus} jurusan {jurusan}. Boleh minta info form magang?",
        "Permisi, saya mau tanya apakah dibuka magang untuk mahasiswa semester {semester}?",
        "Halo min, saya mau ajukan internship di bagian {posisi}. Bagaimana caranya?",
        "Kak, saya butuh 20 SKS magang. Apakah perusahaan ini buka penerimaan magang?",
        "Selamat sore, saya mahasiswa {jurusan} dan mau PKL di perusahaan ini. Bisa?",
        "Permisi kak, saya mau tanya konversi SKS magang dan syarat kerja samanya",
        "Halo, saya sudah kirim surat pengajuan magang dari kampus. Mohon dicek ya kak",
        "Kak, saya mau tanya jadwal seleksi program magang batch {batch}. Kapan dibuka?",
        "Permisi min, saya mahasiswa {kampus} sedang mencari tempat internship. Apakah ada lowongan magang?",
        "Halo kak, saya mau daftar PKL untuk jurusan {jurusan}. Apakah diterima?",
        "Siang, saya mau tanya apakah ada slot magang untuk mahasiswa {jurusan}?",
        "Kak, saya mau magang di divisi {posisi}. Syarat administrasinya apa ya?",
        "Permisi, saya mahasiswa dan mau mengajukan magang. Boleh dikirim proposalnya?",
        "Halo min, saya butuh tempat magang buat syarat kelulusan. Apakah bisa bantu?",
        "Kak, apakah perusahaan ini menerima anak magang dari kampus {kampus}?",
        "Selamat pagi, saya mau tanya program internship batch {batch} untuk mahasiswa",
        "Permisi kak, saya mau minta info pendaftaran magang dan berkas yang perlu disiapkan",
        "Halo, saya mahasiswa {jurusan} semester {semester} mau melamar program magang",
        "Kak, saya mau ajukan PKL di bagian {posisi}. Berapa lama durasi magangnya?",
        "Permisi min, apakah ada kesempatan magang untuk mahasiswa yang belum punya pengalaman?",
        "Halo kak, saya mau tanya apakah magang di sini unpaid atau ada tunjangan?",
        "Siang, saya mahasiswa {kampus} dan butuh surat balasan magang. Bisa dibantu?",
        "Kak, saya mau daftar program magang merdeka. Apakah perusahaan sudah terdaftar?",
        "Permisi, saya cari tempat PKL untuk anak {jurusan}. Apakah masih buka?",
        "Halo min, saya mau tanya syarat magang untuk mahasiswa semester {semester}. Mohon infonya",
        "Kak, saya mahasiswa {kampus} dan mau tanya lowongan magang di divisi {posisi}",
        "Permisi, saya mau tanya apakah bisa magang sambil kuliah? Saya mahasiswa semester {semester}",
        "Selamat siang, saya butuh tempat PKL di {kota}. Apakah perusahaan menerima?",
        "Halo kak, saya mau ajukan magang untuk memenuhi mata kuliah praktik kerja lapangan",
        "Kak, apakah ada program magang untuk mahasiswa {jurusan} di semester {semester}?",
    ],
    "general": [
        "Halo admin, saya dari vendor {perusahaan} mau menawarkan kerja sama pengadaan {barang}",
        "Permisi, saya mau mengajukan penawaran kolaborasi untuk event {acara} di {kota}",
        "Selamat pagi, saya mau tanya tagihan invoice bulan ini. Nomor invoice saya {nomor}",
        "Kak, akun CRM saya error dan tidak bisa login. Mohon bantuannya",
        "Halo, saya mau komplain karena pesanan saya belum diproses. Ini bukan soal produk",
        "Permisi admin, saya mau minta reset password akun. Email saya {email}",
        "Siang, saya dari media partner mau ajak kerja sama promosi di {platform}",
        "Halo kak, saya mau menanyakan prosedur pengajuan invoice untuk pembayaran",
        "Permisi, apakah perusahaan menerima vendor katering untuk operasional kantor?",
        "Kak, saya mau lapor aplikasi CRM error saat upload data. Ada kendala server?",
        "Halo, saya dari komunitas {komunitas} mau mengundang perusahaan jadi sponsor acara",
        "Permisi min, saya mau tanya status pembayaran invoice nomor {nomor}",
        "Selamat sore, saya mau menawarkan jasa desain untuk kebutuhan branding perusahaan",
        "Halo kak, saya mau komplain pelayanan admin kemarin. Mohon ditindaklanjuti",
        "Permisi, saya dari perusahaan {perusahaan} mau kirim proposal kerja sama distribusi",
        "Kak admin, akun saya terkunci setelah salah password. Bagaimana cara membukanya?",
        "Halo min, saya mau tanya jadwal operasional kantor dan alamat kunjungan vendor",
        "Siang, saya mau mengajukan pertanyaan soal tagihan yang belum masuk",
        "Halo, saya dari {perusahaan} mau minta konfirmasi undangan meeting besok",
        "Kak, saya mau tanya apakah bisa request faktur pajak untuk invoice bulan lalu?",
        "Permisi admin, saya mau melaporkan bug di website. Halaman pembayaran error",
        "Halo, saya mau tanya tentang kerja sama sponsorship untuk acara kampus",
        "Permisi, saya mau tanya siapa PIC untuk urusan vendor dan pengadaan barang?",
        "Halo min, saya mau mengajukan kerja sama sewa tempat untuk event komunitas",
        "Kak, saya mau komplain karena data saya di CRM tidak sinkron. Mohon dicek",
        "Selamat pagi, saya dari {platform} mau menawarkan jasa iklan untuk brand ini",
        "Permisi, saya mau tanya prosedur penerimaan vendor baru di perusahaan",
        "Halo kak, saya mau lapor kendala teknis: notifikasi WhatsApp tidak masuk ke CRM",
        "Siang min, saya mau minta bantuan admin untuk verifikasi akun perusahaan",
        "Permisi, saya dari yayasan {komunitas} mau mengajukan proposal donasi dan kerja sama",
        "Halo, saya mau menanyakan tagihan langganan yang dobel charge. Mohon dicek",
        "Kak admin, saya mau tanya jam layanan kantor untuk keperluan audiensi vendor",
        "Permisi min, saya mau kirim dokumen penawaran kerja sama via email. Alamatnya apa?",
        "Halo, saya mau tanya apakah bisa request invoice baru karena data perusahaan berubah",
        "Kak, saya dari vendor percetakan mau kirim contoh penawaran untuk kebutuhan kantor",
        "Selamat siang, saya mau melaporkan error pada dashboard CRM. Halaman gagal dimuat",
        "Permisi admin, saya mau menanyakan status verifikasi akun vendor perusahaan kami",
        "Halo min, saya dari komunitas {komunitas} mau ajak kolaborasi acara di {kota}",
        "Kak, saya mau komplain soal pengiriman dokumen yang belum diterima admin",
        "Permisi, saya mau mengajukan penawaran jasa konsultasi untuk operasional perusahaan",
    ],
}

# Template tambahan berleksikon tumpang-tindih agar batas antar-kelas lebih realistis
OVERLAP_TEMPLATES: Dict[str, List[str]] = {
    "sales": [
        "Halo kak, saya dari vendor mau order {qty} pcs {produk} untuk pengadaan kantor",
        "Permisi, saya mau tanya harga {produk} untuk seragam karyawan perusahaan. Bisa kirim penawaran?",
        "Kak, saya butuh penawaran harga untuk pengadaan {barang} di kantor",
        "Halo min, saya mau beli {produk} untuk dijual lagi. Ada harga reseller?",
        "Kak, saya mau pesan {produk} untuk acara kantor. Bisa kirim ke {kota}?",
        "Halo, saya mau order {qty} pcs {produk} untuk proyek perusahaan. Mohon info stok dan pengiriman",
        "Selamat pagi, saya dari instansi mau beli {produk} untuk kebutuhan kantor, minta katalog",
        "Permisi kak, saya butuh {qty} pcs {produk} untuk perusahaan. Bisa terbitkan penawaran harga?",
    ],
    "loker": [
        "Halo kak, apakah ada lowongan posisi sales admin di perusahaan ini?",
        "Permisi, saya mau melamar posisi marketing. Saya lulusan {jurusan} berpengalaman {tahun} tahun",
        "Kak, saya lihat lowongan admin di Instagram. Masih ada formasi?",
        "Selamat pagi, saya mau apply kerja sebagai customer service, syaratnya apa?",
        "Halo min, apakah perusahaan sedang rekrutmen admin atau sales? Saya mau kirim CV",
        "Kak, saya lulusan baru mau melamar posisi admin. Bisa info gajinya?",
        "Permisi, lowongan sales untuk penempatan {kota} masih dibuka gak?",
        "Halo, saya dapet info rekrutmen staff admin dari teman. Bener gak?",
    ],
    "magang": [
        "Halo kak, saya mahasiswa mau tanya program magang di divisi sales, ada slot?",
        "Permisi min, apakah perusahaan menerima PKL untuk mahasiswa jurusan marketing?",
        "Kak, saya mahasiswa semester {semester} mau magang di bagian admin. Syaratnya apa?",
        "Halo, saya butuh tempat magang untuk tugas akhir, bisa di divisi customer service?",
        "Permisi, saya mau daftar internship di bagian sales selama 3 bulan",
        "Kak, kampus saya minta surat balasan PKL. Apakah perusahaan bisa menerima mahasiswa {jurusan}?",
        "Selamat siang, saya mau ajukan praktik kerja lapangan di bagian admin",
        "Halo min, saya mahasiswa dan mau tanya slot magang batch {batch}",
    ],
    "general": [
        "Halo admin, saya dari vendor {perusahaan} mau kirim penawaran harga untuk pengadaan {barang} kantor",
        "Permisi, saya dari media partner mau ajak kerja sama promosi produk di {platform}",
        "Kak, saya mau menawarkan jasa desain untuk kebutuhan branding produk perusahaan",
        "Halo min, saya mau tanya siapa PIC untuk pengadaan barang dan vendor?",
        "Permisi, saya mau mengajukan penawaran harga untuk event perusahaan di {kota}",
        "Selamat pagi, saya dari yayasan mau minta info kerja sama program magang",
        "Kak admin, saya mau tanya prosedur pendaftaran vendor baru untuk pengadaan barang",
        "Halo, saya mau lapor error di akun CRM perusahaan, tidak bisa login",
    ],
}

for _intent, _extra in OVERLAP_TEMPLATES.items():
    TEMPLATES[_intent] = TEMPLATES[_intent] + _extra

GREETINGS = [
    "Halo kak,", "Permisi kak,", "Selamat pagi,", "Selamat siang,", "Selamat sore,",
    "Pagi min,", "Siang kak,", "Assalamualaikum,", "Halo min,", "Permisi admin,",
]
SUFFIXES = [
    "", "", "", "Mohon infonya ya kak.", "Terima kasih.", "Ditunggu balasannya.",
    "Makasih banyak.", "Tolong dibantu ya.", "Mohon arahannya.",
]

SLOT_FUNCS = {
    "produk": lambda rng: rng.choice(PRODUCTS),
    "varian": lambda rng: rng.choice(VARIANTS),
    "qty": lambda rng: rng.choice(QTYS),
    "kota": lambda rng: rng.choice(CITIES),
    "ukuran": lambda rng: rng.choice(SIZES),
    "warna": lambda rng: rng.choice(COLORS),
    "acara": lambda rng: rng.choice(EVENTS),
    "hari": lambda rng: rng.choice(DAYS),
    "kebutuhan": lambda rng: rng.choice(NEEDS),
    "posisi": lambda rng: rng.choice(POSITIONS),
    "jurusan": lambda rng: rng.choice(MAJORS),
    "tahun": lambda rng: rng.choice(YEARS),
    "kampus": lambda rng: rng.choice(CAMPUSES),
    "semester": lambda rng: rng.choice(SEMESTERS),
    "batch": lambda rng: rng.choice(BATCHES),
    "perusahaan": lambda rng: rng.choice(COMPANIES),
    "barang": lambda rng: rng.choice(GOODS),
    "nomor": lambda rng: rng.choice(INVOICE_NUMBERS),
    "email": lambda rng: rng.choice(EMAILS),
    "platform": lambda rng: rng.choice(PLATFORMS),
    "komunitas": lambda rng: rng.choice(COMMUNITIES),
}

_INFORMAL_MAP = {
    "tidak": "gak",
    "mau": "pengen",
    "sudah": "udh",
    "berapa": "brp",
    "bagaimana": "gmn",
    "banget": "bgt",
    "kak": "kakk",
    "admin": "min",
    "memang": "memang",
    "bisa": "bs",
    "dengan": "dgn",
    "untuk": "buat",
    "saya": "aku",
    "kamu": "lu",
    "tapi": "tp",
    "karena": "krn",
    "sekarang": "skrg",
    "besok": "bsok",
}


def _informalize(text: str, rng: random.Random, probability: float = 0.35) -> str:
    """Menyuntikkan variasi slang/typo ringan yang tetap dapat dinormalisasi kamus."""
    if rng.random() > probability:
        return text
    candidates = [w for w in _INFORMAL_MAP if re.search(rf"\b{re.escape(w)}\b", text)]
    if not candidates:
        return text
    n = min(len(candidates), rng.choice([1, 1, 2]))
    chosen = rng.sample(candidates, k=n)
    for word in chosen:
        replacement = _INFORMAL_MAP[word]
        text = re.sub(rf"\b{re.escape(word)}\b", replacement, text, count=1)
    return text


def _render_template(template: str, rng: random.Random) -> str:
    def repl(match: re.Match) -> str:
        key = match.group(1)
        return SLOT_FUNCS[key](rng)

    return re.sub(r"\{(\w+)\}", repl, template)


def _make_message(intent: str, rng: random.Random) -> str:
    core = _render_template(rng.choice(TEMPLATES[intent]), rng)
    lowered = core.lower()
    starts_with_greeting = any(
        lowered.startswith(g) for g in ("halo", "permisi", "selamat", "pagi", "siang", "assalamualaikum")
    )
    prefix = ""
    if not starts_with_greeting and rng.random() < 0.7:
        prefix = rng.choice(GREETINGS) + " "
    suffix = ""
    if rng.random() < 0.45:
        suffix = " " + rng.choice(SUFFIXES).strip()
        if suffix.strip() == "":
            suffix = ""
    message = f"{prefix}{core}{suffix}".strip()
    message = _informalize(message, rng)
    return re.sub(r"\s+", " ", message)


# ---------------------------------------------------------------------------
# Hard test tulisan tangan (10 per kelas, independen dari template)
# ---------------------------------------------------------------------------

HARD_TEST_ROWS: List[Tuple[str, str]] = [
    # --- SALES (10) ---
    ("Pagi kak, saya mau ambil produk yang kemarin diinfokan. Harganya masih sama?", "sales"),
    ("Min, ready kan sepatu ukuran 42? Saya mau beli dua pasang", "sales"),
    ("Halo, kalau order 50 pcs bisa dapat harga grosir gak?", "sales"),
    ("Kak, saya sudah transfer ya buat pesanan kaos tadi. Tolong dicek", "sales"),
    ("Minta katalog sama ongkir ke Bandung dong, saya minat yang warna hitam", "sales"),
    ("Bisa COD gak kak? Saya mau bayar di tempat buat produk ini", "sales"),
    ("Berapa duit satu set alat tulis ini? Saya butuh buat toko", "sales"),
    ("Kak, produknya ada stok lagi gak? Mau pesan 3 aja", "sales"),
    ("Saya mau jadi agen buat jual ulang, ada syarat jadi reseller gak?", "sales"),
    ("Promo bulan ini masih jalan? Saya mau checkout barang di keranjang", "sales"),
    # --- LOKER (10) ---
    ("Permisi, saya lulusan SMK akuntansi. Lagi buka lowongan staff admin gak ya?", "loker"),
    ("Halo kak, saya mau ngirim lamaran buat posisi kurir. Alamat emailnya di mana?", "loker"),
    ("Min, saya dapet info kalau sini lagi hiring warehouse. Bener gak?", "loker"),
    ("Saya mau wawancara besok buat kerja di bagian gudang, jam berapa ya?", "loker"),
    ("Kak, apakah masih ada formasi untuk posisi kasir? Saya pengalaman 2 tahun", "loker"),
    ("Selamat siang, saya mau daftar kerja jadi sopir. Syaratnya apa aja?", "loker"),
    ("HRD-nya bisa dihubungi lewat nomor ini gak? Saya baru kirim CV", "loker"),
    ("Saya lihat iklan rekrutmen di IG. Untuk penempatan Surabaya masih tersedia?", "loker"),
    ("Kak, fresh graduate boleh apply posisi marketing?", "loker"),
    ("Mau tanya, lowongan part time untuk mahasiswa? Saya kuliah sambil kerja", "loker"),
    # --- MAGANG (10) ---
    ("Halo, saya anak semester 5 butuh tempat buat PKL. Kapan pendaftaran dibuka?", "magang"),
    ("Permisi, kampus saya minta surat balasan magang dari perusahaan ini", "magang"),
    ("Kak, program internship batch depan buka gak? Saya mahasiswa informatika", "magang"),
    ("Saya mau magang buat syarat wisuda, harus ngajuin apa dulu ya?", "magang"),
    ("Min, ada slot praktik kerja lapangan untuk jurusan mesin?", "magang"),
    ("Halo kak, saya sama temen mau magang di sini selama 3 bulan, bisa gak?", "magang"),
    ("Dosen pembimbing saya nyuruh cari tempat magang sebelum semester depan", "magang"),
    ("Kak, pengajuan magang MBKM lewat kampus atau langsung ke perusahaan?", "magang"),
    ("Saya butuh tanda tangan pembimbing lapangan buat laporan magang", "magang"),
    ("Bisa minta info form pendaftaran PKL? Saya mahasiswa D3", "magang"),
    # --- GENERAL (10) ---
    ("Pagi, saya dari vendor cleaning service mau offer jasa kebersihan buat kantor", "general"),
    ("Halo admin, invoice bulan Februari belum saya terima, bisa dikirim ulang?", "general"),
    ("Kak, aplikasi CRM-nya down sejak pagi. Semua tim gak bisa akses", "general"),
    ("Saya mau komplain, pesanan dari vendor kita salah kirim alamat", "general"),
    ("Permisi, saya dari EO mau ajak sponsorship untuk acara gathering perusahaan", "general"),
    ("Min, tolong reset password akun CRM untuk user baru, emailnya ada di bawah", "general"),
    ("Halo, ada double charge di tagihan langganan bulan ini. Mohon dicek finance", "general"),
    ("Kami dari media online mau kolaborasi konten dengan brand ini, siapa PIC-nya?", "general"),
    ("Kak, mau lapor bug di halaman login. Tombol submit gak berfungsi", "general"),
    ("Permisi, prosedur daftar vendor baru di perusahaan ini gimana ya?", "general"),
]

# ---------------------------------------------------------------------------
# Sesi ambigu (leksikon tumpang-tindih)
# ---------------------------------------------------------------------------

AMBIGUOUS_ROWS: List[Tuple[str, str]] = [
    # --- LOKER x sales/admin/marketing (20) ---
    ("Halo kak, saya mau tanya lowongan untuk posisi admin. Masih ada?", "loker"),
    ("Permisi, saya lihat lowongan posisi sales di Instagram. Syaratnya apa saja?", "loker"),
    ("Kak, apakah ada lowongan posisi marketing untuk lulusan baru?", "loker"),
    ("Min, saya mau melamar posisi sales. Kirim CV ke mana ya?", "loker"),
    ("Kak, apakah ada lowongan posisi customer service? Saya lulusan baru.", "loker"),
    ("Halo min, saya mau tanya lowongan staff admin di cabang Semarang.", "loker"),
    ("Permisi, saya lulusan D3 administrasi, ada formasi admin untuk penempatan Semarang?", "loker"),
    ("Kak, saya mau lamar posisi admin. Syarat dan berkasnya apa saja?", "loker"),
    ("Halo, saya dapet info rekrutmen admin dari teman. Masih dibuka?", "loker"),
    ("Permisi kak, lowongan posisi admin untuk lulusan SMK masih ada?", "loker"),
    ("Kak, saya mau apply posisi customer service. Pengalaman saya 2 tahun.", "loker"),
    ("Halo, saya mau tanya lowongan posisi sales untuk penempatan Jakarta.", "loker"),
    ("Selamat pagi, saya lihat lowongan staff admin di portal lowongan. Bisa apply via WhatsApp?", "loker"),
    ("Permisi, apakah masih ada formasi admin untuk lulusan administrasi perkantoran?", "loker"),
    ("Kak, saya pengalaman 2 tahun di marketing, apakah ada lowongan posisi marketing?", "loker"),
    ("Halo kak, saya mau melamar posisi admin. Apa saja dokumen yang perlu dikirim?", "loker"),
    ("Min, saya mau tanya info lowongan posisi sales admin. Masih dibuka?", "loker"),
    ("Permisi, saya lihat iklan rekrutmen admin di IG. Batas akhirnya kapan?", "loker"),
    ("Kak, lowongan posisi customer service untuk lulusan SMK masih dibuka?", "loker"),
    ("Halo, saya mau tanya jadwal wawancara untuk posisi sales besok.", "loker"),

    # --- MAGANG x sales/admin/marketing (20) ---
    ("Kak, apakah ada program magang di bagian sales? Saya mahasiswa.", "magang"),
    ("Permisi min, saya mahasiswa mau tanya slot magang untuk posisi marketing.", "magang"),
    ("Halo, saya mahasiswa butuh tempat PKL di divisi admin. Apakah bisa?", "magang"),
    ("Kak, saya mau internship di bagian sales selama 3 bulan. Syaratnya apa?", "magang"),
    ("Permisi, saya mahasiswa D3 mau ajukan PKL ke bagian customer service.", "magang"),
    ("Halo min, apakah perusahaan menerima magang untuk mahasiswa jurusan marketing?", "magang"),
    ("Kak, saya mau tanya program magang batch 2 untuk mahasiswa semester 6.", "magang"),
    ("Permisi, saya mahasiswa butuh tempat magang di divisi sales. Apakah bisa?", "magang"),
    ("Halo kak, saya mahasiswa dan mau tanya program magang di bagian admin.", "magang"),
    ("Kak, apakah ada slot magang untuk mahasiswa jurusan marketing?", "magang"),
    ("Selamat pagi, saya mau ajukan praktik kerja lapangan di bagian sales.", "magang"),
    ("Permisi kak, saya mahasiswa tingkat akhir cari tempat magang di divisi customer service.", "magang"),
    ("Halo, saya mau minta tanda tangan laporan magang dari pembimbing lapangan.", "magang"),
    ("Kak, kampus saya minta surat balasan magang. Apakah bisa dibantu?", "magang"),
    ("Min, saya butuh 20 SKS magang, apakah bisa ditempatkan di divisi admin?", "magang"),
    ("Permisi, saya mahasiswa dan mau tanya apakah bisa PKL di bagian admin?", "magang"),
    ("Halo kak, saya mahasiswa dan mau tanya lowongan magang di divisi sales?", "magang"),
    ("Kak, saya mahasiswa informatika semester 5, ada program magang di divisi marketing?", "magang"),
    ("Permisi, saya mau ajukan proposal magang dari kampus untuk divisi marketing.", "magang"),
    ("Halo min, saya mahasiswa dan butuh tempat magang di bagian sales. Ada slot?", "magang"),

    # --- SALES x vendor/kantor/perusahaan (20) ---
    ("Halo min, saya mau order untuk kantor, minta info harga grosir dong.", "sales"),
    ("Kak, saya mau beli produk untuk perusahaan. Bisa kirim penawaran harga?", "sales"),
    ("Permisi, saya dari vendor mau pesan 50 pcs untuk pengadaan barang kantor.", "sales"),
    ("Kak, saya butuh katalog harga untuk pengadaan proyek. Bisa COD?", "sales"),
    ("Halo, saya mau tanya harga satuan dan stok untuk kebutuhan kantor.", "sales"),
    ("Permisi min, saya mau order 100 pcs kaos untuk seragam kantor. Ada diskon?", "sales"),
    ("Kak, saya dari perusahaan mau beli produk ini untuk hadiah klien. Bisa kirim?", "sales"),
    ("Halo, saya butuh penawaran harga untuk pembelian alat tulis kantor.", "sales"),
    ("Permisi, saya mau beli produk untuk dijual lagi, minta penawaran produk dong.", "sales"),
    ("Kak, saya mau pesan dalam jumlah banyak untuk kebutuhan proyek. Stok ada?", "sales"),
    ("Halo min, saya mau beli untuk kantor cabang. Ongkirnya berapa?", "sales"),
    ("Permisi, saya cari vendor katering untuk acara kantor. Bisa pesan untuk 100 orang?", "sales"),
    ("Kak, saya mau tanya harga produk untuk pengadaan perusahaan. Bisa kirim katalog?", "sales"),
    ("Halo, saya butuh transfer untuk pesanan 20 pcs, totalnya berapa?", "sales"),
    ("Min, saya mau beli alat tulis untuk kebutuhan kantor. Ada stok?", "sales"),
    ("Permisi kak, apakah bisa buat penawaran harga untuk pembelian 50 pcs?", "sales"),
    ("Halo, saya mau order katering untuk rapat kantor besok pagi. Bisa?", "sales"),
    ("Kak, saya dari toko mau beli grosir untuk dijual ulang, minta penawaran produk dong.", "sales"),
    ("Permisi, saya mau pesan seragam karyawan untuk perusahaan. Bisa produksi 100 pcs?", "sales"),
    ("Min, saya butuh katalog harga dan ongkir untuk pengadaan barang di Surabaya.", "sales"),

    # --- GENERAL x sales/magang/kampus (20) ---
    ("Permisi, saya dari vendor mau kirim penawaran harga produk ke perusahaan.", "general"),
    ("Halo admin, saya dari vendor katering mau menawarkan jasa untuk acara kantor.", "general"),
    ("Kak, saya mau tanya prosedur pengajuan vendor baru di perusahaan.", "general"),
    ("Permisi min, saya mau kirim proposal kerja sama pengadaan barang untuk kantor.", "general"),
    ("Halo, saya dari perusahaan mau menawarkan jasa konsultasi untuk tim sales.", "general"),
    ("Kak admin, saya mau minta info tentang kerja sama sponsorship acara kampus.", "general"),
    ("Selamat pagi, saya mau menanyakan prosedur rekrutmen vendor untuk perusahaan.", "general"),
    ("Permisi, saya dari media partner mau ajak kolaborasi promosi produk.", "general"),
    ("Halo min, saya mau tanya siapa PIC untuk pengadaan barang dan vendor.", "general"),
    ("Kak, saya mau komplain soal tagihan produk bulan lalu.", "general"),
    ("Permisi, saya dari EO mau mengajukan penawaran harga untuk event perusahaan.", "general"),
    ("Halo, saya mau tanya prosedur pendaftaran vendor baru untuk pengadaan barang kantor.", "general"),
    ("Kak admin, saya dari yayasan mau minta info kerja sama program magang.", "general"),
    ("Permisi min, saya mau menawarkan jasa desain untuk kebutuhan branding produk.", "general"),
    ("Halo, saya dari media online mau ajak kerja sama promosi untuk brand ini.", "general"),
    ("Kak, saya dari vendor mau lapor bug di halaman login akun CRM perusahaan.", "general"),
    ("Permisi, saya mau menanyakan tagihan produk bulan lalu yang belum dibayar.", "general"),
    ("Halo admin, saya mau tanya prosedur pengajuan proposal magang untuk kerja sama kampus.", "general"),
    ("Kak, saya dari vendor ATK mau kirim katalog harga untuk kebutuhan kantor.", "general"),
    ("Permisi min, saya mau tanya jadwal meeting dengan tim sales untuk kerja sama.", "general"),
]


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

def _contact_session_counts(rng: random.Random, total_sessions: int) -> List[int]:
    """Partisi total sesi ke dalam kontak dengan 1-3 sesi per kontak."""
    counts: List[int] = []
    remaining = total_sessions
    while remaining > 0:
        c = rng.choices([1, 2, 3], weights=[0.25, 0.45, 0.30], k=1)[0]
        c = min(c, remaining)
        counts.append(c)
        remaining -= c
    return counts


def generate_sessions(seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    contact_plan: List[Tuple[str, int]] = []
    for intent in CLASS_LABELS:
        counts = _contact_session_counts(rng, CLASS_COUNTS[intent])
        for c in counts:
            contact_plan.append((intent, c))

    rng.shuffle(contact_plan)
    total_contacts = len(contact_plan)
    assert sum(c for _, c in contact_plan) == N_SESSIONS, "Total sesi harus tepat N_SESSIONS"

    end_dt = datetime.strptime(REFERENCE_DATE, "%Y-%m-%d %H:%M:%S")
    start_dt = end_dt - timedelta(days=90)
    span_seconds = int((end_dt - start_dt).total_seconds())

    rows = []
    session_counter = 0
    for contact_idx, (intent, n_sessions) in enumerate(contact_plan, start=1):
        contact_id = f"C{contact_idx:05d}"
        for _ in range(n_sessions):
            session_counter += 1
            ts = start_dt + timedelta(seconds=int(np_rng.integers(0, span_seconds + 1)))
            rows.append(
                {
                    "session_id": f"S{session_counter:06d}",
                    "contact_id": contact_id,
                    "timestamp_start": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "first_message_text": _make_message(intent, rng),
                    "intent_label": intent,
                }
            )

    df = pd.DataFrame(rows)
    df = _inject_contact_label_noise(df, rng)
    df = df.sort_values("timestamp_start").reset_index(drop=True)
    return df


N_SALES_NOISE_PAIRS = 14
N_OTHER_NOISE_PAIRS = 6


def _inject_contact_label_noise(df: pd.DataFrame, rng: random.Random) -> pd.DataFrame:
    """Menyuntikkan noise anotasi level kontak (label swap) tanpa mengubah distribusi kelas.

    Sepasang kontak dari kelas berbeda dengan jumlah sesi sama bertukar label. Ini
    mensimulasikan ketidaksempurnaan anotasi CRM dan memberi ruang error propagation
    yang realistis pada Eksperimen C.
    """
    out = df.copy()
    contact_info = (
        out.groupby("contact_id")
        .agg(intent=("intent_label", "first"), n_sessions=("session_id", "count"))
        .reset_index()
    )
    used: set = set()

    def swap_pairs(class_a: str, class_b: str, n_pairs: int) -> int:
        nonlocal out
        candidates_a = contact_info[(contact_info["intent"] == class_a) & (~contact_info["contact_id"].isin(used))]
        candidates_b = contact_info[(contact_info["intent"] == class_b) & (~contact_info["contact_id"].isin(used))]
        pairs = []
        for n_sess in (1, 2, 3):
            a_ids = candidates_a[candidates_a["n_sessions"] == n_sess]["contact_id"].tolist()
            b_ids = candidates_b[candidates_b["n_sessions"] == n_sess]["contact_id"].tolist()
            rng.shuffle(a_ids)
            rng.shuffle(b_ids)
            pairs.extend(list(zip(a_ids, b_ids)))
        rng.shuffle(pairs)
        applied = 0
        for a_id, b_id in pairs[:n_pairs]:
            if a_id in used or b_id in used:
                continue
            out.loc[out["contact_id"] == a_id, "intent_label"] = class_b
            out.loc[out["contact_id"] == b_id, "intent_label"] = class_a
            used.add(a_id)
            used.add(b_id)
            applied += 1
        return applied

    non_sales_classes = ["loker", "magang", "general"]
    applied_sales = 0
    for cls in non_sales_classes:
        remaining = N_SALES_NOISE_PAIRS - applied_sales
        if remaining <= 0:
            break
        applied_sales += swap_pairs("sales", cls, remaining)
    other_pairs = [("loker", "general"), ("magang", "general"), ("loker", "magang")]
    applied_other = 0
    for cls_a, cls_b in other_pairs:
        remaining = N_OTHER_NOISE_PAIRS - applied_other
        if remaining <= 0:
            break
        applied_other += swap_pairs(cls_a, cls_b, remaining)
    return out


def generate_ambiguous_sessions() -> pd.DataFrame:
    rows = []
    for i, (text, intent) in enumerate(AMBIGUOUS_ROWS, start=1):
        rows.append(
            {
                "session_id": f"AMB{i:04d}",
                "contact_id": f"AMBC{i:04d}",
                "first_message_text": text,
                "ground_truth_intent": intent,
            }
        )
    return pd.DataFrame(rows)


def generate_hard_test() -> pd.DataFrame:
    rows = []
    for i, (text, intent) in enumerate(HARD_TEST_ROWS, start=1):
        rows.append(
            {
                "sample_id": f"H{i:03d}",
                "message_text": text,
                "true_intent": intent,
            }
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class PersonaSpec:
    name: str
    weight: float
    params: Dict[str, Tuple[float, float, float, float]]  # mean, sd, low, high


PERSONA_SPECS: List[PersonaSpec] = [
    PersonaSpec(
        name=PERSONA_FRESH,
        weight=0.27,
        params={
            "incoming_msgs": (55, 11, 34, 95),
            "outgoing_msgs": (45, 10, 26, 85),
            "follow_up_count": (6, 1.6, 3, 12),
            "response_rate": (0.86, 0.07, 0.68, 1.0),
            "active_days": (22, 4, 14, 30),
            "days_since_last_interaction": (2.5, 1.5, 0, 6),
        },
    ),
    PersonaSpec(
        name=PERSONA_MODERATE,
        weight=0.33,
        params={
            "incoming_msgs": (22, 5, 12, 38),
            "outgoing_msgs": (20, 5, 10, 35),
            "follow_up_count": (4, 1.2, 2, 8),
            "response_rate": (0.62, 0.09, 0.42, 0.80),
            "active_days": (12, 3, 6, 20),
            "days_since_last_interaction": (9, 2.5, 4, 16),
        },
    ),
    PersonaSpec(
        name=PERSONA_OUTREACH,
        weight=0.22,
        params={
            "incoming_msgs": (7, 3, 1, 18),
            "outgoing_msgs": (52, 10, 30, 85),
            "follow_up_count": (11, 1.8, 7, 15),
            "response_rate": (0.16, 0.07, 0.02, 0.35),
            "active_days": (8, 2.5, 3, 15),
            "days_since_last_interaction": (10, 3.5, 3, 20),
        },
    ),
    PersonaSpec(
        name=PERSONA_DORMANT,
        weight=0.18,
        params={
            "incoming_msgs": (2, 2, 0, 8),
            "outgoing_msgs": (4, 3, 0, 12),
            "follow_up_count": (1, 1, 0, 4),
            "response_rate": (0.08, 0.08, 0.0, 0.30),
            "active_days": (2, 1.5, 0, 6),
            "days_since_last_interaction": (25, 4, 16, 30),
        },
    ),
]


PERSONA_SD_SCALE = 0.75


def _sample_persona_features(np_rng: np.random.Generator, spec: PersonaSpec, n: int) -> pd.DataFrame:
    data = {}
    for feature, (mean, sd, low, high) in spec.params.items():
        values = np_rng.normal(mean, sd * PERSONA_SD_SCALE, size=n)
        values = np.clip(values, low, high)
        if feature in {"incoming_msgs", "outgoing_msgs", "follow_up_count", "active_days"}:
            values = np.rint(values).astype(int)
        elif feature == "days_since_last_interaction":
            values = np.rint(values).astype(int)
        else:
            values = np.round(values, 3)
        data[feature] = values
    return pd.DataFrame(data)


def _generate_engagement_for_contacts(
    np_rng: np.random.Generator,
    contact_ids: List[str],
    specs: List[PersonaSpec],
    inject_missing: bool = True,
) -> pd.DataFrame:
    n = len(contact_ids)
    weights = np.array([s.weight for s in specs], dtype=float)
    weights = weights / weights.sum()
    persona_choices = np_rng.choice(len(specs), size=n, p=weights)
    frames = []
    for idx, spec in enumerate(specs):
        idxs = np.where(persona_choices == idx)[0]
        if len(idxs) == 0:
            continue
        part = _sample_persona_features(np_rng, spec, len(idxs))
        part.insert(0, "_pos", idxs)
        frames.append(part)
    df = pd.concat(frames, ignore_index=True).sort_values("_pos").drop(columns="_pos")
    df = df.reset_index(drop=True)
    if inject_missing:
        # FR-05: nilai kosong untuk diuji imputasi median (≈3% sel)
        for col in RAW_FEATURES:
            mask = np_rng.random(len(df)) < 0.03
            if mask.any():
                df.loc[mask, col] = np.nan
    df.insert(0, "contact_id", list(contact_ids))
    df = df[["contact_id"] + RAW_FEATURES]
    return df


def generate_engagement(
    sessions_df: pd.DataFrame, seed: int = RANDOM_SEED
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Menghasilkan contact_engagement.csv (kontak sales) dan shadow non-sales (Eksperimen C)."""
    rng = np.random.default_rng(seed + 101)
    contact_intent = (
        sessions_df.groupby("contact_id")["intent_label"].agg(lambda s: s.mode().iat[0])
    )
    sales_contacts = sorted(contact_intent[contact_intent == "sales"].index.tolist())
    non_sales_contacts = sorted(contact_intent[contact_intent != "sales"].index.tolist())

    sales_engagement = _generate_engagement_for_contacts(rng, sales_contacts, PERSONA_SPECS, True)

    # Profil bayangan non-sales: didominasi dormant/outreach untuk simulasi kontaminasi
    non_sales_specs = [
        PersonaSpec(name="nonsales_dormant", weight=0.50, params=PERSONA_SPECS[3].params),
        PersonaSpec(name="nonsales_outreach", weight=0.25, params=PERSONA_SPECS[2].params),
        PersonaSpec(name="nonsales_moderate", weight=0.25, params=PERSONA_SPECS[1].params),
    ]
    shadow = _generate_engagement_for_contacts(rng, non_sales_contacts, non_sales_specs, False)
    return sales_engagement, shadow


def generate_all(
    raw_dir: Path = DATA_RAW_DIR,
    intermediate_dir: Path = DATA_INTERMEDIATE_DIR,
    seed: int = RANDOM_SEED,
) -> Dict[str, Path]:
    raw_dir = Path(raw_dir)
    intermediate_dir = Path(intermediate_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    intermediate_dir.mkdir(parents=True, exist_ok=True)

    sessions_df = generate_sessions(seed=seed)
    ambiguous_df = generate_ambiguous_sessions()
    engagement_df, shadow_df = generate_engagement(sessions_df, seed=seed)
    hard_test_df = generate_hard_test()

    paths = {
        "sessions": raw_dir / "sessions.csv",
        "ambiguous_sessions": raw_dir / "ambiguous_sessions.csv",
        "contact_engagement": raw_dir / "contact_engagement.csv",
        "hard_test": raw_dir / "hard_test.csv",
        "nonsales_shadow": intermediate_dir / "nonsales_engagement_shadow.csv",
    }
    sessions_df.to_csv(paths["sessions"], index=False)
    ambiguous_df.to_csv(paths["ambiguous_sessions"], index=False)
    engagement_df.to_csv(paths["contact_engagement"], index=False)
    hard_test_df.to_csv(paths["hard_test"], index=False)
    shadow_df.to_csv(paths["nonsales_shadow"], index=False)
    return paths


if __name__ == "__main__":
    generated = generate_all()
    for key, path in generated.items():
        print(f"{key:20s} -> {path}")
