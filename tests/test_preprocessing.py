"""Unit test untuk preprocessing teks (FR-02)."""
from __future__ import annotations

from src.preprocessing import normalize_text


def test_case_folding_punctuation_and_whitespace():
    raw = "  Halo   KAKK!!!  Mau  tanya   HARGA...   "
    assert normalize_text(raw) == "halo kak mau tanya harga"


def test_slang_and_abbreviation_mapping():
    assert normalize_text("gk bisa dateng, brp harganya?") == "tidak bisa dateng berapa harga"
    assert normalize_text("mau order gak?") == "mau beli tidak"


def test_domain_term_normalization():
    assert normalize_text("ada LOKER internship PKL?") == "ada lowongan magang magang"
    assert normalize_text("kirim invoice via WA") == "kirim tagihan via whatsapp"


def test_url_email_and_empty_values():
    assert normalize_text("Email saya user@perusahaan.co.id ya") == "email saya email"
    assert normalize_text("Lihat https://contoh.id/promo dong") == "lihat url"
    assert normalize_text("") == ""
    assert normalize_text(None) == ""
