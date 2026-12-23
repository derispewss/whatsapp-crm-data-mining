# Laporan Implementasi

**Grand Design: Implementasi Algoritma K-Means untuk Segmentasi Pelanggan Berdasarkan Aktivitas dan Interaksi pada WhatsApp CRM**

---

## 1. Ringkasan Eksekutif

Proyek ini mengimplementasikan pipeline analitik dua tahap untuk WhatsApp CRM:

1. **Gate 1 — Klasifikasi intent & Ambiguity Gate.** Pesan pertama setiap sesi WhatsApp diklasifikasikan ke salah satu dari empat intent (`sales`, `loker`, `magang`, `general`) menggunakan TF-IDF + Linear SVM terkalibrasi, dibandingkan dengan Multinomial Naive Bayes, Logistic Regression, dan baseline mayoritas. Pesan dengan margin keyakinan rendah atau mengandung frasa multitafsir diarahkan ke antrean review manual CS.
2. **Gate 2 — Segmentasi pelanggan dengan K-Means.** Kontak yang teridentifikasi sebagai sales diringkas menjadi 6 fitur engagement 30 hari, ditransformasi (`log1p → imputasi median → StandardScaler`), lalu dikelompokkan dengan K-Means (`k-means++`, K = 2–7). K dipilih berdasarkan Silhouette Coefficient, dicek dengan Elbow Method dan stabilitas ARI antar-seed, lalu klaster dipetakan ke 4 persona bisnis dan dibandingkan dengan heuristik RFM.

Seluruh KPI Grand Design terpenuhi pada run deterministik (seed 42):

| KPI | Target | Hasil |
|---|---|---|
| Macro F1 — Hard Test | ≥ 0,80 | **0,9749** |
| Recall `sales` — Hard Test | ≥ 0,85 | **1,0000** |
| Silhouette Coefficient — K terpilih | ≥ 0,25 | **0,6188** (K = 4) |
| Rata-rata ARI antar-10 seed | ≥ 0,80 | **1,0000** |

Seluruh data yang dipakai bersifat sintetis. Metrik diposisikan sebagai bukti kelayakan rekayasa (*proof of concept*) dan tidak diklaim merefleksikan performa produksi tanpa kalibrasi lanjutan.

---

## 2. Ruang Lingkup

**In-scope (sesuai Grand Design):**

- Pembuatan 4 dataset sintetis terstruktur: sesi percakapan (3.000), sesi ambigu (80), fitur engagement kontak sales (586), dan hard test tulisan tangan (40).
- Kamus slang bahasa Indonesia (248 entri) dan pipeline preprocessing teks.
- Klasifikasi 4 kelas dengan TF-IDF + Linear SVM dan tiga pembanding.
- Ambiguity Gate (margin + leksikon) dan antrean review manual.
- Segmentasi K-Means dengan `k-means++`, optimasi K 2–7, evaluasi Elbow/Silhouette/ARI, profiling persona, benchmark RFM.
- Eksperimen A (klasifikasi), B (segmentasi), C (propagasi kesalahan end-to-end; modular).
- Dashboard Streamlit dan visualisasi evaluasi.
- Dokumentasi, test otomatis, dan catatan kepatuhan UU PDP.

**Out-of-scope:** penggunaan percakapan WhatsApp riil pelanggan komersial dan prediksi probabilitas closing transaksi.

---

## 3. Arsitektur Sistem

```text
Data Layer       : sessions.csv · ambiguous_sessions.csv · contact_engagement.csv · hard_test.csv
                          │
Preprocessing     : Teks  → lowercase, URL/email token, hapus tanda baca, rapikan spasi, kamus slang
                    Numerik → log1p → SimpleImputer(median) → StandardScaler
                          │
Gate 1 (Intent)   : TF-IDF (1,2) → Linear SVM terkalibrasi (vs NB, LogReg, Majority)
                    → Ambiguity Gate → routing otomatis ATAU antrean review manual CS
                          │
Gate 2 (Segment)  : K-Means k-means++ (K=2..7) → pilih K (Silhouette) → cek elbow & ARI
                    → pemetaan persona (Hungarian matching ke anchor) → profil median & aksi
                          │
Presentation      : Streamlit dashboard · 10 grafik (9 evaluasi + 1 persiapan data) · CSV artefak · metrics.json
```

Modul kode:

| Notebook | Tanggung jawab |
|---|---|
| `notebooks/00_modul_pipeline.ipynb` | Sumber kode inti (pengganti `src/*.py`): konfigurasi, generator data, validasi, preprocessing, model intent, segmentasi, reporting, orkestrasi eksperimen |
| `notebooks/01_data_preparation.ipynb` | Laporan & eksekusi persiapan data: generate dataset, distribusi, kualitas fitur, validasi 34 check, grafik `dataset_overview.png` |
| `notebooks/02_pemrosesan_dan_pemodelan.ipynb` | Demo preprocessing teks, eksekusi `run_all()` (Eksperimen A/B/C), artefak, model, grafik |
| `notebooks/03_evaluasi_dan_laporan.ipynb` | Laporan lengkap hasil eksperimen, KPI, tabel, seluruh grafik, kesimpulan |
| `notebooks/04_validasi_dan_pengujian.ipynb` | Pengujian otomatis (pengganti pytest): 4 unit test preprocessing + 6 test integrasi pipeline |
| `notebooks/dashboard_streamlit.ipynb` | Sumber kode dashboard Streamlit 5 halaman; dieksekusi via `make dashboard` |

---

## 4. Dataset Sintetis

### 4.1 Skema dan Jumlah

| Berkas | Baris | Kolom |
|---|---|---|
| `data/raw/sessions.csv` | 3.000 | `session_id`, `contact_id`, `timestamp_start`, `first_message_text`, `intent_label` |
| `data/raw/ambiguous_sessions.csv` | 80 | `session_id`, `contact_id`, `first_message_text`, `ground_truth_intent` |
| `data/raw/hard_test.csv` | 40 | `sample_id`, `message_text`, `true_intent` |
| `data/raw/contact_engagement.csv` | 586 | `contact_id`, `incoming_msgs`, `outgoing_msgs`, `follow_up_count`, `response_rate`, `active_days`, `days_since_last_interaction` |
| `data/intermediate/nonsales_engagement_shadow.csv` | 874 | `contact_id` + 6 fitur (hanya untuk simulasi kontaminasi Eksperimen C) |

### 4.2 Karakteristik Sesi

- Distribusi kelas persis: `sales` 1.200 (40%), `general` 840 (28%), `loker` 510 (17%), `magang` 450 (15%).
- 1.460 kontak unik; 1–3 sesi per kontak; 586 kontak berlabel `sales`.
- Rentang waktu: Januari–Maret 2026 (`REFERENCE_DATE = 2026-03-31 23:59:59`).
- Pesan dibangun dari template per kelas dengan variasi entitas, informalisasi (singkatan, partikel), dan **template tumpang-tindih** agar batas kelas tidak sepele (mis. `vendor` menawarkan pengadaan vs sales membeli untuk kantor; loker posisi sales vs sales lead).
- **Noise anotasi level kontak**: 14 pasang kontak `sales` ↔ non-`sales` dan 6 pasang antar non-`sales` dengan jumlah sesi sama saling bertukar label. Distribusi kelas tidak berubah; ini menciptakan ketidaksempurnaan label yang realistis dan error propagation terukur pada Eksperimen C.

### 4.3 Sesi Ambigu dan Hard Test

- `ambiguous_sessions.csv`: 20 pesan per kelas yang sengaja berada di persimpangan konteks (lowongan posisi sales/admin, magang di divisi sales, pembelian untuk kantor/perusahaan, vendor/pengadaan).
- `hard_test.csv`: 40 pesan tulisan tangan (10/kelas), independen dari template pelatihan, mencakup bahasa informal, singkatan, dan konteks campuran. Contoh: *"Min, ready kan sepatu ukuran 42? Saya mau beli dua pasang"* (`sales`).

### 4.4 Fitur Engagement

Empat persona dengan sebaran sintetis (standar deviasi diperkecil 0,75× untuk memisahkan struktur klaster secara terkendali):

| Persona | `incoming_msgs` | `outgoing_msgs` | `follow_up_count` | `response_rate` | `active_days` | `days_since_last_interaction` | Proporsi |
|---|---|---|---|---|---|---|---|
| High-Engagement / Fresh Lead | tinggi | tinggi | sedang | tinggi | tinggi | rendah | 27% |
| Moderate-Engagement | sedang | sedang | sedang | sedang | sedang | sedang | 33% |
| High Outreach, Low Response | rendah | tinggi | tinggi | rendah | sedang | sedang | 22% |
| Dormant / Inactive | rendah | rendah | rendah | sangat rendah | rendah | tinggi | 18% |

Nilai dijepit ke rentang valid (`response_rate` 0–1, `active_days` 0–30, `days_since_last_interaction` 0–30) dan ±2–3% sel per kolom fitur diinjeksi NaN untuk menguji imputasi median. Nilai `contact_id` di `contact_engagement.csv` adalah kontak berlabel `sales` pada `sessions.csv`.

### 4.5 Validasi Data (FR-01)

`validate_datasets()` menjalankan **34 check**: keberadaan berkas & kolom, tipe data, `session_id`/`sample_id` unik, `contact_id` valid, timestamp dapat diparsing, distribusi & jumlah kelas, jumlah sesi per kontak (1–3), konsistensi jumlah kontak sales (586), rentang nilai fitur, keberadaan minimal NaN (menguji jalur imputasi), serta integritas relasi antar-berkas. Hasil: **34/34 lulus** (`artifacts/validation_report.json`).

---

## 5. Implementasi per Kebutuhan Fungsional

### FR-02 · Preprocessing Teks

`normalize_text` (di-`lru_cache` untuk kamus):

1. Lowercase (case folding).
2. Ganti URL (`http(s)://…`, `www.…`) menjadi token `url` dan email menjadi `email`.
3. Hapus karakter non-alfanumerik, ubah menjadi spasi, rapikan spasi berlebih.
4. Petakan setiap token melalui `config/slang_dict.json` (248 entri); token dapat dipetakan ke beberapa kata (mis. `order` → `beli`, `loker` → `lowongan`, `internship`/`pkl` → `magang`, `invoice` → `tagihan`, `wa` → `whatsapp`, `gk`/`gak` → `tidak`, `brp` → `berapa`).
5. Buang partikel percakapan (`dong`, `deh`, `sih`, `nih`, `tuh`, `yaa`, `ya`, `kok`, `loh`, `lho`, `kek`).

Fungsi yang sama dipakai sebagai `preprocessor` pada `TfidfVectorizer` dan pada inferensi dashboard, sehingga tidak ada perbedaan preprocessing antara pelatihan dan penerapan.

### FR-03 · Klasifikasi Intent

- **Vektor**: TF-IDF word n-gram (1,2), `min_df=2`, `max_df=0.95`, `sublinear_tf=True`, `token_pattern=r"(?u)\b\w+\b"` → 2.545 fitur.
- **Split 70/15/15 berbasis kontak** (`split_sessions_by_contact`): seluruh sesi milik satu kontak hanya berada di satu himpunan; stratifikasi label kontak dipakai saat split.
  - Train: 1.022 kontak / 2.091 sesi
  - Val: 219 kontak / 456 sesi
  - Test: 219 kontak / 453 sesi
  - Distribusi kelas tiap split mendekati distribusi populasi (sales 39,6% / 41,2% / 40,8%).
- **Model**:
  - Majority Baseline — `DummyClassifier(strategy="most_frequent")`.
  - Multinomial Naive Bayes — `MultinomialNB(alpha=0.5)`.
  - Logistic Regression — `class_weight="balanced"`, `C=5`, `max_iter=3000`.
  - Linear SVM — `CalibratedClassifierCV(LinearSVC(class_weight="balanced", C=1))`, sigmoid, CV 3, agar probabilitas tersedia untuk Ambiguity Gate.
- **Seleksi**: Macro F1 validasi tertinggi; tie-break urutan model. Linear SVM dan Multinomial NB sama-sama mencapai 0,9624; Linear SVM dipilih (urutan evaluasi).

### FR-04 · Ambiguity Gate

Dua sinyal digabung dengan logika **OR**:

1. **Margin keyakinan**: selisih probabilitas top-1 dan top-2 < ambang. Ambang dipilih dengan memaksimalkan Youden's J (TPR − FPR) pada data validasi antara sampel ambigu dan data validasi jelas → **0,60**.
2. **Leksikon multitafsir**: 46 frasa terkurasi (ternormalisasi) yang mencakup konteks ganda loker–sales/admin/marketing, magang–divisi, sales–vendor/kantor, dan general–kerja sama/produk. Dicocokkan pada batas token (bukan substring sembarang).

Keputusan: pesan ditandai `ambiguous` bila salah satu sinyal terpenuhi → rute **Review Manual CS**; selain itu dirutekan otomatis ke unit penerima sesuai intent (sales → tim sales; loker → HR/Admin; magang → HR/Admin; general → operasional umum).

Mengapa leksikon diperlukan: model probabilistik yang sangat yakin (margin tinggi) masih dapat salah menafsirkan pesan ambigu yang mirip template pelatihan; leksikon memberi pengaman berbasis aturan yang dapat diaudit.

### FR-05 · Rekayasa Fitur Numerik

Pipeline scikit-learn (`segmentation_model.joblib` → `numeric_pipe`):

1. `FunctionTransformer` dengan `Log1pTransformer` (mentah non-negatif; `np.log1p`).
2. `SimpleImputer(strategy="median")` — di-fit pada data ter-`log1p`.
3. `StandardScaler`.

Pipeline di-fit sekali pada seluruh 586 kontak sales (Eksperimen B) dan dipakai ulang untuk transformasi anchor persona serta kontak Eksperimen C sehingga ruang fitur konsisten.

### FR-06 · Segmentasi K-Means

- K = 2..7, `KMeans(init="k-means++", n_init=10, random_state=42)`.
- Evaluasi: inertia, Silhouette Coefficient (Euclidean, ruang terstandardisasi), ARI rata-rata/min/std terhadap label model final untuk 10 seed (42–51).
- Elbow: titik dengan jarak tegak lurus maksimum terhadap garis yang menghubungkan titik ujung kurva inertia (K=2 dan K=7) pada sumbu ternormalisasi.
- Pemilihan K: argmax silhouette; elbow dilaporkan sebagai konfirmasi.
- Model final di-fit ulang dengan K terpilih; label klaster dipetakan ke persona melalui `linear_sum_assignment` antara centroid dan anchor persona di ruang terstandardisasi. Karena setiap persona memiliki anchor unik, pemetaan bersifat satu-ke-satu.
- Profil: median fitur mentah per persona, jumlah kontak, proporsi, prioritas P1–P4, rekomendasi aksi, alasan.
- Output: `artifacts/k_evaluation.csv`, `cluster_profiles.csv`, `contact_segments.csv` (berisi segmen K-Means, segmen RFM, prioritas, aksi).

### FR-07 · Reporting & Visualisasi

- `artifacts/metrics.json` — seluruh metrik A/B/C, gate, KPI.
- CSV: `model_comparison.csv`, `intent_predictions_test.csv`, `hard_test_predictions.csv`, `ambiguous_predictions.csv`, `review_queue.csv`, `k_evaluation.csv`, `cluster_profiles.csv`, `contact_segments.csv`, `rfm_contingency.csv`, `experiment_c_contacts.csv`, `experiment_c_share.csv`, `validation_report.json`.
- 10 grafik PNG di `artifacts/figures/` (9 grafik evaluasi + `dataset_overview.png`).
- Model tersimpan: `intent_model.joblib`, `segmentation_model.joblib`.
- Dashboard Streamlit 5 halaman (lihat Bagian 8).

---

## 6. Hasil Eksperimen

### 6.1 Eksperimen A — Klasifikasi Intent

**Perbandingan model**

| Model | Macro F1 Val | Macro F1 Uji | Macro F1 Hard Test | Recall Sales Uji | Recall Sales Hard Test |
|---|---|---|---|---|---|
| Majority Baseline | 0,1460 | 0,1450 | 0,1000 | 0,4084 | 0,2500 |
| Multinomial Naive Bayes | 0,9624 | 0,9545 | 0,9749 | 0,9514 | 1,0000 |
| Logistic Regression | 0,9541 | 0,9503 | 0,9749 | 0,9405 | 1,0000 |
| **Linear SVM (terpilih)** | **0,9624** | **0,9545** | **0,9749** | **0,9514** | **1,0000** |

Catatan: baseline mayoritas memprediksi `sales` untuk semua pesan sehingga recall sales = proporsi sales, tetapi recall kelas lain = 0 dan Macro F1 rendah.

**Linear SVM per kelas**

| Kelas | Uji Precision | Uji Recall | Uji F1 | Hard Test Precision | Hard Test Recall | Hard Test F1 |
|---|---|---|---|---|---|---|
| `sales` | 0,9778 | 0,9514 | 0,9644 | 0,9091 | 1,0000 | 0,9524 |
| `loker` | 0,8608 | 0,8947 | 0,8774 | 1,0000 | 0,9000 | 0,9474 |
| `magang` | 1,0000 | 1,0000 | 1,0000 | 1,0000 | 1,0000 | 1,0000 |
| `general` | 0,9685 | 0,9840 | 0,9762 | 1,0000 | 1,0000 | 1,0000 |

Kesalahan pada hard test: 1 pesan `loker` diprediksi `sales`; tidak ada sales yang salah kelas (sales recall 1,0). Kesalahan pada data uji terkonsentrasi pada batas `loker`–`sales` akibat pesan berleksikon tumpang-tindih dan noise label kontak.

**Ambiguity Gate**

| Metrik | Nilai |
|---|---|
| Ambang margin (Youden's J, validasi) | 0,60 |
| Jumlah frasa leksikon | 46 |
| Sampel ambigu ter-flag | 80/80 (100%) — margin 4, leksikon 80 |
| Split uji: ter-flag / false flag rate | 78/453 (17,2%) |
| Split uji: cakupan routing otomatis | 82,8% |
| Split uji: akurasi setelah gate | 96,53% |
| Split validasi: false flag rate | 19,7% |
| Item antrean review manual | 158 (80 ambigu + 78 sesi uji) |

Interpretasi: seluruh sampel ambigu tertangkap; sekitar 1 dari 6 pesan jelas ikut ditahan untuk verifikasi manual — trade-off yang wajar untuk mencegah salah routing lintas unit, dan tetap menyisakan >80% cakupan otomatis. Model tetap memberi saran prediksi pada antrean review.

### 6.2 Eksperimen B — Segmentasi K-Means

**Optimasi K**

| K | Inertia | Silhouette | ARI rata-rata | ARI min | ARI std |
|---|---|---|---|---|---|
| 2 | 1586,16 | 0,5863 | 1,0000 | 1,0000 | 0,0000 |
| 3 | 855,53 | 0,5436 | 1,0000 | 1,0000 | 0,0000 |
| **4** | **428,31** | **0,6188** | **1,0000** | **1,0000** | **0,0000** |
| 5 | 391,13 | 0,5525 | 0,9840 | 0,9654 | 0,0092 |
| 6 | 362,18 | 0,4528 | 0,9119 | 0,8541 | 0,0512 |
| 7 | 337,87 | 0,4562 | 0,8832 | 0,6794 | 0,0946 |

K = 4 memaksimalkan silhouette sekaligus menjadi titik elbow. Stabilitas ARI pada K = 4 sempurna (1,0) karena struktur empat persona terpisah jelas di ruang terstandardisasi; mulai K = 5, pemecahan klaster alami menurunkan ARI dan silhouette.

**Profil persona (median fitur mentah)**

| Prioritas | Persona | Kontak | Share | in | out | follow-up | resp | aktif | recency |
|---|---|---|---|---|---|---|---|---|---|
| P1 | High-Engagement / Fresh Lead | 161 | 27,5% | 56 | 46 | 6 | 0,869 | 22 | 3 |
| P2 | Moderate-Engagement | 198 | 33,8% | 22 | 20 | 4 | 0,621 | 12 | 9 |
| P3 | High Outreach, Low Response | 125 | 21,3% | 7 | 51 | 11 | 0,175 | 8 | 10 |
| P4 | Dormant / Inactive | 102 | 17,4% | 2 | 4 | 1 | 0,087 | 2 | 25 |

Rekomendasi tindak lanjut:

- **P1 — Follow-up Segera**: hubungi hari ini melalui pesan personal, kirim penawaran/katalog terbaru, arahkan ke langkah closing.
- **P2 — Nurturing Terjadwal**: follow-up tiap 2–3 hari, konten edukasi/promo, tawarkan bundling.
- **P3 — Optimasi Pesan**: kurangi frekuensi broadcast, ganti pendekatan personal, evaluasi hambatan respons.
- **P4 — Reaktivasi Berkala**: kampanye reaktivasi dengan insentif *comeback*; arsipkan bila tetap tidak merespons.

**Benchmark RFM**

Aturan deterministik: Recency (`days_since_last_interaction`: ≤7 tinggi, ≤14 sedang, >14 rendah), Frequency (`outgoing_msgs`: ≥35 tinggi, ≥12 sedang, <12 rendah), Engagement (`response_rate`: ≥0,70 tinggi, ≥0,40 sedang, <0,40 rendah). Pemetaan: R tinggi & E tinggi → Fresh Lead; F tinggi & E rendah → High Outreach; R, F, E rendah → Dormant; lainnya → Moderate.

| Metrik | Nilai |
|---|---|
| Silhouette label RFM (ruang terskala) | 0,5626 |
| ARI K-Means vs RFM | 0,8753 |
| NMI K-Means vs RFM | 0,8642 |
| Jumlah per persona RFM | Fresh 157 · Moderate 218 · High Outreach 119 · Dormant 92 |

K-Means memberikan pemisahan lebih baik (0,6188 vs 0,5626) dan ukuran klaster lebih seimbang; RFM mudah diaudit tetapi kaku pada ambang manual (terlihat dari 10 kontak Dormant yang jatuh ke Moderate, 7 Fresh ke Moderate, 6 High Outreach ke Moderate pada kontingensi).

### 6.3 Eksperimen C — End-to-End

Prosedur: gunakan split uji (219 kontak) → prediksi intent tiap sesi dengan model terpilih → kontak dianggap sales bila minimal satu sesinya diprediksi `sales` → kontak terpilih masuk segmentasi K-Means K = 4 yang sudah di-fit → bandingkan dengan skenario B (ground truth).

| Metrik | Nilai |
|---|---|
| Kontak uji (sales sejati / non-sales sejati) | 219 (88 / 131) |
| Kontak diprediksi sales | 86 |
| False Negative / False Positive | 4 / 2 |
| Kontaminasi (FP / total tersegmentasi) | 2,33% |
| Recall sales level kontak | 95,45% |
| Silhouette B (ground truth) | 0,6188 |
| Silhouette C (end-to-end) | 0,6289 |
| ARI B vs C pada kontak sales sejati | 1,0000 |
| Kecocokan persona B vs C pada kontak sales sejati | 100% |
| Rata-rata pergeseran centroid (L2, ruang scaled B) | 0,1627 |
| Pergeseran centroid per persona | Fresh 0,2185 · Moderate 0,1870 · High Outreach 0,1116 · Dormant 0,1336 |

**Pergeseran proporsi persona B → C**

| Persona | Share B | Share C | Shift |
|---|---|---|---|
| High-Engagement / Fresh Lead | 27,47% | 37,21% | +9,73 pp |
| Moderate-Engagement | 33,79% | 31,40% | −2,39 pp |
| High Outreach, Low Response | 21,33% | 15,12% | −6,21 pp |
| Dormant / Inactive | 17,41% | 16,28% | −1,13 pp |

Interpretasi: karena segmentasi hanya dijalankan pada subset uji yang diprediksi sales (86 kontak), proporsi persona bergeser dibanding populasi penuh — Fresh Lead tampak lebih dominan karena kontak uji non-sales dengan profil engagement rendah tidak masuk. Pergeseran ini adalah efek *selection* dari gate klasifikasi, bukan kesalahan clustering: untuk kontak sales sejati yang sama, label persona B dan C identik (ARI 1,0; agreement 100%). Kontaminasi 2,33% dari 2 false positive tidak cukup mengubah struktur klaster, namun tetap memengaruhi centroid (rata-rata pergeseran 0,16 unit scaled).

**Catatan metodologis**: dua kontak false positive tidak memiliki baris di `contact_engagement.csv` (yang hanya berisi kontak sales sejati). Untuk mengukur sensitivitas kontaminasi, keduanya diberi profil engagement bayangan dari `data/intermediate/nonsales_engagement_shadow.csv`. Ini adalah simulasi eksplisit; pada produksi fitur tersebut berasal dari CRM yang sama. Sesuai Grand Design, Eksperimen C modular dan dapat dipangkas tanpa memengaruhi A/B.

---

## 7. Pengujian

`make test` menjalankan `notebooks/04_validasi_dan_pengujian.ipynb` (pengganti pytest) yang berisi 10 kelompok assertion:

- **4 unit test preprocessing teks**: case folding, tanda baca, spasi; pemetaan slang/abreviasi; normalisasi istilah domain (loker, magang, invoice, WA); URL/email dan input kosong/`None`.
- **6 test integrasi pipeline**: kontrak & validasi dataset; KPI dan pemilihan K (K = 4, elbow = 4); bundle & inferensi model (termasuk contoh ambigu masuk review manual); bundle segmentasi, 4 persona unik, jumlah & proporsi kontak; pipeline numerik dan label RFM; keberadaan seluruh artefak & 10 grafik serta flag rate gate ≥ 80%.

Selain itu, dashboard diverifikasi dengan `streamlit.testing.v1.AppTest`: seluruh 5 halaman dirender tanpa exception, termasuk interaksi input teks ambigu yang memunculkan peringatan review manual.

---

## 8. Dashboard Streamlit

Jalankan: `make dashboard` (root proyek). Target ini mengekstrak sel kode `notebooks/dashboard_streamlit.ipynb` ke skrip sementara lalu menjalankan Streamlit. Dashboard memuat artefak via cache (`joblib`, JSON, CSV) dan menampilkan pesan panduan bila artefak belum ada.

| Halaman | Fitur utama |
|---|---|
| 🏠 Ringkasan | 4 kartu KPI dengan status lulus, diagram alur 4 lapis, tabel distribusi kelas, ringkasan validasi, kartu 4 persona + aksi, tabel kesesuaian FR |
| 💬 Klasifikasi Intent | Input pesan bebas / 6 contoh cepat; output prediksi, confidence, margin, distribusi probabilitas, status gate + alasan, rute, teks ternormalisasi; ringkasan metrik gate |
| 👥 Segmentasi Pelanggan | Kartu persona & aksi, tabel profil median, heatmap, PCA, grafik & tabel optimasi K/ARI, daftar kontak dengan filter segmen, pencarian `contact_id`, unduh CSV |
| 🚩 Antrean Review Manual | Metrik gate, tabel 158 item dengan filter sumber/prediksi/pencarian, unduh CSV, grafik distribusi alasan gate |
| 📊 Evaluasi & Eksperimen | Tab A: tabel perbandingan model, grafik, confusion matrix uji & hard test, tabel 40 prediksi hard test, metrik per kelas; Tab B: KPI silhouette, perbandingan RFM, kontingensi; Tab C: metrik FN/FP/kontaminasi/shift, grafik pergeseran share, tabel kontak tersegmentasi |

Tersedia pula halaman **Panduan Penggunaan untuk Praktik Presentasi** sebagai route khusus `http://localhost:8501/?page=panduan` (tombol “📖 Panduan Presentasi” di sidebar), sengaja tidak dimasukkan ke daftar navigasi utama. Isinya: persiapan sebelum tampil, alokasi waktu 10 menit, skenario demo per halaman beserta contoh pesan teruji, bank pertanyaan penguji, solusi kendala saat demo, dan checklist gladi bersih. Versi dokumen: `docs/PANDUAN_PRESENTASI.md`.

---

## 9. Kepatuhan Privasi (UU PDP) & Tata Kelola Data

- **Minimisasi data**: hanya `contact_id` pseudonim, 6 fitur agregat 30 hari, dan teks pesan pertama yang diperlukan untuk klasifikasi. Tidak ada nomor telepon, nama, atau data direktori.
- **Data sintetis**: tidak ada data pribadi riil yang diproses dalam proyek ini.
- **Rancangan migrasi produksi**:
  1. Pseudonimisasi/hashing nomor telepon dan nama sebelum masuk penyimpanan analitik.
  2. Enkripsi at-rest/in-transit, kontrol akses berbasis peran (CS hanya melihat antrean review; analis hanya melihat agregat).
  3. Kebijakan retensi: teks mentah untuk inferensi diproses *near real-time* dan tidak disimpan jangka panjang; yang disimpan adalah label dan fitur agregat.
  4. Catat dasar hukum pemrosesan dan hak subjek data (akses, koreksi, penghapusan) sesuai UU No. 27/2022.
  5. Audit akses ke antrean review karena berisi teks pesan.
- **Tanpa perubahan logika model**: pipeline hanya membutuhkan `contact_id` pseudonim + kolom skema yang sama, sehingga migrasi tidak memerlukan perombakan arsitektur.

---

## 10. Batasan dan Rekomendasi

**Batasan**

1. Data sintetis berbasis template; metrik klasifikasi (macro F1 ~0,95–0,97) lebih tinggi dari yang biasanya dicapai pada data produksi. Evaluasi ulang pada data riil diperlukan.
2. Leksikon 46 frasa ambigu dikurasi terhadap data sintetis; cakupan pada bahasa produksi perlu diperluas secara berkala (mis. berbasis kesalahan yang ditemukan di antrean review).
3. Ambang margin 0,60 jenuh pada batas atas pencarian; margin model terkalibrasi sangat yakin pada data sintetis sehingga gate praktis banyak bergantung pada leksikon.
4. K-Means mengelompokkan pola engagement, bukan memprediksi konversi/penjualan.
5. Profil bayangan non-sales di Eksperimen C adalah simulasi, bukan data riil.
6. Persona ditentukan dari pencocokan anchor; penamaan perlu ditinjau bila distribusi data bergeser signifikan.

**Rekomendasi lanjutan**

- Validasi pada sampel data riil yang telah dianonimkan; kalibrasi ulang ambang margin dan probabilitas.
- Bangun loop umpan balik dari antrean review manual untuk menambah data berlabel dan memperluas leksikon.
- Tambahkan pemantauan pergeseran distribusi fitur (drift) dan evaluasi berkala persona.
- Kembangkan crita routing ke antrean CS (mis. WhatsApp Business API/CRM webhook) dengan audit log.
- Bila volume data bertambah, uji ulang K dan stabilitas; pertimbangkan HDBSCAN atau GMM sebagai pembanding.

---

## 11. Cara Reproduksi

Prasyarat: Miniconda/conda tersedia di `PATH`. Proyek memakai conda environment `whatsapp-crm-dm` (Python 3.11, `conda-forge`); tidak menggunakan `.venv`.

```bash
make            # satu perintah: setup conda env → pipeline notebook → test → dashboard
```

Atau target terpisah:

```bash
make setup      # buat conda env + pasang requirements.txt bila belum ada
make pipeline   # execute notebook 00 → 01 → 02 → 03: data → eksperimen → laporan
make test       # notebook 04: 10 kelompok test otomatis
make dashboard  # ekstrak & jalankan dashboard Streamlit dari notebook
```

Nama environment dapat diganti dengan `make CONDA_ENV=nama_lain`. Semua seed tetap (`RANDOM_SEED = 42`; seed ARI 42–51), sehingga hasil deterministik. Eksekusi notebook pipeline (nbconvert) berhenti dengan exit code non-zero bila ada sel/assertion yang gagal.
