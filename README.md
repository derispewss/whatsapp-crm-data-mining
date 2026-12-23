# WhatsApp CRM DM — Klasifikasi Intent & Segmentasi Pelanggan dengan K-Means

Implementasi lengkap **Grand Design: Implementasi Algoritma K-Means untuk Segmentasi Pelanggan Berdasarkan Aktivitas dan Interaksi pada WhatsApp CRM**.

Proyek ini membangun pipeline dua tahap:

1. **Klasifikasi intent pesan masuk WhatsApp** (4 kelas: `sales`, `loker`, `magang`, `general`) menggunakan TF-IDF + Linear SVM yang dibandingkan dengan Multinomial Naive Bayes, Logistic Regression, dan baseline mayoritas, dilengkapi **Ambiguity Gate** untuk antrean review manual CS.
2. **Segmentasi kontak sales** menggunakan **K-Means (k-means++)** pada 6 fitur engagement 30 hari (`log1p → imputasi median → StandardScaler`), dengan optimasi K = 2 s.d. 7 (elbow + silhouette + stabilitas ARI), pemetaan 4 persona bisnis, benchmark heuristik RFM, dan **Eksperimen C** (evaluasi propagasi kesalahan end-to-end).

Seluruh kode pipeline, proses, pemodelan, laporan, dan pengujian kini disimpan sebagai **Jupyter Notebook (`.ipynb`)** — tidak ada file Python terpisah di repositori. Seluruh data yang digunakan adalah **dataset sintetis** yang skemanya kompatibel dengan entitas WhatsApp CRM riil. Hasil metrik diposisikan sebagai uji kelayakan rekayasa perangkat lunak (*proof of concept*), bukan klaim performa pada data produksi.

---

## Ringkasan KPI (run deterministik, seed 42)

| KPI | Target | Hasil | Status |
|---|---|---|---|
| Macro F1 — Hard Test (40 pesan tulisan tangan) | ≥ 0,80 | **0,9749** | LULUS |
| Recall kelas `sales` — Hard Test | ≥ 0,85 | **1,0000** | LULUS |
| Silhouette Coefficient — K terpilih (K = 4) | ≥ 0,25 | **0,6188** | LULUS |
| Rata-rata ARI antar-10 seed — K terpilih | ≥ 0,80 | **1,0000** (min 1,0000) | LULUS |

Ringkasan lain:

- Validasi dataset: **34/34 check lulus** (skema, tipe data, integritas relasi, proporsi kelas, range nilai).
- Split berbasis `contact_id` (70/15/15): 1.022 / 219 / 219 kontak; 2.091 / 456 / 453 sesi — tidak ada kebocoran kontak antar-split.
- Elbow Method juga menunjuk **K = 4**, sepakat dengan K pemaksimum silhouette.
- Ambiguity Gate: **80/80** (100%) sampel ambigu ter-flag; *false flag rate* pada data uji 17,2%; cakupan routing otomatis 82,8%.
- Eksperimen C (219 kontak uji): 86 kontak diprediksi sales (sebenarnya 88), **FN = 4**, **FP = 2**, tingkat kontaminasi **2,33%**, recall sales level kontak **95,45%**, ARI B vs C pada kontak sales sejati **1,0000**.

> Angka di atas berasal dari `artifacts/metrics.json` hasil eksekusi notebook pipeline (`make pipeline`). Karena semua seed tetap, hasil bersifat deterministik.

---

## Struktur Proyek

```text
whatsapp-crm-dm/
├── notebooks/
│   ├── 00_modul_pipeline.ipynb        # Modul inti: konfigurasi, generator data, validasi,
│   │                                  # preprocessing, model intent, K-Means, eksperimen, reporting
│   ├── 01_data_preparation.ipynb      # Laporan & eksekusi persiapan data + validasi 34 check
│   ├── 02_pemrosesan_dan_pemodelan.ipynb  # Proses preprocessing, Eksperimen A/B/C, artefak
│   ├── 03_evaluasi_dan_laporan.ipynb  # Laporan lengkap hasil eksperimen + seluruh grafik
│   ├── 04_validasi_dan_pengujian.ipynb # Pengujian otomatis (pengganti pytest)
│   └── dashboard_streamlit.ipynb      # Sumber kode dashboard Streamlit 5 halaman
├── config/
│   └── slang_dict.json                # Kamus slang/abreviasi Indonesia (248 entri)
├── data/
│   ├── raw/                           # 4 dataset sintetis utama (dibuat notebook 01)
│   │   ├── sessions.csv               # 3.000 sesi percakapan
│   │   ├── ambiguous_sessions.csv     # 80 sesi ambigu
│   │   ├── contact_engagement.csv     # 586 kontak sales × 6 fitur
│   │   └── hard_test.csv              # 40 pesan tulisan tangan (independen)
│   └── intermediate/
│       └── nonsales_engagement_shadow.csv  # Profil bayangan non-sales (khusus simulasi Eksperimen C)
├── artifacts/                         # Model .joblib, metrics.json, CSV evaluasi, review queue
│   └── figures/                       # 10 grafik PNG (termasuk dataset_overview.png)
├── docs/
│   ├── Grand Design - Implementasi K-Means untuk Segmentasi Pelanggan WhatsApp CRM.pdf
│   └── LAPORAN_IMPLEMENTASI.md        # Laporan implementasi rinci
├── Makefile                           # `make` = setup conda env → pipeline notebook → test → dashboard
├── requirements.txt
└── .streamlit/config.toml             # Tema dashboard
```

---

## Cara Menjalankan

### 1. Satu perintah untuk semuanya

Prasyarat: **Miniconda/conda** tersedia di `PATH`. Tidak perlu `.venv`; proyek memakai conda environment bernama `whatsapp-crm-dm` (Python 3.11, channel `conda-forge`).

```bash
make
```

Target default `all` menjalankan berurutan:

1. `setup` — membuat conda env `whatsapp-crm-dm` bila belum ada, lalu memasang `requirements.txt` bila dependensi belum lengkap.
2. `pipeline` — mengeksekusi notebook `00 → 01 → 02 → 03`: generate ulang dataset → validasi → Eksperimen A/B/C → artefak & grafik.
3. `test` — mengeksekusi notebook pengujian `04_validasi_dan_pengujian.ipynb` (semua assertion harus lulus).
4. `dashboard` — menjalankan dashboard Streamlit di foreground (buka `http://localhost:8501`).

Nama environment dapat diganti: `make CONDA_ENV=nama_lain`.

### 2. Target Make terpisah

```bash
make setup       # siapkan conda env + dependensi saja
make pipeline    # execute notebook 00 → 01 → 02 → 03 (data → eksperimen → laporan)
make test        # execute notebook 04 (validasi & pengujian)
make dashboard   # ekstrak sel kode dashboard_streamlit.ipynb lalu jalankan Streamlit
```

Pipeline notebook akan berhenti dengan exit code non-zero apabila ada sel yang gagal (termasuk validasi data atau KPI).

### 3. Menjalankan notebook langsung

```bash
conda run -n whatsapp-crm-dm python -m nbconvert --to notebook --execute --inplace notebooks/01_data_preparation.ipynb
conda run -n whatsapp-crm-dm python -m nbconvert --to notebook --execute --inplace notebooks/02_pemrosesan_dan_pemodelan.ipynb
conda run -n whatsapp-crm-dm python -m nbconvert --to notebook --execute --inplace notebooks/03_evaluasi_dan_laporan.ipynb
```

Atau buka `notebooks/01_data_preparation.ipynb` s.d. `03_evaluasi_dan_laporan.ipynb` di Jupyter dan jalankan **Restart & Run All** secara berurutan. Notebook `00_modul_pipeline.ipynb` adalah sumber modul inti yang dimuat otomatis oleh notebook lain dan oleh dashboard.

### 4. Halaman dashboard Streamlit

Dashboard terdiri dari 5 halaman:

| Halaman | Isi |
|---|---|
| 🏠 **Ringkasan** | Status KPI, alur sistem, karakteristik dataset, persona & rekomendasi aksi, kesesuaian FR |
| 💬 **Klasifikasi Intent** | Inferensi teks langsung (contoh pesan + input bebas): prediksi, confidence, margin, probabilitas kelas, alasan gate, rute tindakan, teks hasil preprocessing |
| 👥 **Segmentasi Pelanggan** | Profil median & aksi per persona, heatmap, proyeksi PCA, optimasi K (elbow/silhouette/ARI), daftar kontak dengan filter segmen/pencarian + unduh CSV |
| 🚩 **Antrean Review Manual** | Review queue gabungan (sampel ambigu + sesi uji ter-flag) dengan filter sumber/prediksi/pencarian, distribusi alasan gate, unduh CSV |
| 📊 **Evaluasi & Eksperimen** | A: perbandingan model, confusion matrix, hard test + metrik per kelas; B: K-Means vs RFM; C: error propagation, pergeseran proporsi & centroid, tabel kontak |

Dashboard membaca artefak dari `artifacts/`; jika belum lengkap akan menampilkan instruksi menjalankan `make pipeline`.

### 5. Jalankan pengujian

```bash
make test
```

Notebook `notebooks/04_validasi_dan_pengujian.ipynb` menjalankan **10 kelompok test**: 4 unit test preprocessing teks (normalisasi, slang, istilah domain, URL/email/input kosong) dan 6 test integrasi (kontrak & validasi dataset, KPI & pemilihan K, bundle & inferensi model intent + contoh ambigu, bundle segmentasi & profil persona, pipeline numerik & label RFM, keberadaan seluruh artefak & grafik serta flag rate gate).

---

## Dataset Sintetis

| Dataset | Baris | Kolom | Keterangan |
|---|---|---|---|
| `data/raw/sessions.csv` | 3.000 | `session_id`, `contact_id`, `timestamp_start`, `first_message_text`, `intent_label` | Distribusi persis: `sales` 1.200 (40%), `general` 840 (28%), `loker` 510 (17%), `magang` 450 (15%); 1.460 kontak unik, 1–3 sesi per kontak; 586 kontak dengan label `sales` |
| `data/raw/ambiguous_sessions.csv` | 80 | `session_id`, `contact_id`, `first_message_text`, `ground_truth_intent` | 20 pesan per kelas berkonteks ganda (mis. lowongan posisi sales, magang di divisi sales, vendor pengadaan kantor) |
| `data/raw/contact_engagement.csv` | 586 | `contact_id` + 6 fitur engagement | Fitur: `incoming_msgs`, `outgoing_msgs`, `follow_up_count`, `response_rate`, `active_days`, `days_since_last_interaction`; ±2–3% NaN per kolom untuk menguji imputasi median |
| `data/raw/hard_test.csv` | 40 | `sample_id`, `message_text`, `true_intent` | 10 pesan tulisan tangan per kelas, independen dari template pelatihan, bahasa informal dan bertingkat kesulitan |
| `data/intermediate/nonsales_engagement_shadow.csv` | 874 | `contact_id` + 6 fitur | Profil engagement kontak non-sales hipotetis; **hanya** dipakai untuk mensimulasikan kontaminasi klaster oleh false positive pada Eksperimen C |

Catatan desain sintesis:

- Pesan dibangun dari template per intent, variasi entitas (produk, kota, jurusan, kuantitas), informalisasi (singkatan & partikel), serta **template tumpang-tindih** agar batas antar-kelas tidak sepele.
- **Noise anotasi level kontak**: 14 pasang kontak `sales` ↔ non-`sales` dan 6 pasang antar non-`sales` dengan jumlah sesi sama bertukar label, tanpa mengubah distribusi kelas. Ini mensimulasikan ketidaksempurnaan anotasi dan membuat error propagation di Eksperimen C realistis.
- `contact_engagement.csv` hanya memuat kontak dengan label `sales` (586 dari 1.460 kontak).

Skema dataset dirancang agar dapat dipetakan langsung ke entitas CRM riil (`contacts`, `sessions/messages`, `engagement_daily`) tanpa merombak logika pipeline.

---

## Metodologi & Hasil Eksperimen

### Persiapan Data (FR-01)

- Generate deterministik 4 dataset utama + profil bayangan non-sales dengan seed 42.
- Validasi **34/34 check lulus**: keberadaan berkas & kolom, tipe data, keunikan `session_id`/`sample_id`, validitas `contact_id`, parsing timestamp, distribusi & jumlah kelas, jumlah sesi per kontak (1–3), konsistensi 586 kontak sales, rentang nilai fitur, keberadaan NaN untuk imputasi, serta integritas relasi antar-berkas.
- Laporan validasi tersimpan di `artifacts/validation_report.json`; ringkasan eksekusi ada di `notebooks/01_data_preparation.ipynb`.

![Grafik persiapan data: distribusi kelas intent dan nilai hilang fitur engagement](artifacts/figures/dataset_overview.png)

### FR-02 · Preprocessing Teks

`normalize_text` melakukan: case folding → penggantian URL/email menjadi token `url`/`email` → penghapusan karakter non-alfanumerik → perapian spasi → pemetaan token melalui `config/slang_dict.json` (248 entri, termasuk `gk` → `tidak`, `brp` → `berapa`, `loker` → `lowongan`, `internship`/`pkl` → `magang`, `invoice` → `tagihan`, `wa` → `whatsapp`) serta pembuangan partikel percakapan (`dong`, `deh`, `sih`, `ya`, `kok`, dll.).

### Eksperimen A · Klasifikasi Intent + Ambiguity Gate (FR-03, FR-04)

- **Vektor fitur**: TF-IDF word n-gram (1,2), `min_df=2`, `max_df=0.95`, `sublinear_tf=True` → **2.545 fitur**.
- **Split**: 70/15/15 **berbasis `contact_id`** agar seluruh sesi milik satu kontak hanya masuk satu himpunan.
- **Model**: Majority Baseline, Multinomial Naive Bayes (`alpha=0.5`), Logistic Regression (`class_weight="balanced"`, `C=5`), Linear SVM (`class_weight="balanced"`, `C=1`, kalibrasi sigmoid 3-fold agar menghasilkan probabilitas). Model terbaik dipilih berdasarkan Macro F1 validasi (tie-break: urutan model; Linear SVM terpilih).

| Model | Macro F1 Val | Macro F1 Uji | Macro F1 Hard Test | Recall Sales Uji | Recall Sales Hard Test |
|---|---|---|---|---|---|
| Majority Baseline | 0,1460 | 0,1450 | 0,1000 | 0,4084* | 0,2500* |
| Multinomial Naive Bayes | 0,9624 | 0,9545 | 0,9749 | 0,9514 | 1,0000 |
| Logistic Regression | 0,9541 | 0,9503 | 0,9749 | 0,9405 | 1,0000 |
| **Linear SVM (terpilih)** | **0,9624** | **0,9545** | **0,9749** | **0,9514** | **1,0000** |

\* Baseline mayoritas selalu memprediksi `sales`, sehingga recall sales tinggi tetapi recall kelas lain nol.

Metrik per kelas Linear SVM:

| Kelas | Uji: Precision / Recall / F1 | Hard Test: Precision / Recall / F1 |
|---|---|---|
| `sales` | 0,9778 / 0,9514 / 0,9644 | 0,9091 / 1,0000 / 0,9524 |
| `loker` | 0,8608 / 0,8947 / 0,8774 | 1,0000 / 0,9000 / 0,9474 |
| `magang` | 1,0000 / 1,0000 / 1,0000 | 1,0000 / 1,0000 / 1,0000 |
| `general` | 0,9685 / 0,9840 / 0,9762 | 1,0000 / 1,0000 / 1,0000 |

Pada hard test, satu-satunya kesalahan adalah 1 pesan `loker` yang diprediksi `sales` (sales precision turun ke 10/11). Tidak ada pesan sales yang lolos ke kelas lain.

**Ambiguity Gate**:

- Ambang margin (top-1 vs top-2) dipilih dari data validasi dengan Youden's J → **0,60** (margin-only menandai 5% data ambigu dan 1,5% data jelas).
- Gate menandai pesan bila `margin < 0,60` **ATAU** mengandung salah satu dari **46 frasa multitafsir terkurasi** (mis. `penawaran harga`, `pengadaan barang`, `vendor baru`, `posisi sales`, `posisi admin`, `magang di bagian sales`, `surat balasan magang`, `akun crm`, `program magang batch`).
- Hasil: 80/80 sampel ambigu ter-flag (flag rate 100%); pada split uji 78/453 ter-flag (**false flag rate 17,2%**, cakupan routing otomatis 82,8%); pada split validasi 91/456 (19,7%). Akurasi model pada data uji setelah gate 96,53%.
- **Antrean review manual**: 158 item (`ambiguous_sessions` 80 + sesi uji ter-flag 78) tersimpan di `artifacts/review_queue.csv`, lengkap dengan saran prediksi model, confidence, margin, dan alasan gate.

> Catatan desain: 46 frasa leksikon dipilih secara greedy-cover agar seluruh 80 sampel ambigu tertangkap, lalu dicek terhadap data uji untuk menjaga false flag rate tetap wajar. Pesan yang ditandai tetap menerima saran prediksi model, tetapi keputusan akhir berada pada CS.

**Grafik Eksperimen A:**

![Perbandingan Macro F1 dan Recall Sales antar model klasifikasi intent](artifacts/figures/intent_model_comparison.png)

![Confusion matrix model Linear SVM pada test split](artifacts/figures/intent_confusion_matrix_test.png)

![Confusion matrix model Linear SVM pada hard test](artifacts/figures/intent_confusion_matrix_hard_test.png)

### Eksperimen B · Segmentasi K-Means (FR-05, FR-06)

- **Pipeline numerik** (di-fit pada seluruh 586 kontak sales): `log1p` (mentah non-negatif) → `SimpleImputer(strategy="median")` → `StandardScaler`.
- **Optimasi K** (2–7, `k-means++`, `n_init=10`, `random_state=42`):

| K | Inertia | Silhouette | ARI rata-rata (10 seed) | ARI minimum |
|---|---|---|---|---|
| 2 | 1586,16 | 0,5863 | 1,0000 | 1,0000 |
| 3 | 855,53 | 0,5436 | 1,0000 | 1,0000 |
| **4** | **428,31** | **0,6188** | **1,0000** | **1,0000** |
| 5 | 391,13 | 0,5525 | 0,9840 | 0,9654 |
| 6 | 362,18 | 0,4528 | 0,9119 | 0,8541 |
| 7 | 337,87 | 0,4562 | 0,8832 | 0,6794 |

- **K = 4 dipilih** karena silhouette tertinggi (K = 2 hanya 0,5863); Elbow (jarak tegak lurus maksimum terhadap garis ujung, K = 4) juga sepakat. ARI stability dihitung dengan `KMeans(random_state=seed)` untuk seed 42–51 pada K yang sama terhadap label model final.
- **Pemetaan persona**: centroid di ruang terstandardisasi dicocokkan ke 4 anchor persona dengan *Hungarian assignment* (`scipy.optimize.linear_sum_assignment`), menghasilkan 1 persona unik per klaster.

| Prioritas | Persona | Kontak | Share | Median fitur (in/out/fu/resp/aktif/recency) | Rekomendasi aksi |
|---|---|---|---|---|---|
| P1 | High-Engagement / Fresh Lead | 161 | 27,5% | 56 / 46 / 6 / 0,869 / 22 / 3 | Hubungi hari ini dengan pesan personal, kirim penawaran/katalog terbaru, arahkan ke closing |
| P2 | Moderate-Engagement | 198 | 33,8% | 22 / 20 / 4 / 0,621 / 12 / 9 | Follow-up tiap 2–3 hari, konten edukasi/promo, tawarkan bundling |
| P3 | High Outreach, Low Response | 125 | 21,3% | 7 / 51 / 11 / 0,175 / 8 / 10 | Kurangi frekuensi broadcast, ganti pendekatan personal, evaluasi hambatan respons |
| P4 | Dormant / Inactive | 102 | 17,4% | 2 / 4 / 1 / 0,087 / 2 / 25 | Kampanye reaktivasi berkala dengan insentif *comeback*; arsipkan bila tetap pasif |

**Benchmark heuristik RFM** (Recency: `days_since_last_interaction`; Frequency: `outgoing_msgs`; Engagement: `response_rate`, dengan ambang manual):

- Silhouette label RFM pada ruang fitur terskala: **0,5626** (di bawah K-Means 0,6188).
- ARI K-Means vs RFM: **0,8753**; NMI: **0,8642**.
- Kontingensi menunjukkan kesepakatan tinggi dengan ketidaksesuaian utama di batas P1/P2 dan P2/P3/P4 (lihat `artifacts/rfm_contingency.csv`).

**Grafik Eksperimen B:**

![Elbow Method dan Silhouette Coefficient untuk K = 2 sampai 7](artifacts/figures/elbow_silhouette.png)

![Stabilitas ARI antar 10 seed untuk K = 2 sampai 7](artifacts/figures/ari_stability.png)

![Proyeksi PCA 2D klaster K-Means K = 4](artifacts/figures/cluster_pca.png)

![Heatmap median fitur engagement per persona](artifacts/figures/cluster_profile_heatmap.png)

![Kontingensi K-Means vs heuristik RFM](artifacts/figures/rfm_comparison.png)

### Eksperimen C · Evaluasi End-to-End (Modular)

Alur: model intent → agregasi prediksi level kontak (kontak dianggap sales bila salah satu sesinya diprediksi `sales`) → kontak terpilih masuk ke segmentasi K-Means K = 4 yang telah di-fit.

| Metrik | Nilai |
|---|---|
| Kontak uji / sales sejati / non-sales sejati | 219 / 88 / 131 |
| Kontak diprediksi sales (masuk segmentasi) | 86 |
| False Negative / False Positive | 4 / 2 |
| Tingkat kontaminasi (FP / total tersegmentasi) | 2,33% |
| Recall sales level kontak | 95,45% |
| Silhouette B (ground truth) vs C (end-to-end) | 0,6188 vs 0,6289 |
| ARI B vs C pada kontak sales sejati | 1,0000 |
| Kecocokan persona B vs C | 100% |
| Rata-rata pergeseran centroid (L2, ruang scaled B) | 0,1627 |

Pergeseran proporsi persona B → C (poin persentase): Fresh Lead **+9,73 pp**, Moderate **−2,39 pp**, High Outreach **−6,21 pp**, Dormant **−1,13 pp**.

Kontak false positive (non-sales yang lolos sebagai sales) memakai profil engagement bayangan dari `data/intermediate/nonsales_engagement_shadow.csv` **semata-mata** untuk mengukur sensitivitas kontaminasi klaster; kontak tersebut tetap ditandai di `artifacts/experiment_c_contacts.csv` (`feature_source`). Sesuai Grand Design, Eksperimen C adalah komponen modular pertama yang dapat dipangkas tanpa memengaruhi Eksperimen A/B.

![Pergeseran proporsi persona B ke C akibat seleksi gate klasifikasi](artifacts/figures/experiment_c_shift.png)

---

## Pemetaan Kebutuhan Fungsional

| Kode | Kebutuhan | Implementasi (notebook) | Bukti / Artefak |
|---|---|---|---|
| FR-01 | Ingesti & Validasi Data | `notebooks/00_modul_pipeline.ipynb` (validasi) dijalankan di `notebooks/01_data_preparation.ipynb` — 34 check skema, tipe, relasi, range, proporsi | `artifacts/validation_report.json` (34/34 lulus), `artifacts/figures/dataset_overview.png` |
| FR-02 | Text Preprocessing | `notebooks/00_modul_pipeline.ipynb` (preprocessing) + `config/slang_dict.json` (248 entri), didemonstrasikan di `notebooks/02_pemrosesan_dan_pemodelan.ipynb` | `notebooks/04_validasi_dan_pengujian.ipynb` (4 unit test), kolom `normalized_text` pada prediksi |
| FR-03 | Klasifikasi Intent | `notebooks/00_modul_pipeline.ipynb` (intent model) dijalankan di `notebooks/02_pemrosesan_dan_pemodelan.ipynb` — TF-IDF + 4 model, split by contact | `artifacts/model_comparison.csv`, `intent_predictions_test.csv`, `hard_test_predictions.csv` |
| FR-04 | Ambiguity Gate | `notebooks/00_modul_pipeline.ipynb` (gate) dijalankan di `notebooks/02_pemrosesan_dan_pemodelan.ipynb` — threshold Youden's J + 46 frasa leksikon | `artifacts/ambiguous_predictions.csv`, `review_queue.csv` |
| FR-05 | Rekayasa Fitur Numerik | `notebooks/00_modul_pipeline.ipynb` (preprocessing numerik) — log1p → median → StandardScaler | `segmentation_model.joblib` (`numeric_pipe`) |
| FR-06 | Segmentasi K-Means | `notebooks/00_modul_pipeline.ipynb` (segmentation) dijalankan di `notebooks/02_pemrosesan_dan_pemodelan.ipynb` — K 2–7, k-means++, elbow, silhouette, ARI, persona | `artifacts/k_evaluation.csv`, `cluster_profiles.csv`, `contact_segments.csv` |
| FR-07 | Reporting & Visualisasi | `notebooks/00_modul_pipeline.ipynb` (reporting) + `notebooks/03_evaluasi_dan_laporan.ipynb` + `notebooks/dashboard_streamlit.ipynb` | 10 grafik di `artifacts/figures/`, laporan notebook 03, dashboard 5 halaman |

Laporan lengkap hasil eksperimen beserta seluruh grafik tersedia dalam bentuk notebook di [`notebooks/03_evaluasi_dan_laporan.ipynb`](notebooks/03_evaluasi_dan_laporan.ipynb), mencakup data preparation (`01`), proses dan pemodelan (`02`), serta evaluasi dan kesimpulan (`03`).

---

## Privasi Data & Kepatuhan UU PDP

Sesuai UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi (UU PDP) dan prinsip **minimisasi data**:

- Seluruh data proyek adalah **sintetis**; tidak ada nomor telepon, nama asli, atau percakapan WhatsApp riil yang diproses.
- Identitas kontak direpresentasikan oleh pseudonim (`C00001`, `AMB0001`) tanpa atribut direktori.
- Fitur yang disimpan hanya **agregat engagement 30 hari** dan label intent; isi pesan mentah tidak perlu disimpan jangka panjang untuk segmentasi.
- Untuk migrasi ke data produksi: lakukan anonimisasi/pseudonimisasi nomor telepon dan nama, batasi akses berbasis peran, terapkan retensi, dan catat dasar hukum pemrosesan. Logika pemodelan tidak perlu diubah karena antarmuka data berupa `contact_id` pseudonim + kolom agregat.

## Batasan & Catatan Arsitektural

- Data sintetis berbasis template sehingga metrik (terutama klasifikasi) cenderung lebih tinggi daripada data produksi; kalibrasi ulang diperlukan pada data riil.
- Ambiguity Gate bergantung pada leksikon terkurasi; frasa baru di luar daftar hanya tertangkap oleh ambang margin. Kurasi berkala atau perluasan berbasis model diperlukan.
- K-Means mengelompokkan pola engagement, **bukan** memprediksi probabilitas closing/konversi.
- Profil bayangan non-sales pada Eksperimen C adalah simulasi; pada produksi, fitur engagement non-sales harus berasal dari sistem CRM yang sama.
- Persona ditentukan dengan pencocokan centroid ke anchor persona; bila distribusi data bergeser drastis, penamaan persona perlu ditinjau ulang.
- Notebook `00_modul_pipeline.ipynb` adalah sumber kode utama; jangan mengubah urutan sel di dalamnya karena dimuat berurutan oleh notebook lain dan dashboard.
- Streamlit membutuhkan skrip Python saat runtime; `notebooks/dashboard_streamlit.ipynb` tetap menjadi sumber kode di repositori, dan `make dashboard` mengekstrak sel kodenya ke berkas sementara untuk dijalankan (tidak ada file `.py` yang disimpan di repositori).

## Tim & Referensi

- Grand Design: *Implementasi Algoritma K-Means untuk Segmentasi Pelanggan Berdasarkan Aktivitas dan Interaksi pada WhatsApp CRM* (PDF di `docs/`).
- Laporan implementasi rinci: [`docs/LAPORAN_IMPLEMENTASI.md`](docs/LAPORAN_IMPLEMENTASI.md).
- Laporan hasil eksperimen (notebook): [`notebooks/03_evaluasi_dan_laporan.ipynb`](notebooks/03_evaluasi_dan_laporan.ipynb).
