# WhatsApp CRM DM — Klasifikasi Intent & Segmentasi Pelanggan dengan K-Means

Implementasi lengkap **Grand Design: Implementasi Algoritma K-Means untuk Segmentasi Pelanggan Berdasarkan Aktivitas dan Interaksi pada WhatsApp CRM**.

Proyek ini membangun pipeline dua tahap:

1. **Klasifikasi intent pesan masuk WhatsApp** (4 kelas: `sales`, `loker`, `magang`, `general`) menggunakan TF-IDF + Linear SVM yang dibandingkan dengan Multinomial Naive Bayes, Logistic Regression, dan baseline mayoritas, dilengkapi **Ambiguity Gate** untuk antrean review manual CS.
2. **Segmentasi kontak sales** menggunakan **K-Means (k-means++)** pada 6 fitur engagement 30 hari (`log1p → imputasi median → StandardScaler`), dengan optimasi K = 2 s.d. 7 (elbow + silhouette + stabilitas ARI), pemetaan 4 persona bisnis, benchmark heuristik RFM, dan **Eksperimen C** (evaluasi propagasi kesalahan end-to-end).

Seluruh data yang digunakan adalah **dataset sintetis** yang skemanya kompatibel dengan entitas WhatsApp CRM riil. Hasil metrik diposisikan sebagai uji kelayakan rekayasa perangkat lunak (*proof of concept*), bukan klaim performa pada data produksi.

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

> Angka di atas berasal dari `artifacts/metrics.json` hasil `python -m src.pipeline run-all --regenerate`. Karena semua seed tetap, hasil bersifat deterministik.

---

## Struktur Proyek

```text
whatsapp-crm-dm/
├── app/
│   └── streamlit_app.py              # Dashboard demo Streamlit (5 halaman)
├── config/
│   └── slang_dict.json               # Kamus slang/abreviasi Indonesia (248 entri)
├── data/
│   ├── raw/                          # 4 dataset sintetis utama (dibuat pipeline)
│   │   ├── sessions.csv              # 3.000 sesi percakapan
│   │   ├── ambiguous_sessions.csv    # 80 sesi ambigu
│   │   ├── contact_engagement.csv    # 586 kontak sales × 6 fitur
│   │   └── hard_test.csv             # 40 pesan tulisan tangan (independen)
│   └── intermediate/
│       └── nonsales_engagement_shadow.csv  # Profil bayangan non-sales (khusus simulasi Eksperimen C)
├── src/
│   ├── config.py                     # Konstanta, persona, KPI, frasa ambigu, routing
│   ├── preprocessing.py              # FR-02: normalisasi teks + pipeline numerik
│   ├── data_generation.py            # Generator 4 dataset sintetis + noise anotasi
│   ├── data_validation.py            # FR-01: 34 check validasi
│   ├── intent_model.py               # FR-03 & FR-04: split, model, scoring, Ambiguity Gate, inferensi
│   ├── segmentation.py               # FR-05 & FR-06: K-Means, elbow, persona, profil, RFM
│   ├── experiments.py                # Orkestrasi Eksperimen A/B/C + penyimpanan artefak
│   ├── reporting.py                  # FR-07: 9 grafik evaluasi (PNG)
│   └── pipeline.py                   # CLI pipeline
├── artifacts/                        # Model .joblib, metrics.json, CSV evaluasi, review queue
│   └── figures/                      # 9 grafik PNG
├── docs/                             # Grand Design PDF, laporan implementasi, panduan presentasi
├── tests/                            # pytest: unit + integrasi + KPI + artefak
├── run_pipeline.py                   # Entry point alternatif
├── Makefile                          # `make` = setup conda env → pipeline → test → dashboard
├── requirements.txt
├── pytest.ini
└── .streamlit/config.toml            # Tema dashboard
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
2. `pipeline` — generate ulang dataset → validasi → Eksperimen A/B/C → artefak & grafik.
3. `test` — menjalankan seluruh test pytest.
4. `dashboard` — menjalankan dashboard Streamlit di foreground (buka `http://localhost:8501`).

Nama environment dapat diganti: `make CONDA_ENV=nama_lain`.

### 2. Target Make terpisah

```bash
make setup       # siapkan conda env + dependensi saja
make pipeline    # generate ulang dataset → validasi → eksperimen → artefak
make test        # pytest
make dashboard   # Streamlit saja
```

Pipeline akan berhenti dengan exit code non-zero apabila salah satu KPI tidak terpenuhi. Perintah Python dapat juga dijalankan langsung melalui conda:

```bash
conda run -n whatsapp-crm-dm python -m src.pipeline run-all --regenerate
conda run -n whatsapp-crm-dm python -m src.pipeline generate-data   # buat 4 dataset + shadow non-sales
conda run -n whatsapp-crm-dm python -m src.pipeline validate        # 34 check validasi
conda run -n whatsapp-crm-dm python run_pipeline.py --regenerate    # entry point alternatif
conda run -n whatsapp-crm-dm streamlit run app/streamlit_app.py
```

### 3. Halaman dashboard Streamlit

Dashboard terdiri dari 5 halaman:

| Halaman | Isi |
|---|---|
| 🏠 **Ringkasan** | Status KPI, alur sistem, karakteristik dataset, persona & rekomendasi aksi, kesesuaian FR |
| 💬 **Klasifikasi Intent** | Inferensi teks langsung (contoh pesan + input bebas): prediksi, confidence, margin, probabilitas kelas, alasan gate, rute tindakan, teks hasil preprocessing |
| 👥 **Segmentasi Pelanggan** | Profil median & aksi per persona, heatmap, proyeksi PCA, optimasi K (elbow/silhouette/ARI), daftar kontak dengan filter segmen/pencarian + unduh CSV |
| 🚩 **Antrean Review Manual** | Review queue gabungan (sampel ambigu + sesi uji ter-flag) dengan filter sumber/prediksi/pencarian, distribusi alasan gate, unduh CSV |
| 📊 **Evaluasi & Eksperimen** | A: perbandingan model, confusion matrix, hard test + metrik per kelas; B: K-Means vs RFM; C: error propagation, pergeseran proporsi & centroid, tabel kontak |

Dashboard membaca artefak dari `artifacts/`; jika belum lengkap akan menampilkan instruksi menjalankan pipeline.

**Panduan presentasi (route khusus, bukan item navigasi):** buka `http://localhost:8501/?page=panduan` atau klik tombol **📖 Panduan Presentasi** di sidebar. Halaman ini berisi persiapan, alokasi waktu, skenario demo per halaman, bank pertanyaan penguji, solusi kendala, dan checklist gladi bersih. Versi dokumennya ada di [`docs/PANDUAN_PRESENTASI.md`](docs/PANDUAN_PRESENTASI.md).

### 4. Jalankan pengujian

```bash
make test
# atau: conda run -n whatsapp-crm-dm python -m pytest -q
```

Test mencakup normalisasi teks & kamus slang, validasi skema dataset, KPI & pemilihan K, inferensi + gate (termasuk contoh ambigu), bundle segmentasi & profil persona, pipeline numerik, benchmark RFM, serta keberadaan seluruh artefak & grafik.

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

## Metodologi & Hasil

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
- Kontingensi menunjukkan kesepakatan tinggi dengan ketidaksesuaian utama di batas P1/P2 dan P2/P3/P4 (lihat `artifacts/rfm_contingency.csv` dan `artifacts/figures/rfm_comparison.png`).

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

---

## Pemetaan Kebutuhan Fungsional

| Kode | Kebutuhan | Implementasi | Bukti / Artefak |
|---|---|---|---|
| FR-01 | Ingesti & Validasi Data | `src/data_validation.py` — 34 check skema, tipe, relasi, range, proporsi | `artifacts/validation_report.json` (34/34 lulus) |
| FR-02 | Text Preprocessing | `src/preprocessing.py` + `config/slang_dict.json` (248 entri) | `tests/test_preprocessing.py`, kolom `normalized_text` pada prediksi |
| FR-03 | Klasifikasi Intent | `src/intent_model.py` — TF-IDF + 4 model, split by contact | `artifacts/model_comparison.csv`, `intent_predictions_test.csv`, `hard_test_predictions.csv` |
| FR-04 | Ambiguity Gate | `src/intent_model.py` — threshold Youden's J + 46 frasa leksikon | `artifacts/ambiguous_predictions.csv`, `review_queue.csv` |
| FR-05 | Rekayasa Fitur Numerik | `src/preprocessing.py` — log1p → median → StandardScaler | `segmentation_model.joblib` (`numeric_pipe`) |
| FR-06 | Segmentasi K-Means | `src/segmentation.py` — K 2–7, k-means++, elbow, silhouette, ARI, persona | `artifacts/k_evaluation.csv`, `cluster_profiles.csv`, `contact_segments.csv` |
| FR-07 | Reporting & Visualisasi | `src/reporting.py` + `app/streamlit_app.py` | 9 grafik di `artifacts/figures/`, dashboard 5 halaman |

Grafik yang dihasilkan (`artifacts/figures/`):

- `elbow_silhouette.png` — inertia & silhouette K = 2..7
- `ari_stability.png` — rata-rata & minimum ARI antar-seed
- `cluster_pca.png` — proyeksi PCA 2D klaster
- `cluster_profile_heatmap.png` — heatmap median fitur per persona
- `rfm_comparison.png` — kontingensi K-Means vs RFM
- `intent_model_comparison.png` — perbandingan macro F1 & recall sales
- `intent_confusion_matrix_test.png`, `intent_confusion_matrix_hard_test.png`
- `experiment_c_shift.png` — pergeseran proporsi persona B vs C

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

## Tim & Referensi

- Grand Design: *Implementasi Algoritma K-Means untuk Segmentasi Pelanggan Berdasarkan Aktivitas dan Interaksi pada WhatsApp CRM* (PDF di `docs/`).
- Laporan implementasi rinci: [`docs/LAPORAN_IMPLEMENTASI.md`](docs/LAPORAN_IMPLEMENTASI.md).
