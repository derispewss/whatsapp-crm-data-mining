# Panduan Penggunaan untuk Praktik Presentasi

Panduan ini tersedia **di dalam dashboard sebagai route khusus** — sengaja tidak ditambahkan ke navigasi utama:

- URL: `http://localhost:8501/?page=panduan`
- Atau klik tombol **📖 Panduan Presentasi** di sidebar (di bawah radio navigasi).
- Tombol **← Kembali ke Dashboard** menghapus query parameter dan mengembalikan tampilan normal.
- Navigasi utama tetap 5 halaman: Ringkasan, Klasifikasi Intent, Segmentasi Pelanggan, Antrean Review Manual, Evaluasi & Eksperimen.

---

## 1. Persiapan 5 Menit Sebelum Tampil

1. Dari root proyek jalankan `make` — menyiapkan conda env `whatsapp-crm-dm`, generate data, validasi, Eksperimen A/B/C, test, lalu membuka dashboard. Bila hanya menyalakan ulang: `make dashboard`.
2. Siapkan dua tab browser:
   - Tab 1: `http://localhost:8501` untuk demo.
   - Tab 2: `http://localhost:8501/?page=panduan` sebagai cheat sheet.
3. Cek angka yang akan dikutip:
   - Macro F1 hard test **0,9749** · Recall sales hard test **1,0000**
   - Macro F1 uji **0,9545** · Recall sales uji **0,9514**
   - Silhouette K=4 **0,6188** · Elbow K=4 · ARI rata-rata 10 seed **1,0000**
   - Gate: **80/80** sampel ambigu ter-flag; false flag uji **17,2%**; cakupan otomatis **82,8%**; antrean review **158** item
   - Eksperimen C: FN **4**, FP **2**, kontaminasi **2,33%**
4. Bagi peran (bila tim 3 orang): **Operator** (layar & input), **Narator** (alur & metrik), **Penjawab** (tanya-jawab).
5. Aturan main: sebut angka target vs hasil; jujur data **sintetis** (proof of concept); ikuti alur 5 halaman; jangan membaca angka dari layar.

**Kalimat pembuka:** “Kami membangun pipeline dua gerbang: klasifikasi intent dengan pengaman ambiguitas, lalu segmentasi K-Means untuk menentukan prioritas follow-up sales.”

---

## 2. Alokasi Waktu (±10 Menit)

| Waktu | Bagian | Yang ditunjukkan / dikatakan | Pemeran |
|---|---|---|---|
| 0:00–1:00 | Pembukaan & masalah bisnis | Pesan WhatsApp bercampur sales, loker, magang, general; sales tidak tahu siapa yang harus difollow-up | Narator |
| 1:00–2:30 | 🏠 Ringkasan | 4 kartu KPI, diagram alur, dataset, 4 persona | Operator + Narator |
| 2:30–5:00 | 💬 Klasifikasi Intent | 4 pesan demo: sales jelas, loker jelas, dua pesan ambigu → Review Manual CS | Operator + Narator |
| 5:00–7:30 | 👥 Segmentasi Pelanggan | Profil persona, heatmap/PCA, bukti K=4, tabel kontak | Narator |
| 7:30–8:15 | 🚩 Antrean Review Manual | 158 item, filter alasan gate, unduh CSV | Operator |
| 8:15–9:30 | 📊 Evaluasi A/B/C | Hard test, benchmark RFM, propagasi kesalahan | Narator + Penjawab |
| 9:30–10:00 | Penutup & batasan | UU PDP, data sintetis, rencana migrasi | Semua |

Target latihan: selesai dalam 9 menit agar ada ruang interupsi.

---

## 3. Skenario Demo per Halaman

### Langkah 1 · 🏠 Ringkasan (±1,5 menit)

- **Klik:** halaman Ringkasan (default).
- **Narasi:** “Empat KPI Grand Design semuanya lulus: Macro F1 hard test 0,97; Recall sales 1,0; Silhouette 0,62; ARI 1,0. Dataset sintetis berisi 3.000 sesi dari 1.460 kontak, dengan 586 kontak sales yang masuk ke segmentasi. Validasi skema 34/34 check.”
- **Tunjukkan:** kartu KPI → distribusi kelas (sales 40%, general 28%, loker 17%, magang 15%) → kartu 4 persona & rekomendasi aksi.

### Langkah 2 · 💬 Klasifikasi Intent (±2,5 menit)

- **Klik:** halaman Klasifikasi Intent; pilih contoh cepat atau tempel pesan; amati panel kanan (prediksi, confidence, margin, status gate, alasan, rute, probabilitas, teks preprocessing).
- **Urutan demo yang disarankan (sudah diuji terhadap model tersimpan):**

| Skenario | Pesan | Prediksi | Conf. | Margin | Gate | Rute |
|---|---|---|---|---|---|---|
| Sales jelas | Kak, saya mau order 10 pcs produk ini, berapa harganya? | sales | 98,6% | 0,974 | LOLOS | Sales Lead → CRM & K-Means |
| Loker jelas | Selamat pagi, saya mau apply kerja sebagai customer service, syaratnya apa? | loker | 98,2% | 0,971 | LOLOS | Teruskan ke HR (Rekrutmen) |
| Ambigu: loker × sales | Permisi, saya lihat lowongan posisi sales di Instagram. Syaratnya apa saja? | loker | 98,8% | 0,981 | AMBIGU — leksikon `posisi sales` | Review Manual CS |
| Ambigu: vendor × sales | Halo admin, saya dari vendor mau kirim penawaran harga produk ke perusahaan. | general | 93,6% | 0,881 | AMBIGU — leksikon `penawaran harga` | Review Manual CS |
| Ambigu: sales × kantor | Halo min, saya mau order untuk kantor, minta info harga grosir dong. | sales | 97,7% | 0,962 | AMBIGU — leksikon `buat kantor` | Review Manual CS |
| Ambigu: magang × sales | Kak, apakah ada program magang di bagian sales? Saya mahasiswa. | magang | 98,5% | 0,974 | AMBIGU — leksikon `magang di bagian sales` | Review Manual CS |
| Hard test (contoh) | Min, ready kan sepatu ukuran 42? Saya mau beli dua pasang | sales | 97,3% | 0,956 | LOLOS | Sales Lead → CRM & K-Means |

- **Narasi untuk kasus ambigu (poin penting):** “Model sangat yakin (98,8%) bahwa ‘lowongan posisi sales’ itu loker. Tapi kalau langsung dirutekan otomatis, unit HR bisa salah meneruskan. Karena itu Ambiguity Gate menandai pesan ini berdasarkan frasa multitafsir **‘posisi sales’** dan mengirimnya ke **antrean Review Manual CS** — prediksi model tetap menjadi saran, bukan keputusan akhir.”
- **Tunjukkan juga:** teks hasil preprocessing — `order` → `beli`, `gk` → `tidak`, URL/email → token `url`/`email` (bukti FR-02 bekerja sebelum TF-IDF).

### Langkah 3 · 👥 Segmentasi Pelanggan (±2,5 menit)

Jelajahi 4 tab:

1. **Profil & Aksi** — 4 kartu persona:
   - P1 **High-Engagement / Fresh Lead** (27,5%): hubungi hari ini, kirim penawaran/katalog, arahkan ke closing.
   - P2 **Moderate-Engagement** (33,8%): follow-up tiap 2–3 hari, konten edukasi/promo, bundling.
   - P3 **High Outreach, Low Response** (21,3%): kurangi broadcast, ganti pendekatan personal, evaluasi hambatan respons.
   - P4 **Dormant / Inactive** (17,4%): reaktivasi berkala dengan insentif; arsipkan bila tetap pasif.
   - Tunjukkan heatmap median fitur.
2. **Sebaran Klaster** — proyeksi PCA 2D: 4 kelompok terpisah jelas.
3. **Optimasi K** — K=4 silhouette **0,6188** > K=2 (0,5863), K=3 (0,5436), K=5 (0,5525), K=6 (0,4528), K=7 (0,4562); Elbow juga K=4; ARI 10 seed = 1,0.
4. **Daftar Kontak** — filter segmen “High-Engagement / Fresh Lead”, cari `C00003`, unduh CSV.

**Kalimat kunci:** “K-Means mengelompokkan kontak berdasarkan **kemiripan pola engagement** di ruang fitur terskala — log1p, imputasi median, StandardScaler — bukan memprediksi probabilitas closing. Keputusan transaksi tetap di tangan tim bisnis.”

### Langkah 4 · 🚩 Antrean Review Manual (±45 detik)

- Tunjukkan total **158 item** (80 sampel ambigu + 78 sesi uji ter-flag).
- Filter **Sumber = ambiguous_sessions**, **Prediksi intent = sales**, lalu tunjukkan grafik distribusi alasan gate dan tombol unduh CSV.
- **Poin:** gate tidak membuang pesan — ia menahan keputusan otomatis dan memberi CS konteks (pesan, saran model, confidence, margin, alasan gate) untuk verifikasi cepat.

### Langkah 5 · 📊 Evaluasi & Eksperimen (±1,5 menit)

- **Tab A — Klasifikasi:** 4 model dibandingkan; Linear SVM terpilih (val Macro F1 0,9624; hard test 0,9749; recall sales 1,0). Satu-satunya error hard test: 1 pesan loker → sales (precision sales 0,909). Baseline mayoritas hanya 0,10. Tunjukkan confusion matrix.
- **Tab B — Segmentasi vs RFM:** Silhouette RFM 0,5626 vs K-Means 0,6188; ARI vs RFM 0,8753 (sepakat tinggi, tetapi K-Means lebih baik memisahkan); RFM deterministik & mudah diaudit.
- **Tab C — End-to-End:** 219 kontak uji → 86 diprediksi sales (88 sejati) → FN 4, FP 2, kontaminasi 2,33%. Untuk kontak sales sejati: ARI B vs C = 1,0, kecocokan persona 100%. Sebutkan kontak FP memakai profil engagement bayangan dari `data/intermediate/nonsales_engagement_shadow.csv` (simulasi eksplisit, ditandai `feature_source`), dan Eksperimen C modular sesuai Grand Design.

---

## 4. Bank Pertanyaan Penguji & Jawaban Singkat

1. **Kenapa split 70/15/15 berdasarkan `contact_id`?** Satu kontak bisa punya 1–3 sesi berlabel sama; split per sesi menyebabkan kebocoran data. Split per kontak memastikan tidak ada kontak tumpang-tindih (1.022 / 219 / 219 kontak).
2. **Kenapa Linear SVM padahal Naive Bayes sama nilainya?** Keduanya val Macro F1 0,9624; tie-break urutan evaluasi memilih Linear SVM. SVM dikalibrasi (CalibratedClassifierCV, sigmoid, CV 3) agar ada probabilitas untuk margin Ambiguity Gate. NB tetap ditampilkan sebagai pembanding kompetitif.
3. **Kenapa K = 4?** Murni dari data: silhouette K=4 tertinggi (0,6188), elbow menunjuk K=4, ARI 10 seed = 1,0. Kebetulan sama dengan jumlah persona bisnis; pemetaan nama persona dilakukan setelah K terpilih.
4. **Silhouette 0,62 tinggi — karena data sintetis?** Ya, proof of concept: data dibangkitkan dari 4 profil persona dengan sebaran terkendali. Kami tidak mengklaim angka ini sama pada data produksi; ini membuktikan pipeline dan mekanisme evaluasi bekerja.
5. **Kenapa gate butuh leksikon? Bukankah margin cukup?** Model sangat yakin pada frasa mirip data pelatihan (margin > 0,9), termasuk pesan ambigu; margin-only hanya menangkap 4/80 sampel ambigu. Leksikon 46 frasa menangkap 80/80, dengan false flag 17,2% di data uji — trade-off wajar; cakupan otomatis tetap 82,8%.
6. **Kenapa hard test Macro F1 0,9749?** Dari 40 pesan (10/kelas), hanya 1 pesan loker diprediksi sales. Semua 10 pesan sales benar → recall sales 1,0, precision sales 0,909 (10/11). Hard test sengaja dibuat tidak terlalu mudah.
7. **Kenapa hard test lebih tinggi dari data uji?** Data uji mengandung noise anotasi level kontak (14 pasang kontak sales ↔ non-sales bertukar label) dan template tumpang-tindih; hard test pesan relatif bersih dengan label pasti.
8. **Kenapa silhouette C (0,6289) > B (0,6188)?** Bukan karena kontaminasi memperbaiki klaster: segmentasi C hanya dijalankan pada subset uji yang diprediksi sales (86 kontak) sehingga komposisinya berbeda dari populasi penuh B (586 kontak) — efek seleksi. Perbandingan adil: ARI B vs C pada kontak sales sejati = 1,0 dan kecocokan persona 100%. Kontaminasi 2,33% (2 FP) menggeser centroid rata-rata 0,16 unit scaled.
9. **Dari mana data engagement kontak non-sales di Eksperimen C?** Dua kontak FP tidak punya baris di `contact_engagement.csv`; untuk mengukur sensitivitas kontaminasi dipakai profil bayangan dari `data/intermediate/nonsales_engagement_shadow.csv`, ditandai di kolom `feature_source`. Simulasi eksplisit; Eksperimen C modular dan bisa dipangkas tanpa memengaruhi A/B.
10. **Apa kelebihan K-Means dibanding RFM?** Silhouette lebih tinggi (0,6188 vs 0,5626), ukuran klaster lebih seimbang; ARI vs RFM 0,8753 menunjukkan kesepakatan tinggi, tetapi RFM kaku pada ambang manual (mis. 10 kontak Dormant jatuh ke Moderate). RFM tetap berguna sebagai pembanding deterministik yang mudah diaudit.
11. **Bagaimana kepatuhan UU PDP?** Data sintetis, tanpa nomor telepon/nama asli; `contact_id` pseudonim; hanya 6 fitur agregat 30 hari dan label yang disimpan, bukan isi percakapan jangka panjang. Untuk produksi: anonimisasi/pseudonimisasi, enkripsi, kontrol akses berbasis peran, retensi, dan dasar hukum pemrosesan sesuai UU No. 27/2022 — tanpa mengubah logika model.
12. **Apa batasan terbesar?** Data sintetis berbasis template membuat metrik klasifikasi tinggi; leksikon ambigu dikurasi manual; ambang margin 0,60 jenuh di batas atas; K-Means tidak memprediksi closing; persona bergantung pada anchor.

---

## 5. Jika Ada Kendala Saat Demo

| Masalah | Solusi cepat |
|---|---|
| Port 8501 sudah dipakai | `conda run -n whatsapp-crm-dm streamlit run app/streamlit_app.py --server.port 8502`, atau `lsof -ti:8501 \| xargs kill` |
| `make` gagal: conda tidak ditemukan | Pastikan Miniconda di `PATH` (`conda --version`); Make memakai `conda info --base`, dapat di-set `CONDA_BASE=/Users/<user>/miniconda3` |
| Dashboard kosong / artefak belum lengkap | Jalankan `make pipeline`, lalu refresh |
| Perubahan data tidak muncul | `make pipeline` (memakai `--regenerate`) + hard reload browser |
| Lambat saat pertama dibuka | Muat halaman sekali sebelum presentasi agar cache `joblib`/CSV/JSON terbentuk |
| Hasil input tak terduga | Gunakan tombol contoh cepat / pesan yang sudah teruji di tabel skenario |
| Laptop/proyektor bermasalah | Gunakan cadangan statis: `artifacts/figures/*.png` dan `artifacts/metrics.json` |
| Kembali dari Panduan ke Dashboard | Klik “← Kembali ke Dashboard” atau hapus `?page=panduan` dari URL |

**Rencana cadangan tanpa aplikasi hidup:** semua bukti tersedia statis — `artifacts/metrics.json`, 9 grafik PNG di `artifacts/figures/`, dan CSV evaluasi. Tampilkan grafik elbow/silhouette, PCA, heatmap profil, dan confusion matrix langsung dari folder tersebut.

**Jangan panik:** penguji menilai pemahaman alur dan keputusan desain. Jika error tak terduga, akui singkat, tunjukkan rencana cadangan, lalu lanjut ke metrik dan batasan.

---

## 6. Checklist Latihan & Gladi Bersih

**H-1 sebelum presentasi**
- [ ] Jalankan `make` dari kondisi bersih; pastikan 4 KPI lulus dan 10/10 test lulus.
- [ ] Hafalkan 4 angka KPI: **0,9749 · 1,0000 · 0,6188 · 1,0000** (hard F1, recall sales, silhouette, ARI).
- [ ] Latih simulasi 2–3 kali dengan stopwatch, target ≤ 9 menit.
- [ ] Bagi peran operator/narator/penjawab dan latih pergantiannya.
- [ ] Siapkan tab dashboard + tab panduan + folder `artifacts/figures/` sebagai cadangan offline.

**Saat mulai presentasi**
- [ ] Buka `http://localhost:8501`, pastikan halaman Ringkasan tampil normal.
- [ ] Perbesar browser agar angka terbaca proyektor.
- [ ] Mulai dari masalah bisnis, bukan istilah teknis.

**Urutan latihan**
1. **Hafalan alur:** tanpa catatan, tunjukkan 5 halaman berurutan.
2. **Demo input:** ketik 4 pesan dari tabel skenario dan ucapkan narasinya.
3. **Tanya-jawab:** rekan bertanya 5 pertanyaan acak dari bank pertanyaan.
4. **Gladi bersih:** rekam layar, evaluasi kecepatan dan kejelasan angka.

**Setelah presentasi**
- [ ] Catat pertanyaan penguji yang belum terjawab untuk perbaikan laporan.
- [ ] Simpan tangkapan layar dashboard final sebagai lampiran.
- [ ] Jangan mengubah dataset/seed setelah gladi bersih agar angka tidak berubah.

**Kalimat penutup:** “Pipeline ini siap dimigrasikan ke data riil karena skemanya kompatibel dan identitas sudah dipseudonimkan; langkah berikutnya adalah kalibrasi pada data produksi dan memperluas leksikon ambiguitas dari antrean review manual.”
