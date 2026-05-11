# Setup Checklist — HRV Anxiety Classification

Dokumen panduan kesiapan project sebelum mulai training model.
Tanggal cek: 2026-05-11

---

## 1. Status Dataset WESAD

Hasil pemeriksaan folder `data/WESAD/`:

| Subjek | File `.pkl` | Ukuran | Status |
|--------|-------------|--------|--------|
| S2     | S2.pkl      | 930 MB | OK |
| S3     | S3.pkl      | 984 MB | OK |
| S4     | S4.pkl      | 987 MB | OK |
| S5     | S5.pkl      | 948 MB | OK |
| S6     | S6.pkl      | 1.1 GB | OK |
| S7     | S7.pkl      | 792 MB | OK |
| S8     | S8.pkl      | 830 MB | OK |
| S9     | S9.pkl      | 795 MB | OK |
| S10    | S10.pkl     | 828 MB | OK |
| S11    | S11.pkl     | 793 MB | OK |
| S13    | S13.pkl     | 845 MB | OK |
| S14    | S14.pkl     | 841 MB | OK |
| S15    | S15.pkl     | 790 MB | OK |
| S16    | S16.pkl     | 858 MB | OK |
| S17    | S17.pkl     | 904 MB | OK |

Catatan: subjek S1 dan S12 memang sengaja tidak dirilis oleh pembuat dataset (alasan privasi / kualitas sinyal). Jadi total **15 subjek** sudah lengkap dan siap dipakai.

Status: **LENGKAP**

---

## 2. Checklist Setup Environment

### A. Python & Virtual Environment

- [ ] Python 3.10 atau 3.11 terinstall (cek dengan `python --version`)
- [ ] Buat virtual environment di folder project:
      ```
      python -m venv .venv
      ```
- [ ] Aktivasi venv:
      - Windows PowerShell: `.venv\Scripts\Activate.ps1`
      - Windows CMD: `.venv\Scripts\activate.bat`
- [ ] Upgrade pip: `python -m pip install --upgrade pip`

### B. Install Dependencies

- [ ] Install semua paket: `pip install -r requirements.txt`
- [ ] Verifikasi instalasi kunci:
      ```
      python -c "import neurokit2, torch, sklearn, shap, antropy; print('OK')"
      ```
- [ ] Cek versi PyTorch & CUDA (kalau ada GPU NVIDIA):
      ```
      python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
      ```
- [ ] Kalau `torch.cuda.is_available()` = False dan kamu punya GPU, install ulang torch versi CUDA dari pytorch.org

### C. Verifikasi Struktur Project

- [ ] Folder `results/metrics/`, `results/plots/`, `results/checkpoints/` ada (kalau belum, buat manual)
- [ ] File `__init__.py` di folder `src/` dan `tests/` (sudah ada)

### D. File Source Code yang Masih Hilang

README menyebut file-file ini tapi belum ada di folder `src/`:

- [ ] `src/preprocess.py` — filter ECG, deteksi R-peak, hitung RR interval
- [ ] `src/features.py` — ekstraksi fitur HRV (time / freq / nonlinear)
- [ ] `src/dataset.py` — PyTorch Dataset + LOSO splitter
- [ ] `src/models.py` — arsitektur BiLSTM, CNN+LSTM, Transformer
- [ ] `main.py` (di root) — CLI entry point
- [ ] `config.py` (di root) — hyperparameter

File yang sudah ada: `train.py`, `evaluate.py`, `tests/test_pipeline.py`.

### E. Smoke Test

- [ ] Load satu file pickle untuk pastikan dataset bisa dibaca:
      ```python
      import pickle
      with open("data/WESAD/S2/S2.pkl", "rb") as f:
          data = pickle.load(f, encoding="latin1")
      print(data.keys())
      print(data["signal"]["chest"].keys())
      print("Label unique:", set(data["label"]))
      ```
      Hasil yang diharapkan: `signal`, `label`, `subject`. Di dalam `signal["chest"]` ada `ECG`, `EDA`, `EMG`, `Resp`, `Temp`, `ACC`.

- [ ] Jalankan unit test: `pytest tests/ -v`

- [ ] Coba pipeline pendek (misal 2 subjek, 2 epoch) buat memastikan end-to-end jalan sebelum training penuh.

---

## 3. Estimasi Resource

| Item | Estimasi |
|------|----------|
| Disk space dataset | ~13 GB (sudah terpakai) |
| Disk space hasil & checkpoint | ~2–5 GB |
| RAM minimum | 16 GB (load 1 subjek = ~1 GB) |
| RAM rekomendasi | 32 GB |
| GPU | Opsional tapi sangat disarankan untuk Transformer; CPU bisa untuk BiLSTM kecil |
| Waktu training BiLSTM LOSO (15 fold, 100 epoch) | ~3–6 jam di GPU mid-range; ~12+ jam di CPU |
| Waktu Transformer LOSO | ~6–12 jam di GPU |

---

## 4. Urutan Pengerjaan yang Disarankan

1. **Setup env + install requirements** (15-30 menit)
2. **Smoke test load pickle WESAD** (10 menit)
3. **Buat `preprocess.py`** — filter Butterworth bandpass, R-peak Pan-Tompkins via NeuroKit2, RR interval
4. **Buat `features.py`** — SDNN, RMSSD, pNN50, LF, HF, LF/HF, SD1, SD2, ApEn, SampEn
5. **Buat `dataset.py`** — windowing 300 detik, label per window dari WESAD protocol, LOSO splitter
6. **Buat `models.py`** — 3 arsitektur
7. **Buat `config.py` + `main.py`** — CLI dan hyperparameter
8. **Verifikasi `train.py` & `evaluate.py`** kompatibel dengan modul baru
9. **Run pipeline kecil dulu** (2-3 subjek, 5 epoch) untuk debug
10. **Run LOSO penuh** model per model, simpan hasil
11. **Analisis hasil + SHAP** + buat tabel & plot untuk skripsi

---

## 5. Anti-Overfitting Checklist saat Training

- [ ] LOSO cross-validation aktif (jangan random split per-segmen!)
- [ ] Class balancing (weighted CrossEntropyLoss atau oversampling minority)
- [ ] Dropout >= 0.3 di layer dense
- [ ] Early stopping dengan patience 10 epoch
- [ ] Weight decay (L2) di optimizer, mis. 1e-4
- [ ] Augmentasi RR series: jitter (std 0.01-0.02), scaling, time-warp
- [ ] Normalisasi/standarisasi fitur fit hanya di train fold, transform di test fold
- [ ] Logging metrics per-fold; lihat variance antar fold (kalau std besar = unstable)
- [ ] Catat: training loss vs validation loss curve — kalau divergen jauh, model overfit
- [ ] Confusion matrix per fold disimpan untuk analisis kelas mana yang sering tertukar

---

## 6. Catatan untuk Sidang/Bimbingan

Argumen kenapa 1 dataset (WESAD) cukup untuk skripsi:

1. WESAD adalah dataset stres-emosi multimodal paling lengkap dengan ECG chest 700 Hz (akurat untuk HRV)
2. Pakai LOSO cross-validation = bukti generalisasi antar-subjek
3. Banyak paper HRV stress classification (IEEE Access, Sensors, dll.) hanya pakai WESAD
4. Justifikasi label: amusement vs baseline vs stress sudah mapping ke arousal level yang relevan dengan kecemasan interview

Kalau dosen pembimbing minta external validation:
- Tambah subset kecil dari **drivedb** (PhysioNet) — driver stress, 17 subjek, format sederhana
- Atau SWELL-KW kalau ada akses

---

*Update file ini saat checklist sudah diceklis untuk tracking progress skripsi.*
