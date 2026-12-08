# Klasifikasi Jamur Beracun Menggunakan Algoritma Supervised Learning Klasik (UTS Machine Learning)

Implementasi dan evaluasi komparatif tiga algoritma dasar *supervised learning* berdasarkan buku *Machine Learning* (Tom M. Mitchell, 1997) pada **Mushroom Classification Dataset**.

## 1. Informasi Mahasiswa
* **Nama:**
  - Lutfian Fallah - 251552010027
  - Nabhan Alwi Ar-Rifqi - 251552010012
* **Mata Kuliah:** Machine Learning (UTS)

## 2. Dataset & Paper Rujukan
* **Sumber Dataset:** [Mushroom Classification — UCI / Kaggle](https://www.kaggle.com/datasets/uciml/mushroom-classification) (`8.124` baris, `22` fitur kategorikal, `1` kolom target biner: `edible` vs `poisonous`).
* **Paper Rujukan Utama (Format IEEE):**
  > [1] J. S. Schlimmer, *Concept Acquisition Through Representational Adjustment*, Ph.D. dissertation, Dept. Inf. Comput. Sci., Univ. of California, Irvine, CA, USA, 1987.
  >
  > [2] W. Iba, J. Wogulis, and P. Langley, "Trading Off Simplicity and Coverage in Incremental Concept Learning," in *Proc. 5th Int. Conf. Machine Learning (ICML)*, Ann Arbor, MI, USA, 1988, pp. 73–79.

## 3. Alur Pemodelan
1. **Inspeksi & Pembagian Data:** Pemisahan fitur (`X`) dan target (`y`), dilanjutkan *stratified train-test split* dengan rasio **80:20** (`6.499` data latih, `1.625` data uji).
2. **Preprocessing (`Pipeline`):** Transformasi 22 fitur kategorikal (termasuk kategori `'?'` pada atribut `stalk-root`) menjadi 117 fitur biner menggunakan `OneHotEncoder(handle_unknown="ignore")` yang di-*fit* hanya pada data latih untuk mencegah *data leakage*.
3. **Algoritma Pembanding (Tom M. Mitchell):**
   * **Decision Tree (`criterion="entropy"`):** Berbasis *Information Gain* (Bab 3).
   * **Bernoulli Naive Bayes:** Klasifikasi probabilistik pada fitur biner (Bab 6).
   * ***k*-Nearest Neighbor (`k=5`):** Klasifikasi berbasis jarak kemiripan instans (Bab 8).

## 4. Ringkasan Hasil Evaluasi (Data Uji 20%)

| Algoritma | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: |
| Decision Tree (Entropy) | 100.00 | 100.00 | 100.00 | 100.00 |
| *k*-Nearest Neighbor (`k=5`) | 100.00 | 100.00 | 100.00 | 100.00 |
| Bernoulli Naive Bayes | ~94.00 | ~98.00 | ~89.00 | ~93.00 |

*(Catatan: Sesuaikan angka tepat pada tabel di atas dengan output Sel 3 notebook kamu).*

### Visualisasi Aturan Pohon Keputusan (3 Level Teratas)
![Aturan Decision Tree](results/decision_tree_top3.png)

## 5. Cara Menjalankan Proyek
```bash
git clone https://github.com/username-kamu/ml-uts-mushroom-classification.git
cd ml-uts-mushroom-classification
pip install -r requirements.txt
jupyter notebook notebooks/01_uts_mushroom_mitchell.ipynb
```
