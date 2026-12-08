# Reproduksi ResNet pada CIFAR-10

Reproduksi eksperimen CIFAR-10 pada paper K. He dkk. menggunakan PyTorch. Target utama adalah ResNet-20 dengan error uji 8,75% (akurasi 91,25%).

**Sitasi paper:** K. He, X. Zhang, S. Ren, dan J. Sun, “Deep Residual Learning for Image Recognition,” *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2016, hlm. 770–778, doi: [10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90). [arXiv:1512.03385](https://arxiv.org/abs/1512.03385).

**Tim:** Kelompok SKS, Deep Learning kelas RB, Institut Teknologi Sumatera

**Anggota:** 123140009 Doni Agus Setiawan, 123140012 Handialrizky, 123140212 Diva Amalia Saputri, 123140078 Najlatika.

## Ringkasan paper

Paper memperkenalkan residual learning agar jaringan yang lebih dalam dapat dilatih dengan lebih mudah. Reproduksi ini berfokus pada eksperimen CIFAR-10 di Section 4.2 dan target error pada Table 6.

Dataset CIFAR-10 diunduh otomatis saat pelatihan ke `./data`. Informasi dataset tersedia di [situs CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html).

## Setting reproduksi

| Pengaturan | Nilai |
|---|---|
| Dataset | CIFAR-10, 50.000 data latih dan 10.000 data uji |
| Arsitektur | CIFAR ResNet, kedalaman 6n+2; default ResNet-20 |
| Inisialisasi | He (Kaiming), batch normalization setelah setiap konvolusi |
| Preprocessing | Pengurangan mean per-piksel dari data latih |
| Augmentasi | Padding 4 piksel, random crop 32×32, random horizontal flip |
| Optimizer | SGD, momentum 0,9, weight decay 0,0001 |
| Batch size | 128 |
| Learning rate | 0,1; turun 10× pada iterasi 32.000 dan 48.000 |
| Iterasi | 64.000 |
| Seed | 42 |

## Cara menjalankan

### Google Colab

Pasang dependensi, lalu jalankan perintah pelatihan di sel notebook:

```python
!pip install -r requirements.txt
!python train.py --depth 20 --out results/resnet20
```

### Lokal

```bash
pip install -r requirements.txt
python train.py --depth 20 --out results/resnet20
```

Untuk plain network, tanpa augmentasi, mixed precision, atau kedalaman berbeda:

```bash
python train.py --depth 20 --plain --out results/plain20
python train.py --depth 20 --no-aug --out results/resnet20-no-aug
python train.py --depth 32 --amp --out results/resnet32
```

Gunakan `python train.py --help` untuk melihat semua opsi. Pelatihan otomatis melanjutkan checkpoint `last.pt` jika tersedia. `--amp` mengaktifkan mixed precision pada GPU CUDA.

## Hasil

Error akhir dilaporkan setelah pelatihan selesai; nilai yang dicantumkan bukan error terbaik per epoch.

| Model | Paper error | Our error | Our accuracy | Capaian % |
|---|---:|---:|---:|---:|
| ResNet-20 | 8,75% | 8,31% | 91,69% | 100,48% |

## Eksperimen tambahan

| Eksperimen | Deskripsi | Status |
|---|---|---|
| E1 Plain vs ResNet | Bandingkan plain network dan ResNet pada kedalaman sama | TBD |
| E2 Variasi kedalaman | Bandingkan kedalaman 20, 32, dan 56 | TBD |
| E3 Tanpa augmentasi | Bandingkan ResNet dengan dan tanpa augmentasi data | TBD |

## Perbedaan dengan paper

Eksperimen ini menggunakan mixed precision (opsional melalui `--amp`) dan satu GPU, sedangkan paper menggunakan dua GPU. Perbedaan perangkat keras dan presisi dapat memengaruhi hasil.

## Struktur repo

```text
.
├── models/
│   ├── __init__.py
│   └── resnet.py
├── notebooks/
├── results/
│   └── README.md
├── PAPER_TO_CODE.md
├── requirements.txt
└── train.py
```

## Referensi

1. K. He, X. Zhang, S. Ren, dan J. Sun, “Deep Residual Learning for Image Recognition,” *CVPR*, 2016, hlm. 770–778. [doi:10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90).
2. K. He, X. Zhang, S. Ren, dan J. Sun, “Deep Residual Learning for Image Recognition,” arXiv:1512.03385, 2015. [arXiv](https://arxiv.org/abs/1512.03385).
