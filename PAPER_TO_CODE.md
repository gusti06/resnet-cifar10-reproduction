# Pemetaan paper ke kode

| Bagian paper | Isi di paper | File & fungsi di kode |
|---|---|---|
| Section 4.2, arsitektur 6n+2 | Conv awal, tiga stage residual, global average pooling, dan classifier | `models/resnet.py`: `CifarResNet`, `_make_layer`, `forward` |
| Section 3.3 / 4.2, shortcut option A | Identitas; subsampling dan zero-padding saat dimensi berubah | `models/resnet.py`: `BasicBlock._shortcut` |
| Section 3.4, batch normalization | BN setelah setiap konvolusi | `models/resnet.py`: `BasicBlock` dan `CifarResNet` |
| Section 3.4, inisialisasi | Inisialisasi He untuk bobot konvolusi dan classifier | `models/resnet.py`: `CifarResNet.__init__` |
| CIFAR preprocessing | Mengurangi mean per-piksel yang dihitung dari data latih | `train.py`: `compute_pixel_mean`, `make_loaders` |
| CIFAR augmentation | Padding 4 piksel, random crop, dan horizontal flip | `train.py`: `make_loaders` |
| Section 4.2, optimisasi | SGD, momentum 0,9, weight decay 0,0001, batch 128 | `train.py`: `BATCH_SIZE`, `main` |
| Section 4.2, learning-rate schedule | Learning rate turun 10× pada iterasi 32.000 dan 48.000; berhenti pada iterasi 64.000 | `train.py`: `learning_rate`, `main` |
| ResNet-110 warm-up | Mulai pada 0,01 hingga error latih di bawah 80%, kemudian 0,1 | `train.py`: `learning_rate`, `main` |
| Table 6 | Target error CIFAR-10 untuk kedalaman 20, 32, 44, 56, dan 110 | `train.py`: `PAPER_ERRORS`, pelaporan hasil akhir |
| Figure 6 | Kurva loss dan error latih/uji | `train.py`: `save_curves` |
