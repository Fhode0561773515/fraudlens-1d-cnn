# FraudLens — Grouped 1D CNN

FraudLens is a University of Jeddah deep learning team project for scoring card-not-present transaction fraud. My contribution was developing and evaluating the grouped 1D CNN in PyTorch.

The model used six-transaction windows, two 1D convolution layers, max pooling, and weighted binary cross-entropy. The submission reported a test AUPRC of **0.3308**, the highest among the five models compared, using **4,993 parameters**. The decision threshold was selected on validation data.

## Run the CNN

Use Python with the dependencies listed below and obtain the IEEE-CIS Fraud Detection competition data under its terms. Pass a ZIP containing `train_transaction.csv` at its root.

```bash
python -m pip install -r requirements.txt
python Fahad_CNN_Ablation.py --zip /path/to/transactions.zip --rows 590540 --epochs 10 --seed 42 --device cuda --loss bce --no-dilation --out results_cnn
```

Use `--device cpu` on a machine without CUDA.

The script saves evaluation metrics, precision–recall data, and a PyTorch checkpoint to the output directory.
