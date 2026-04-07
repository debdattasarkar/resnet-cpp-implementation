# CIFAR-10 ResNet Activation Comparison in C++

A small C++ project that builds a simple **ResNet-style neural network** with **LibTorch**, loads **CIFAR-10** from the official binary files, and compares different activation functions (`relu`, `selu`, `tanh`, `sigmoid`) across training epochs.

## What this project does

- loads CIFAR-10 binary data
- builds a small ResNet for image classification
- swaps the activation function while keeping the rest of the model the same
- trains each version for several epochs
- evaluates test loss and test accuracy after each epoch
- writes results to a CSV file for plotting

---

## Project structure

```text
resnet-cpp-implementation/
├── CMakeLists.txt
├── main.cpp
├── build/
└── data/
    └── cifar-10-batches-bin/
        ├── data_batch_1.bin
        ├── data_batch_2.bin
        ├── data_batch_3.bin
        ├── data_batch_4.bin
        ├── data_batch_5.bin
        └── test_batch.bin
```

---

## Requirements

- C++17 compiler
- CMake
- Python with `torch` installed
- LibTorch via the PyTorch Python package
- CIFAR-10 binary dataset

---

## 1. Download CIFAR-10

From the project root:

```bash
mkdir -p data
cd data
curl -L -O https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz
tar -xzf cifar-10-binary.tar.gz
cd ..
```

Check that this folder exists:

```bash
ls data/cifar-10-batches-bin
```

---

## 2. Configure and build

From the project root:

```bash
rm -rf CMakeCache.txt CMakeFiles Makefile cmake_install.cmake build
mkdir build
cmake -S . -B build -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build build --config Release
```

If your system uses `python3`, replace `python` with `python3`.

---

## 3. Run

From the project root:

```bash
./build/cifar_resnet_activations
```

---

## Output

The program prints per-epoch results like:

```text
=== Activation: relu ===
epoch 1 | train_loss = ... | test_loss = ... | test_acc = ...
epoch 2 | train_loss = ... | test_loss = ... | test_acc = ...
```

It also saves:

```text
resnet_cifar10_activation_compare.csv
```

with rows like:

```text
activation,epoch,train_loss,test_loss,test_accuracy
relu,1,1.42,1.18,0.58
relu,2,1.00,0.91,0.67
```

---

## How `main.cpp` works

### 1. Activation selection

An enum stores the activation choice:

- `ReLU`
- `SELU`
- `Tanh`
- `Sigmoid`

A helper function applies the selected activation to tensors.

### 2. CIFAR-10 loading

The code reads the CIFAR-10 binary files directly.

Each sample contains:

- 1 byte: label
- 3072 bytes: image (`32 x 32 x 3`)

The loader converts them into:

- `images`: tensor of shape `[N, 3, 32, 32]`
- `labels`: tensor of shape `[N]`

### 3. Residual block

Each residual block does:

1. convolution
2. batch normalization
3. activation
4. convolution
5. batch normalization
6. add the shortcut connection
7. activation again

If the tensor shape changes, a `1x1` projection convolution is used on the shortcut path.

### 4. ResNet model

The network is:

```text
Input (3x32x32)
-> stem conv
-> residual stage 1
-> residual stage 2
-> residual stage 3
-> global average pooling
-> fully connected layer
-> 10 output classes
```

### 5. Training

For each batch, the code does:

```text
forward pass
-> cross-entropy loss
-> backward pass
-> optimizer step
```

Training uses SGD.

### 6. Evaluation

After each epoch, the model runs on the test set and computes:

- average test loss
- test accuracy

### 7. Activation comparison

The program loops through:

- `relu`
- `selu`
- `tanh`
- `sigmoid`

For each one, it creates a fresh model and trains it for the same number of epochs so the comparison stays fair.

---

## Troubleshooting

### `cmake: command not found`
Install CMake first.

### `zsh: no such file or directory: ./cifar_resnet_activations`
Run it from the project root with:

```bash
./build/cifar_resnet_activations
```

### CIFAR files not found
Make sure these exist:

```text
data/cifar-10-batches-bin/data_batch_1.bin
...
data/cifar-10-batches-bin/test_batch.bin
```

---

## Summary

This project is a compact C++ ResNet example using LibTorch that compares activation functions on CIFAR-10 and records loss and accuracy per epoch.
