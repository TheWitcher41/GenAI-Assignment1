# 🧠 Generative AI - Assignment 1

> Deep Learning implementations for image classification, language modeling, and generative models

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org/)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Question 1: CNN for CIFAR-10](#question-1-cnn-for-cifar-10-classification)
- [Question 2: RNN for Text Generation](#question-2-rnn-for-next-word-prediction)
- [Question 3: PixelRNN Architectures](#question-3-pixelcnn-row-lstm-and-diagonal-bilstm)
- [Setup & Installation](#setup--installation)
- [Results](#results)

---

## Overview

This repository contains implementations of three major deep learning architectures as part of the Generative AI course assignment:

| Question | Model | Dataset | Framework |
|----------|-------|---------|-----------|
| Q1 | Convolutional Neural Network | CIFAR-10 | PyTorch |
| Q2 | LSTM/GRU Recurrent Network | Shakespeare Text | TensorFlow/Keras |
| Q3 | PixelCNN, Row LSTM, Diagonal BiLSTM | CIFAR-10 | PyTorch |

---

## Question 1: CNN for CIFAR-10 Classification

### 📝 Objective
Build and train a CNN model for image classification on the CIFAR-10 dataset loaded from Hugging Face.

### 🏗️ Architecture
- **Convolutional Layers**: Multiple conv blocks with batch normalization and dropout
- **Pooling**: Max pooling for spatial dimension reduction
- **Fully Connected**: Dense layers for final classification
- **Output**: 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck)

### 🔬 Features
- ✅ Custom PyTorch Dataset class with robust error handling
- ✅ Data augmentation (random crops, horizontal flips, normalization)
- ✅ Hyperparameter ablation study (learning rate, batch size, architecture)
- ✅ Early stopping and learning rate scheduling
- ✅ Comprehensive evaluation metrics and confusion matrix
- ✅ Comparison between baseline and optimized models

### 📊 Experiments
- Learning rate comparison: 0.0001, 0.001, 0.01
- Batch size analysis: 16, 32, 64, 128
- Architecture variations with different filter configurations

---

## Question 2: RNN for Next Word Prediction

### 📝 Objective
Train a Recurrent Neural Network on the Shakespeare text dataset for next-word prediction using custom word embeddings.

### 🏗️ Architecture
- **Embedding Layer**: Custom trainable word embeddings
- **Recurrent Layers**: Multi-layer LSTM/GRU with dropout
- **Output**: Dense layer with softmax over vocabulary

### 🔬 Features
- ✅ Text preprocessing and tokenization
- ✅ Custom vocabulary building with frequency-based filtering
- ✅ Configurable sequence length and embedding dimensions
- ✅ LSTM vs GRU comparison
- ✅ Temperature-based text generation
- ✅ Perplexity evaluation

### 📚 Dataset
Shakespeare text corpus from [Hugging Face](https://huggingface.co/datasets/karpathy/tiny_shakespeare)

---

## Question 3: PixelCNN, Row LSTM, and Diagonal BiLSTM

### 📝 Objective
Implement and compare three autoregressive generative models from the PixelRNN paper (van den Oord et al., 2016).

### 🏗️ Architectures

#### 1. PixelCNN
- Fully convolutional with masked convolutions
- **Mask A**: First layer (excludes current pixel)
- **Mask B**: Subsequent layers (includes current pixel)
- Proper RGB channel dependency handling

#### 2. Row LSTM
- Processes images row by row
- Captures horizontal dependencies efficiently
- Uses 1D LSTM cells along each row

#### 3. Diagonal BiLSTM
- Bidirectional processing along image diagonals
- **Skewing operation**: Transforms image for diagonal processing
- **Unskewing operation**: Recovers original spatial structure
- Captures both forward and backward context

### 🔬 Features
- ✅ Masked convolution implementation (Type A & B)
- ✅ Autoregressive image generation
- ✅ Negative log-likelihood loss (bits per dimension)
- ✅ Model comparison and visualization
- ✅ Generated sample visualization

---

## Setup & Installation

### Prerequisites
```bash
Python >= 3.8
CUDA-capable GPU (recommended)
```

### Install Dependencies
```bash
pip install torch torchvision
pip install tensorflow
pip install pandas numpy matplotlib seaborn
pip install scikit-learn
pip install datasets  # Hugging Face datasets
pip install tqdm
```

### Running the Notebooks
```bash
# Clone the repository
git clone https://github.com/TheWitcher41/GenAI-Assignment1.git
cd GenAI-Assignment1

# Launch Jupyter
jupyter notebook
```

---

## Results

### Question 1: CIFAR-10 Classification
| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Baseline CNN | ~70% | ~0.70 | ~0.70 | ~0.70 |
| Optimized CNN | ~85%+ | ~0.85 | ~0.85 | ~0.85 |

### Question 2: Shakespeare Text Generation
- Successfully generates Shakespeare-style text
- Perplexity improves with training epochs
- LSTM slightly outperforms GRU for this task

### Question 3: PixelRNN Comparison
| Model | Bits/Dim | Training Time |
|-------|----------|---------------|
| PixelCNN | ~3.5 | Fastest |
| Row LSTM | ~3.3 | Moderate |
| Diagonal BiLSTM | ~3.1 | Slowest |

---

## 📁 Project Structure
```
├── Ques1.ipynb          # CNN for CIFAR-10
├── Ques2.ipynb          # RNN for Shakespeare
├── Ques3.ipynb          # PixelRNN implementations
├── prompts.txt          # Development prompts used
└── README.md            # This file
```

---

## 📚 References

1. [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
2. [Pixel Recurrent Neural Networks](https://arxiv.org/abs/1601.06759) - van den Oord et al., 2016
3. [CIFAR-10 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
4. [Tiny Shakespeare Dataset](https://huggingface.co/datasets/karpathy/tiny_shakespeare)

---

## 👤 Author

**Student ID**: 21i2508

---

## 📄 License

This project is for educational purposes as part of the Generative AI course.
