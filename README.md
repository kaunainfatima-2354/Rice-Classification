# Rice-Classification

## Overview

This project builds a simple neural network using PyTorch to classify rice samples based on their physical characteristics. It demonstrates a complete machine learning workflow including data preprocessing, training, validation, testing, and prediction.

## Features

* Data cleaning and normalization
* Train/Validation/Test split
* Custom PyTorch Dataset and DataLoader
* Neural network for binary classification
* Training and validation tracking
* Accuracy and loss visualization
* Manual prediction example

## Dataset

The model uses `riceClassification.csv`, which contains numerical features such as:

* Area
* MajorAxisLength
* MinorAxisLength
* Eccentricity
* ConvexArea
* EquivDiameter
* Extent
* Perimeter
* Roundness
* AspectRatio

The final column is used as the target label.

## Model Architecture

* Input layer → 10 hidden neurons
* Output layer → 1 neuron
* Sigmoid activation (binary classification)
* Loss: Binary Cross Entropy
* Optimizer: Adam

## Training

The model is trained for 10 epochs with:

* Batch size: 8
* Learning rate: 0.001

Training and validation accuracy/loss are plotted after training.

## Results

The model outputs classification accuracy on the test dataset and visualizes:

* Training vs Validation Loss
* Training vs Validation Accuracy

## How to Run

1. Install dependencies:

```
pip install torch pandas numpy matplotlib scikit-learn torchsummary
```

2. Place `riceClassification.csv` in the project folder.

3. Run the notebook or script.

## Example Prediction

The project also includes a manual prediction section where normalized feature values are passed to the trained model to classify a rice sample.

## Purpose

This project is designed as a beginner-friendly example of building an end-to-end deep learning classification pipeline using PyTorch.
