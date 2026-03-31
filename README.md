# Rice-Classification

## Overview

This project builds a simple neural network using PyTorch to classify rice samples based on their physical characteristics. It also includes a Gradio web interface for real-time predictions. The project demonstrates a complete machine learning workflow including preprocessing, training, saving the model, and deploying it for user input.

## Features

* Data cleaning and normalization
* Neural network for binary classification
* Model saving and loading (`model.pth`)
* Interactive Gradio web interface
* Real-time prediction from user inputs
* Lightweight deployment-ready structure

## Dataset

The model uses `riceClassification.csv`, which contains numerical features such as:

* Area
* Perimeter
* MajorAxisLength
* MinorAxisLength
* Eccentricity
* ConvexArea
* Extent

The final column is used as the target label.

## Model Architecture

* Input layer → 7 features
* Hidden layer → 16 neurons
* ReLU activation
* Output layer → 1 neuron
* Sigmoid activation (binary classification)
* Loss: Binary Cross Entropy
* Optimizer: Adam

## Training

The model is trained using normalized feature values.  
After training, the model weights are saved as `model.pth` and loaded in `app.py` for inference.

## Results

The model outputs a probability score indicating the predicted class.  
Predictions are served through a Gradio interface with 7 numerical input fields.

## How to Run

1. Install dependencies:

```

pip install -r requirements.txt

```

2. Make sure the following files are in the project folder:

```

riceClassification.csv
model.pth
app.py

```

3. Run the app:

```

python tabular-classification/app.py

```

4. Open the local URL shown in the terminal.

## Example Prediction

Enter the 7 numerical rice features in the UI and the model returns a probability score representing the classification.

## Purpose

This project is designed as a beginner-friendly example of building an end-to-end deep learning classification pipeline using PyTorch and deploying it with a simple web interface.
