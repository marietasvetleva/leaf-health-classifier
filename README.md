# Leaf Health Classification – Machine Learning & Explainable AI

## Project Overview

This project was developed as part of a technical assignment for Code for Good, following an internship interview.

The goal of this project was to develop a machine learning model capable of classifying an image of a leaf as either healthy or diseased.

In addition to image classification, I implemented Explainable AI using Grad-CAM to visualise the regions of an image that contribute to the model's predictions. This allowed me to better understand the model's decision-making process and investigate both correct and incorrect classifications.

## Project Goals

- Explore and understand the provided image dataset.
- Develop a CNN for healthy and diseased leaf classification.
- Investigate suitable image preprocessing techniques.
- Optimise and evaluate model performance.
- Investigate misclassification patterns.
- Visualise the regions of interest influencing predictions.
- Develop a reusable prediction pipeline combining image classification and model explainability.

## Dataset

The dataset used for this project is [Leaves: Healthy or Diseased](https://www.kaggle.com/datasets/prasanshasatpathy/leaves-healthy-or-diseased), available on Kaggle.

The dataset contains 4,502 RGB images belonging to two classes:

| Class | Number of Images |
|---|---:|
| Healthy | 2,277 |
| Diseased | 2,225 |
| Total | 4,502 |

The original images have a resolution of 6000 × 4000 pixels.

The dataset was divided using stratified sampling to preserve the class distribution across the three subsets.

| Dataset | Images | Percentage |
|---|---:|---:|
| Training | 3,151 | 70% |
| Validation | 675 | 15% |
| Testing | 676 | 15% |

The original dataset is not included in this repository due to its size. However, the dataset splits are provided to support reproducibility.

## Project Approach

The project was developed through seven stages:

| Stage | Description |
|---|---|
| Exploratory Data Analysis | Investigation of dataset quality, class distribution and image characteristics. |
| Data Preparation | Label encoding, stratified splitting and data leakage prevention checks. |
| Image Preprocessing | Resolution investigation, pixel normalisation, data augmentation and preprocessing pipeline development. |
| Model Development | Model research, CNN architecture design, training and validation analysis. |
| Model Optimisation | Learning rate adjustment and classification threshold optimisation. |
| Model Evaluation | Final test performance, confusion matrix and misclassification analysis. |
| Model Explainability | Grad-CAM implementation and investigation of correct and incorrect predictions. |

Each stage is documented in a separate Jupyter notebook, including the reasoning behind technical decisions, experiments, findings and conclusions.

## Model Architecture

I developed a custom Convolutional Neural Network (CNN) from scratch to better understand how image classification models learn and extract visual features.

The architecture consists of:

- Input resolution of 384 × 256 pixels (RGB).
- Three convolutional layers with 32, 64 and 128 filters.
- ReLU activation functions.
- Max pooling layers.
- Global Average Pooling.
- A sigmoid output layer for binary classification.

The model contains 93,377 trainable parameters.

The final model was selected after continued training with a reduced learning rate and classification threshold optimisation using the validation dataset.

## Model Performance

The final model uses a classification threshold of 0.44, selected based on validation F1-score.

### Validation Performance Comparison

| Metric | Baseline CNN | Final CNN |
|---|---:|---:|
| Accuracy | 83.26% | 83.85% |
| Precision | 86.23% | 80.82% |
| Recall | 78.74% | 88.32% |
| F1-score | 82.31% | 84.41% |
| ROC-AUC | 0.9170 | 0.9191 |

The optimisation improved recall and F1-score while reducing precision, allowing the model to identify more diseased leaves at the cost of additional false positives.

### Final Test Performance

The final model was evaluated on 676 previously unseen test images.

| Metric | Result |
|---|---:|
| Accuracy | 80.47% |
| Precision | 77.01% |
| Recall | 86.23% |
| F1-score | 81.36% |
| ROC-AUC | 0.8951 |

The model correctly classified 544 out of 676 test images.

## Explainable AI – Grad-CAM

Gradient-weighted Class Activation Mapping (Grad-CAM) was implemented to visualise the image regions contributing to the model's predictions.

The explainability analysis revealed that:

- Correct diseased predictions often highlighted visible spots, discolouration and raised abnormalities.
- Correct healthy predictions primarily highlighted larger areas of the leaf surface.
- Some incorrect diseased predictions focused on natural structures such as veins and stems.
- Some incorrect healthy predictions focused on healthy-looking regions despite visible disease symptoms.

These findings provided insights into the model's behaviour and potential limitations.

Grad-CAM is intended to support model interpretability rather than provide precise disease localisation.

## Final Prediction Pipeline

The final prediction pipeline combines image preprocessing, classification and Grad-CAM into a reusable Python application.

The pipeline accepts an individual JPG or JPEG leaf image and returns:

- A classification indicating whether the leaf is healthy or diseased.
- A disease prediction score.
- A Grad-CAM heatmap.
- A heatmap overlay highlighting influential image regions.

### Example Prediction

![Example prediction](Outputs/prediction.png)

## Installation and Usage
Installation and Usage

1. Clone the repository

git clone https://github.com/marietasvetleva/leaf-health-classifier.git
cd leaf-health-classifier

2. Install the dependencies

pip install -r requirements.txt

3. Run the prediction pipeline

python -m src.predict "path/to/leaf.JPG"

The prediction results will be displayed in the terminal, and the visualisation will be saved to:

Outputs/prediction.png

## Technologies Used:

Python

TensorFlow and Keras

NumPy

Pandas

Scikit-learn

Matplotlib

Seaborn

Pillow

Jupyter Notebook

GitHub

## Limitations and Future Improvements

Although the model achieved promising results, several limitations were identified:

* Natural leaf structures may be incorrectly interpreted as disease symptoms.


* Small or subtle disease symptoms may be difficult to detect.


* Image resizing may reduce the visibility of fine disease characteristics.



* Grad-CAM provides qualitative explanations rather than precise disease localisation.

Future improvements could include investigating transfer learning, higher input resolutions and more diverse training images.

## About the Author

Marieta Svetleva

Fontys University of Applied Sciences

I am interested in Artificial Intelligence, Machine Learning and their application to real-world problems.

This project was my first computer vision project and provided me with an opportunity to develop my technical skills in image preprocessing, neural networks, image classification and Explainable AI.

The project was developed as part of the recruitment process for an internship at Code for Good, allowing me to demonstrate my technical knowledge, analytical thinking, independent learning and problem-solving skills.