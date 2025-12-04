# Model Training Analysis & Results

## Project Overview
This project involves fine-tuning a **DistilBERT** model for classification. The model demonstrates extremely rapid convergence, achieving near-perfect accuracy (>99.6%) within just the first epoch.

## Datasets
The model was trained using a combination of the following public datasets from Kaggle:

1. [**Fake and Real News Dataset**](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) by Clément Bisaillon
   * Contains ~45k articles classified as "Fake" or "True".

2. [**Fake News Detection**](https://www.kaggle.com/datasets/jruvika/fake-news-detection) by jruvika
   * Contains ~4k items categorized into true/fake classes.

Combining these sources helps improve model robustness by exposing it to different writing styles and news topics.

## Performance Metrics
The model was trained for **3 epochs**. Below is the detailed breakdown of the training logs:

| Epoch | Training Loss | Validation Loss | Accuracy |
| :--- | :--- | :--- | :--- |
| **1** | 0.003900 | 0.017249 | 99.61% |
| **2** | 0.000000 | **0.015681** | 99.72% |
| **3** | 0.000500 | 0.017412 | **99.74%** |

## Key Insights & Analysis

### 1. Rapid Convergence
The model reached effectively **0.0 training loss** by Epoch 2. This indicates that the DistilBERT architecture is more than sufficient (possibly even over-parameterized) for the complexity of this dataset. It learned the training data perfectly very quickly.

### 2. Optimal Model Checkpoint (Epoch 2)
While Epoch 3 delivered the highest raw accuracy (99.74%), **Epoch 2 is likely the most robust model checkpoint**.
* **Epoch 2 Validation Loss:** 0.015681 (Lowest)
* **Epoch 3 Validation Loss:** 0.017412 (Rising)

The slight increase in validation loss at Epoch 3, despite the tiny accuracy gain, suggests the beginning of **overfitting**. The model started memorizing noise in the training set rather than learning generalizable features.

## Recommendations
* **Checkpoint Selection:** For deployment or testing on unseen data, use the weights saved at **Epoch 2**.
* **Future Training:** If retraining on similar data, max epochs should be capped at 2 or 3.
* **Data Leakage Check:** An accuracy of 99.7% is exceptionally high. Ensure that there is no overlap between the training and validation splits to verify these results are genuine.

## Requirements
* Python 3.x
* Hugging Face Transformers
* PyTorch or TensorFlow
* Scikit-learn (for metrics calculation)

## Usage
1. Open the notebook `fake_news_detection.ipynb`
2. Ensure the datasets are mounted/downloaded in the correct directory.
3. Run all cells to reproduce the training loop.