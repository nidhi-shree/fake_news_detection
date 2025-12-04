
# Fake News Detection using DistilBERT and Transfer Learning

![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)
![Library](https://img.shields.io/badge/lib-HuggingFace%20Transformers-yellow)
![Framework](https://img.shields.io/badge/framework-PyTorch-red)


## 📖 Summary
The proliferation of misinformation ("fake news") on digital platforms poses a significant challenge to society. This project utilizes state-of-the-art Natural Language Processing (NLP) techniques to automate the detection of deceptive news articles.

By fine-tuning a pre-trained **DistilBERT** model, this system achieves **99.72% accuracy** on benchmark datasets. The project demonstrates the effectiveness of Transfer Learning in classifying long-form text sequences with high computational efficiency.

---

## 📂 Dataset Information
The model was trained on a robust corpus aggregated from two distinct Kaggle sources to ensure linguistic diversity and reduce domain-specific overfitting.

### 1. Fake and Real News Dataset
* **Source:** [Clément Bisaillon (Kaggle)](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
* **Volume:** ~45,000 articles.
* **Composition:** Balanced dataset containing political and world news. Real news was scraped from Reuters; fake news was aggregated from flagged misinformation sites.

### 2. Fake News Detection Dataset
* **Source:** [jruvika (Kaggle)](https://www.kaggle.com/datasets/jruvika/fake-news-detection)
* **Volume:** ~4,000 items.
* **Contribution:** Adds variability to the training data, helping the model generalize better across different writing styles.

**Data Preprocessing Pipeline:**
1. Text cleaning (removal of special characters, URLs).
2. Tokenization using `DistilBertTokenizer` (WordPiece algorithm).
3. Sequence padding/truncation to handle variable text lengths.

---

## 🏗️ Model Architecture

### Why DistilBERT?
We utilized **DistilBERT** (`distilbert-base-uncased`), a distilled version of the BERT (Bidirectional Encoder Representations from Transformers) model.

* **Performance:** Retains 97% of BERT's performance.
* **Efficiency:** 40% fewer parameters and 60% faster inference speed.
* **Mechanism:** Uses self-attention mechanisms to understand the context of words in relation to all other words in the sentence (bidirectional context).

---

## 📊 Training Analysis & Results

The model was fine-tuned for **3 epochs** using a GPU environment. Below are the specific training metrics:

| Epoch | Training Loss | Validation Loss | Accuracy |
| :--- | :--- | :--- | :--- |
| **1** | 0.003900 | 0.017249 | 99.61% |
| **2** | 0.000000 | **0.015681** | **99.72%** |
| **3** | 0.000500 | 0.017412 | 99.74% |

### Critical Analysis
1. **Rapid Convergence:** The Training Loss dropped to nearly `0.000` by the second epoch, indicating the model learned the feature space extremely quickly.
2. **Overfitting Warning:** While Epoch 3 had the highest accuracy (99.74%), the **Validation Loss increased** from `0.015` (Epoch 2) to `0.017` (Epoch 3).
3. **Optimal Checkpoint:** Based on the loss metrics, **Epoch 2** is the most robust version of the model. It provides the best balance between accuracy and generalization.

---

## 🛠️ Installation & Setup

### Prerequisites
* Python 3.8 or higher
* CUDA-enabled GPU (recommended for training)

### Step 1: Clone the Repository
```bash
git clone https://github.com/nidhi-shree/fake_news_detection.git
cd fake_news_detection
````

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

*Key libraries included:* `transformers`, `torch`, `scikit-learn`, `pandas`, `numpy`.

-----

## 🚀 Usage

### 1\. Training the Model

To reproduce the training results using the notebook:

1.  Place the dataset CSV files in the `data/` directory.
2.  Launch Jupyter Lab/Notebook:
    ```bash
    jupyter notebook notebooks/fake_news_detection.ipynb
    ```
3.  Run all cells.

### 2\. Inference (Testing)

You can use the saved model to classify new text strings.

```python
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import torch

# Load the model (ensure path points to Epoch 2 checkpoint)
model_path = './models/checkpoint-epoch-2'
tokenizer = DistilBertTokenizer.from_pretrained(model_path)
model = DistilBertForSequenceClassification.from_pretrained(model_path)

def predict_news(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    prediction = torch.argmax(logits, dim=-1).item()
    return "Fake News" if prediction == 1 else "Real News"

# Example
sample_text = "The earth is actually a flat disk supported by four elephants."
print(predict_news(sample_text))
```

-----

## 📂 Project Structure

```text
├── backend/                # Flask Application
│   ├── app.py              # Main entry point
│   ├── config.py           # Configuration (Environment variables)
│   ├── modules/            # Inference logic & explainability
│   └── templates/          # HTML Frontend
├── data/                   # Raw CSV datasets
├── models/                 # Saved model checkpoints
├── notebooks/              # Jupyter Notebooks
│   ├── fake_news_detection.ipynb   # Model training & analysis
│   └── README.md           # Notebook documentation
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

-----

## ✨ Key Features
* **High Accuracy:** ~99.7% accuracy on test data using DistilBERT.
* **Explainable AI (XAI):** Unlike standard black-box models, this system provides transparency using:
    * **LIME (Local Interpretable Model-agnostic Explanations):** Highlights specific words that influenced the prediction.
    * **Attention Maps:** Visualizes which parts of the sentence the model focused on.
* **User Interface:** A Flask-based web application for real-time inference.
-----

## 🔮 Future Scope
* **Chrome Extension:** Developing a browser plugin to flag fake news directly on social media feeds.
* **Real-time URL Scraping:** allowing users to paste a URL instead of the full text.
* **Multimodal Detection:** Analyzing images and video deepfakes alongside text for better accuracy.
-----

## 🤝 Acknowledgements

  * **Kaggle** for providing the platform and data hosting.
  * **Hugging Face** for the Transformers library.
  * **Dataset Authors:** Clément Bisaillon and Jruvika.

-----
**Author:** Nidhishree N

-----
