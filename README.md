# Fraud Detection Using AutoEncoder (PyOD)

## Author
Anusha Pittala  
MSCS-633 Advanced Artificial Intelligence  
University of the Cumberlands  

---

## Project Description
This project implements a fraud detection system using an AutoEncoder model from the PyOD library. The model is trained on anonymized credit card transaction data to detect fraudulent activities based on reconstruction errors.

---

## Dataset
Kaggle Credit Card Fraud Detection Dataset  
Source: https://www.kaggle.com/mlg-ulb/creditcardfraud

---

## Technologies Used
- Python 3.11
- PyOD
- PyTorch
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

---

## Project Structure
fraud_pyod_autoencoder/
│
├── src/
│ └── train_autoencoder.py
├── data/
│ └── creditcard.csv
├── outputs/
│ ├── anomaly_scores.csv
│ ├── score_histogram.png
│ └── manifest.json
├── docs/
│ └── output_screenshot.png
├── requirements.txt
└── README.md


---

## Steps to Run

1. Create virtual environment
2. Activate environment
3. Install dependencies
4. Run training script

```bash
pip install -r requirements.txt
python src/train_autoencoder.py