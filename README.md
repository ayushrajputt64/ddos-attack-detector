# DDoS Attack Detector

ML-based DDoS attack detection system trained on the CIC-DDoS2019 dataset — 
the industry standard benchmark used in cybersecurity research papers.

## Results

| Metric         | Score  |
|----------------|--------|
| Accuracy       | 99.86% |
| Precision      | 1.00   |
| Recall         | 1.00   |
| F1 Score       | 1.00   |

Tested on 718 balanced samples across 3 DDoS attack types.

## Attack types covered

- DrDoS_DNS — DNS amplification attacks
- Syn — SYN flood attacks  
- UDPLag — UDP lag attacks

## How it works

1. Loads and combines 3 CSV files from CIC-DDoS2019 (Canadian Institute for Cybersecurity)
2. Cleans real-world messy data — removes infinite values, nulls, non-numeric columns
3. Balances classes to avoid biased model (attack vs benign resampling)
4. Trains Random Forest classifier across 82 network flow features
5. Evaluates with precision, recall, F1 and generates 3 visualizations

## Key insight

The model identified flow-based features like packet length and byte rates as 
the strongest DDoS signals — consistent with how enterprise firewalls detect volumetric attacks.

## Tech stack

Python, Pandas, Scikit-learn, Matplotlib, Seaborn
Dataset: CIC-DDoS2019 — https://www.unb.ca/cic/datasets/ddos-2019.html

## Output charts

![Confusion Matrix](confusion_matrix.png)
![Feature Importance](feature_importance.png)
![Attack Distribution](attack_distribution.png)

## Run it yourself

pip install pandas scikit-learn matplotlib seaborn
python ddos_detector.py