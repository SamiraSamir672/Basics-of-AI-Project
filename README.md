# Fake News Detection

Binary classification of news articles as **Real (0)** or **Fake (1)**. We compare 6 pretrained Hugging Face models against a TF-IDF + Logistic Regression baseline.

## Dataset
[ISOT Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset), downloaded in the notebooks with `kagglehub`.

- 44,898 articles before cleaning, 38,313 after removing empty and duplicate texts
- Stratified split with seed 42: 26,819 train / 5,747 validation / 5,747 test

## Preprocessing
Only the article text is used. It is lowercased, and HTML, URLs, the Reuters source tag, punctuation and numbers are removed.

## Setup
1. Run `notebooks/data_and_baseline.ipynb` in Google Colab to create the splits.
3. Run any model notebook with a GPU runtime. Update the Google Drive paths if your folders differ.

## Training settings
1 epoch, learning rate 2e-5, weight decay 0.05, maximum length 64 tokens. Decision thresholds: BERT 0.95, DistilBERT 0.90, MiniLM 0.80, ELECTRA 0.07, ALBERT 0.012 (chosen on validation data). RoBERTa and the baseline use 0.5.

## Validation results

| Model | Accuracy | Precision | Recall | F1 | Size (MB) | Inference (ms/sample) |
|---|---|---|---|---|---|---|
| **RoBERTa-base** | **0.9555** | 0.9937 | **0.9076** | **0.9487** | 478.91 | 1.02 |
| BERT-base | 0.9454 | 0.9948 | 0.8842 | 0.9363 | - | - |
| DistilBERT | 0.9361 | 0.9960 | 0.8628 | 0.9246 | 256.11 | 0.55 |
| MiniLM | 0.9297 | 0.9933 | 0.8509 | 0.9166 | 87.34 | 0.60 |
| ELECTRA-small | 0.9038 | 0.9849 | 0.8003 | 0.8831 | 52.39 | 0.60 |
| ALBERT-base | 0.8944 | 0.9242 | 0.8360 | 0.8778 | 46.75 | 2.09 |
| TF-IDF + Logistic Regression | 0.8768 | 0.8903 | 0.8310 | 0.8596 | 0.01 | 0.39 |

Inference times were measured in separate Colab sessions, so they are approximate.

## Test results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **RoBERTa-base** | **0.9499** | 0.9716 | **0.9164** | **0.9432** |
| BERT-base | 0.9436 | 0.9948 | 0.8804 | 0.9341 |
| DistilBERT | 0.9391 | 0.9952 | 0.8701 | 0.9284 |
| MiniLM | 0.9318 | 0.9916 | 0.8570 | 0.9194 |
| ELECTRA-small | 0.9069 | 0.9819 | 0.8099 | 0.8876 |
| ALBERT-base | 0.8932 | 0.9186 | 0.8390 | 0.8770 |
| TF-IDF + Logistic Regression | 0.8681 | 0.8871 | 0.8130 | 0.8484 |


## Which model is best?
**RoBERTa-base** has the highest F1 on both validation and test, but it is the largest model with a measured size. **BERT-base** is a close second. **DistilBERT** is a good trade-off: slightly lower F1, about half the size of RoBERTa and faster. **MiniLM** stays close while being much smaller. **ALBERT** is the smallest transformer but only slightly better than the baseline on validation.

## Evaluation
1- Confusion Matrices

![confusion matrices](Images/confusion_matrices.png)

2- Efficiency Comparison

![efficiency comparison](Images/efficiency_comparison.png)

3- LIME Correct

![Lime Correct](Images/lime_correct.png)

4- LIME Wrong

![Lime Wrong](Images/lime_wrong.png)

5- Metrics Comparison

![Metrics Comparison](Images/metrics_comparison.png)


## Error analysis
Most models have higher precision than recall: they rarely flag real news as fake, but they miss some fake articles. BERT, for example, wrongly flagged 12 real articles and missed 312 fake ones on the test set. On 10 hand-written sentences, RoBERTa got 7 right, including one confident mistake (0.99). This suggests it relies on writing style and does not check facts.


## Team roles

| Name   | Model | Role |
|--------|-------|---|
| Samira | RoBERTa-base | |
| Hagar  | BERT-base | |
| Alaa   | DistilBERT | |
| Arwa   | MiniLM | |
| Zeina  | ELECTRA-small | |
| Aya    | ALBERT-base | |
