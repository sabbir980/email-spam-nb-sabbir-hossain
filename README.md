# Email Spam Classifier

**Author:** Md Sabbir Hossain  
**Project:** 3 — Naive Bayes and Text Classification

This project classifies email bodies as legitimate (ham) or spam. It compares three types of Naive Bayes using four different feature representations.

## Dataset

- Kaggle: [Emails for spam or ham classification — SpamAssassin](https://www.kaggle.com/datasets/bayes2003/emails-for-spam-or-ham-classification-spamassassin)
- Original source: [Apache SpamAssassin Public Mail Corpus](https://spamassassin.apache.org/old/publiccorpus/)
- File: `email_text.csv`; labels: `0 = Ham`, `1 = Spam`.
- The project brief identifies the dataset licence as Apache 2.0; original email messages remain copyrighted by their senders. The dataset and full email bodies are not included in this repository.

The CSV contains 5,640 emails (4,072 ham and 1,568 spam), with no missing values, invalid labels or exact duplicate texts. Five repeated cleaned spam messages were removed, leaving 5,635 emails.

## Method

1. Check dataset quality and explore the class distribution, email lengths, word counts, common words and number/URL tokens.
2. Convert to lowercase, replace digits with `escapenumber`, remove punctuation, tokenize and remove common stopwords while retaining negations and URL tokens.
3. Use a stratified 80/20 split with seed 42 (4,508 training and 1,127 test emails). Check that cleaned texts do not overlap between sets.
4. Fit the vectorizers inside training pipelines and compare four experiments: MultinomialNB with counts, MultinomialNB with TF-IDF, BernoulliNB with binary word presence and GaussianNB with nine numerical features. Use three-fold stratified cross-validation on training data to select the demo model by spam F1.
5. Evaluate all models on the same held-out test set using classification metrics, confusion matrices, ROC and precision-recall curves. Test the fitted model with hypothetical messages.

The text models use unigram features, `min_df=2`, a maximum vocabulary of 20,000 and Laplace smoothing (`alpha=1`). GaussianNB uses log-transformed numerical features where appropriate.

## Results

These values are from the saved Kaggle execution of `project-3.ipynb`. Precision, recall and F1 refer to the spam class.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|
| MultinomialNB + Count | 0.9698 | 0.9761 | 0.9137 | 0.9439 | 0.9834 | 0.9702 |
| MultinomialNB + TF-IDF | 0.9547 | 1.0000 | 0.8371 | 0.9113 | 0.9964 | 0.9914 |
| BernoulliNB + Binary | 0.9441 | 0.9562 | 0.8371 | 0.8927 | 0.9917 | 0.9673 |
| GaussianNB + Numeric | 0.6823 | 0.3620 | 0.1885 | 0.2479 | 0.6078 | 0.3761 |

MultinomialNB with word counts was selected using training cross-validation (mean F1 = 0.9564). It achieved 96.98% test accuracy and 94.39% spam F1, compared with 72.23% accuracy for an always-ham baseline. It correctly classified 807 ham and 286 spam emails, with 7 false positives and 27 false negatives. TF-IDF produced zero false positives but missed 51 spam emails. GaussianNB performed poorly with the selected numerical features.

## How to run

### On Kaggle

1. Create a Kaggle notebook and import `project-3.ipynb`.
2. Use **Add Input** to attach the Kaggle dataset linked above.
3. Select CPU (no accelerator required) and run all cells. The notebook detects `email_text.csv` under `/kaggle/input`.
4. After training, try `predict_email("Please review the report before tomorrow's meeting.")` in a new cell.

### Locally

1. Download the dataset from the link above. Extract `email_text.csv` next to the notebook (or place it in `data/email_text.csv`).
2. Install the required packages in a Python environment:
   ```bash
   python -m pip install -r requirements.txt
   jupyter notebook
   ```
3. Open `project-3.ipynb` and restart the kernel and run all cells.

The saved run reports Python 3.13.18, pandas 2.3.3 and scikit-learn 1.6.1. The requirements file pins the two reported package versions and uses compatible version ranges for other dependencies. Exact scores may vary with package versions. No GPU is required.

## Repository files

- `project-3.ipynb` — executed notebook with code, plots and results.
- `Project_Summary.pdf` — one-page project summary.
- `requirements.txt` — Python dependencies.
- `.gitignore` — excludes local data and generated files.

## Limitations and responsible use

The corpus was collected in 2002–2005, and the class distribution is imbalanced. Words in emails are not conditionally independent, and no external or modern-email validation was performed. The classifier is for coursework only. Keep `SHOW_PRIVATE_TEXT = False` when sharing the notebook; do not publish original message bodies or connect this model to a live mailbox.
