# Topic Analysis of Review Data (K8 Reviews – Lenovo budget smartphone)

NLP course-end project: find the topics customers discuss in Amazon reviews, using POS tagging and LDA.

## Files
- `Topic_Analysis_Review_Data.ipynb` – executed notebook (cleaning, noun-only POS filter, LDA with 12 topics, optimal-k sweep, business table).
- `1671107589_course_end_project_04_review_project_anlaysis.pdf`, `Datasets.zip`, screenshot – supplied files (unchanged).
- `1580822109_1570782847_proj1.zip` – dataset archive downloaded from the LMS (course "Natural Language Processing", dataset link).
- `data/K8 Reviews v0.2.csv` – extracted from the archive (14,675 reviews; columns `sentiment`, `review`).
- `figures/` – plots saved by the notebook.

## Data
- 14,675 reviews, no missing values, 1,639 exact duplicates (kept and documented).
- `sentiment`: 0 = positive (7,712), 1 = negative (6,963). Binary only, so the rating-prediction goal is **not** performed.

## Method
1. Lowercase; tokenise with NLTK `word_tokenize`; POS-tag with NLTK's tagger.
2. Keep noun tags only: NN, NNS, NNP, NNPS.
3. Lemmatise with NLTK WordNet lemmatiser (no POS tag passed); remove stopwords, punctuation and tokens shorter than 2 letters.
4. Drop reviews with no nouns left (13,363 documents kept); dictionary filter: no_below=5, no_above=0.5 → 1,136 terms.
5. LDA (gensim, random_state=42, 15 passes), c_v coherence.

## Results
- **12 topics:** c_v = 0.521. The most similar pairs are battery-related (Topics 1 & 8, cosine 0.50; Topics 0 & 1, 0.46), so battery concerns are grouped for the business view.
- **Optimal k by c_v** (k = 4, 6, 8, 10, 12, 14, 16, 18, 20): k = 4 gives the highest coherence, c_v = 0.613; k = 8 is next at 0.574.
- **Final 4-topic model** – business names (manual interpretation of the top terms):

| Topic | Business name | Top 10 terms |
|---|---|---|
| 0 | Camera, display and multimedia | camera, quality, feature, mode, display, sound, processor, video, music, speed |
| 1 | Value for money and handset accessories | money, waste, sim, value, superb, handset, smartphone, card, jio, headphone |
| 2 | Battery life, performance and pricing | phone, battery, product, problem, mobile, issue, time, price, day, performance |
| 3 | Lenovo service, screen and call quality | note, lenovo, k8, screen, service, call, option, speaker, customer, glass |

## Limitations
- c_v around 0.5–0.6 is moderate; topics are interpretable but overlap.
- Exact duplicate reviews may over-weight repeated phrases.
- Stemming-free lemmatisation without POS may leave some noun/verb ambiguity.
- Topic names are a manual reading of the terms, not an automatic label.

## Run
Requires Python 3.12 (gensim has no wheel for Python 3.14 here):
```bash
source ~/.venvs/nlp312/bin/activate
pip install gensim nltk pandas numpy matplotlib seaborn scikit-learn nbconvert ipykernel
jupyter nbconvert --to notebook --execute --inplace Topic_Analysis_Review_Data.ipynb
```
