# Home Goods Product Search & Similar Products (WANDS)

A small product search and "similar products" project built on **WANDS (Wayfair ANnotation Dataset)**, Wayfair's public product search relevance dataset. I compare three retrieval methods (TF-IDF, sentence embeddings, and a hybrid of the two), evaluate them with NDCG@10 on held-out queries, and wrap the best one in a Gradio demo.

> This is a personal project built on a public benchmark dataset. It is not affiliated with or used by Wayfair.

![UI overview](images/00_ui_overview.png)

## Results

Evaluated on 144 held-out queries (30% of the 480 WANDS queries). Each query is ranked against the full catalog of 42,994 products. Metric: **NDCG@10** (Exact = 2, Partial = 1, Irrelevant/unlabeled = 0).

| Method | NDCG@10 (test) |
|---|---|
| TF-IDF (unigrams + bigrams) | 0.631 |
| Sentence embeddings (all-MiniLM-L6-v2) | 0.671 |
| **Hybrid (0.8 x embeddings + 0.2 x TF-IDF)** | **0.729** |

The hybrid weight (alpha = 0.8) was chosen on a separate dev split (70% of queries), then evaluated once on the test split, so the reported numbers are not tuned on test queries.

## Approach

1. **Text per product:** `name. category hierarchy. description. features`. Name and category come first because the embedding model truncates at 256 tokens.
2. **TF-IDF baseline:** scikit-learn, English stop words, 1-2 grams, sublinear tf.
3. **Embeddings:** `all-MiniLM-L6-v2` (sentence-transformers), normalized, cosine similarity.
4. **Hybrid:** min-max normalize both score vectors per query, then mix with weight alpha.
5. **Evaluation:** NDCG@10 per query, averaged. Dev/test split by query (seed 42).
6. **Demo:** Gradio app with a Search tab (choose TF-IDF / Embeddings / Hybrid) and a Similar products tab (embedding nearest neighbours).

## Data observations

- 42,994 products, 480 queries, 233,448 labels (Exact 11%, Partial 63%, Irrelevant 26%).
- Missing values: description ~14%, category hierarchy ~3.6%, ratings ~22%. Ratings are not used.
- Descriptions are short (median 65 words); `product_features` is the longest field (median 112 words).
- Queries are short (average 3.4 words) and often attribute-heavy ("turquoise pillows").
- Labels are subjective. For example, for "salon chair", a waiting-room chair with a wood frame is labeled Exact while a near-identical one with a metal frame is Irrelevant.

## Demo examples

**Good: "turquoise pillows"** - almost all results are accent pillows with "turquoise" in the name.

![turquoise pillows](images/01_search_turquoise_pillows.png)

**Good: "king poster bed"** - all top-10 results are four-poster beds. Size is not strictly enforced: only some results say "king" and rank 9 is a queen bed.

![king poster bed](images/02_search_king_poster_bed.png)

**Similar products** - for a painting of Argenteuil, results are other Argenteuil paintings and Paris / Eiffel Tower art, so similarity picks up theme and location, not just category.

![similar products](images/03_similar_products.png)

**Failure: "shope"** - an unclear / misspelled query returns unrelated products (laundry carts, rugs, stools). There is no spelling correction.

![failure](images/04_failure_shope.png)

## Failure analysis

- The worst-scoring test queries are vague ("living room ideas", "white abstract", "large bases") or look like brand / product names ("one alium way", "zachary 72.5"). The best have a clear product type ("card table", "retractable side awning").
- "one alium way" has only 2 labeled products (both Partial, no Exact), so a score of 0 reflects a hard, ambiguous query as much as a model failure.
- Its top-10 results were all unlabeled, which I could not verify as right or wrong.

## Limitations

- Unlabeled (query, product) pairs count as 0. 17.3% of the hybrid model's top-10 results on the test set are unlabeled, so NDCG likely underestimates all three methods (the comparison between them stays fair).
- Only 4 of 144 test queries have fewer than 10 labels (median: 204), so per-query scores are mostly stable, but the test set is small: treat small differences with caution.
- No spelling correction or query understanding; no use of images or ratings.
- Small general-purpose embedding model, not fine-tuned on home goods.

## Next steps

- Add query spell-checking / fuzzy matching before retrieval.
- Rerank the top results with a cross-encoder.
- Fine-tune the embedding model on WANDS labels.
- Deploy the demo on Hugging Face Spaces.

## How to run

1. Open ``wayfair_product_search.ipynb.ipynb` in Google Colab (a T4 GPU makes encoding take ~3 minutes).
2. Run all cells. The notebook clones the WANDS repo, builds the text, runs the evaluation, and launches the Gradio demo.

```
pip install -r requirements.txt
```

The embeddings file (`prod_emb.npy`) and the WANDS data are not stored in this repo; the notebook regenerates the embeddings.

## Data and citation

Dataset: https://github.com/wayfair/WANDS

```
@InProceedings{wands,
  title     = {WANDS: Dataset for Product Search Relevance Assessment},
  author    = {Chen, Yan and Liu, Shujian and Liu, Zheng and Sun, Weiyi and Baltrunas, Linas and Schroeder, Benjamin},
  booktitle = {Proceedings of the 44th European Conference on Information Retrieval},
  year      = {2022}
}
```

## Author

Richa - [GitHub: richa82793795](https://github.com/richa82793795)
