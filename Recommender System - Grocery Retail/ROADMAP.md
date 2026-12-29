# Roadmap: Recommender System - Grocery Retail

Source brief: `Dump/Recommender System Exercise - Grocery Retail 2/Recommender System Exercise - Grocery Retail.pdf`
("Personalization for an Online Grocery Retailer"). Every notebook cell is checked against this list.
Libraries named in the brief: pandas, openpyxl, numpy, scikit-learn (`cosine_similarity`, `TruncatedSVD`), matplotlib.
Rule: apply the methods taught in class, in their simplest standard form; extras are labelled "reference".

## Progress
- [x] Load + data checks (75,005 rows, 104 users, 3,412 orders, 7,086 products, no nulls/duplicates)
- [x] Dataset overview (density 2.49%, top products/departments)
- [x] Task 1 profile of 1798, 6710, 4962 + repeat-purchase plots
- [x] Task 2 Smart Basket: all 5 methods + own-history reference scored (hits 1798/6710: popularity 0/2, item-item 1/2, user-user k=10 1/3, content-based 0/1, SVD c=20 2/3, own history 3/6)
- [x] Tasks 3 to 6 code given (Did you forget?, plots, parameter table, write-up templates). Exercise marked done 2026-12-28.
- Limitation: parameters (k, c) chosen by reasoning; scratch checks looked at the test basket, so no parameter was picked by test score.
- [ ] Still yours: save the notebook, write the markdown answers, remove stray cells, HTML export

## Notebook sections (from the brief)
1. **Profile** uid 1798 (23 orders), 6710 (99), 4962 (16): order count, basket sizes, distinct products and categories, repeat-purchase distribution.
2. **Smart Basket** for 1798 and 6710: ranked list, length may vary by user (ours: the median training basket size). Held-out latest basket (max `oid`).
   Methods: popularity, content-based, user-user CF, item-item CF, matrix factorization (TruncatedSVD). At least 4, aim for all 5.
   Reference row (not one of the 5): own purchase history.
3. **"Did you forget?"** for 1798 and 4962: last 3 baskets (latest included). In each, mask the item bought in the most prior orders (ties: smallest pid).
   Use only earlier orders + the remaining basket. Compare historical purchase frequency against item-item CF built on prior baskets.
4. **Parameters** per method and why (list length, k, similarity vectors, weights, SVD components).
5. **Metrics** for both features (Smart Basket: precision@N, recall@N, hits; Did you forget: whether the masked item is found, and its rank).
6. **Best method per Smart Basket user**: recommended vs actually bought items, quality assessment, key insights (not only the score).
   Plot comparing method performance (matplotlib).

## Deliverables
- [ ] Executed notebook + HTML export
- [ ] Parameter choices with reasoning
- [ ] Evaluation results for both users per feature
- [ ] Quality assessment of the best method's recommendations + insights
- [ ] 300 to 500 word write-up with limitations

## Notes for the write-up (found so far)
- Heavy repeat buying: about 4.1 purchases per user-product pair. 4962 is a routine shopper (26 regulars); 1798 is the least predictable.
- The test baskets are hard: own history gets only 3 of 16 (1798) and 6 of 16 (6710) at N = 17 and 22.
- Only 104 users: CF is weak; top user similarities are about 0.2; item-item lists are crowded by popular items.
- One test item of 1798 was never seen in training (recall ceiling 15/16).
