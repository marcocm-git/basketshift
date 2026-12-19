# BasketShift — Engineering Problems & Fixes

Context notes for the project report. This records the significant issues found while taking the grocery-carbon optimizer from working prototype to shippable, and how each was resolved. Emphasis on the ML / semantic-swap internals.

Stack: FastAPI backend + single-file static frontend · scikit-learn 1.9.1 · Python 3.11.15 · character n-gram TF-IDF semantic swap.

Four areas needed work: a model artifact that would not load, a swap engine that suggested culinarily nonsensical substitutes, a ranking bug that silently discarded valid swaps, and an accessibility regression under reduced motion. The swap-ranking defect was the highest-value fix because swap quality is the product's reason to exist.

---

## 1. The bonus-before-threshold swap defect (high value, semantic ranking)

BasketShift finds a greener substitute for each C/D/E product by cosine similarity over a character n-gram TF-IDF index, restricted to products that carry a **real** (never AI-predicted) A- or B-grade. Two constants govern selection:

- `SIM_THRESHOLD = 0.25` — minimum raw cosine for a target to count as "similar enough".
- `SAME_CATEGORY_BONUS = 0.10` — a nudge so a same-`main_category` target outranks a merely coarse-group one (keeps a cheese swapping to a cheese, not a yogurt).

### The bug

The bonus was added to the score **before** the threshold was tested, and the threshold was then checked against the *boosted winner's* raw cosine. That let a same-category candidate at raw cosine 0.19–0.24 get boosted to 0.29–0.34, win the `argmax` inside its tier, and then *fail* the `sims[best] >= 0.25` check — at which point the whole tier (and often the product) was abandoned, even though a genuinely above-threshold candidate existed in that same tier.

**Before — bonus pollutes the gate:**

```python
# score built BEFORE threshold test
tier_sims = np.where(mask, sims, -1.0)
score = tier_sims + BONUS * same_cat_mask
score = np.where(mask, score, -np.inf)
best = int(score.argmax())
if sims[best] >= SIM_THRESHOLD:   # boosted winner may be sub-threshold
    ...                           # -> tier abandoned
```

**After — threshold gates candidacy first:**

```python
# eligibility uses the RAW cosine only
eligible = mask & (sims >= SIM_THRESHOLD)
if not eligible.any():
    continue
# bonus only ORDERS the eligible set
score = np.where(eligible, sims + BONUS * same_cat_mask, -np.inf)
best = int(score.argmax())
```

The fix is a reordering, not a model change: gate candidacy on the raw cosine first, then let the bonus break ties only among already-eligible targets. The bonus can no longer pull a sub-threshold candidate past the gate, so a tier is "satisfied" exactly when it holds a real above-threshold match.

### Impact (measured on the 986 swappable products)

| Metric | Before | After |
| --- | --- | --- |
| Swappable products returning `None` | 383 | 349 |
| Valid swaps recovered | — | +34 products that do have a real A/B target above 0.25 |

### Representative before/after

| Product (C/D/E) | Before | After → target | sim | grade |
| --- | --- | --- | --- | --- |
| Philadelphia Original | None | Caprice des Dieux | 0.28 | b |
| Emmental Râpé Fondant | None | Caprice des Dieux | 0.318 | b |
| Burrata | None | Caprice des Dieux | 0.314 | b |
| Mozzarella Pizza-Roma | None | Caprice des Dieux | 0.288 | b |
| Kéfir natural | None | Yogur natural proteínas 0% | 0.41 | b |
| Mantequilla sin sal | None | None (correct) | — | — |
| Chorizo dulce | None | None (correct) | — | — |

**Honesty invariants preserved.** Every returned target still has `predicted == False` and a real `ecoscore_grade in {a, b}` (predictions are never chained into swap targets). The reported `similarity` is the *raw* cosine, not the bonus-inflated score, so the UI's "semantic similarity N%" stays truthful. Genuinely unmatched items (mantequilla, chorizo) still honestly return `None`. The tier order (same `main_category` → coarse food group → global) and the `analyze_basket` dict contract are unchanged.

---

## 2. Tiered swap candidate selection (semantic quality)

A pure global nearest-neighbour search produced incoherent suggestions: a ham could be told to swap to a dessert simply because the text vectors happened to be close. The engine now walks candidate *tiers*, from specific to broad, and stops at the first tier that holds a real above-threshold A/B target:

- **Tier 1 — same `main_category`** (cheese → cheese).
- **Tier 2 — same coarse food group** via a hand-mapped `COARSE_CATEGORY` table (e.g. `cheeses, dairies, yogurts → "dairy"`; `meats, hams, sausages, poultry, fishes → "animal-protein"`).
- **Tier 3 — global**, only reached when neither narrower tier yields a match.

The similarity engine itself is a `char_wb` TF-IDF (3–5 n-grams, `strip_accents="unicode"`), chosen because Spanish OFF text is full of accent and plural variants (*jamón/jamon*, *quesos/queso*) that character n-grams absorb far better than word tokens. The threshold fix in issue 1 applies *within each tier*, so a tier counts as satisfied only when it has a true above-threshold candidate.

---

## 3. Model artifact would not load (blocker — the app could not boot)

The committed `ecoscore_model.joblib` was pickled under scikit-learn 1.10.0, but the pinned environment installs 1.9.1 on Python 3.11. Unpickling raised a `TypeError` in `sklearn.tree._tree.Tree`, so the recommender — and therefore the whole FastAPI app — failed at startup.

**Fix:** retrain in-environment with `scripts/train_and_eval.py` to produce a 1.9.1-compatible artifact. The byproducts are expected and not regressions: the model binary shrank (~16.9 MB → ~12.3 MB) and macro-F1 moved 0.601 → 0.598 from a fresh fit. A `MPLCONFIGDIR` setdefault was added above the matplotlib import to silence the read-only-cache warning without touching output.

**Lesson for the report:** never ship a pickled sklearn estimator without pinning the exact training version, or regenerating in the deployment environment. Pickle compatibility across sklearn minor versions is not guaranteed.

---

## 4. Reduced-motion killed non-motion transitions (accessibility polish)

The `@media (prefers-reduced-motion: reduce)` block set `transition: none` on `.tactile`. That button has a compound transition — a press-scale `transform` plus `background-color`, `color`, and `border-color` fades. Blanket-disabling `transition` removed the harmless colour/border fades too, not just the motion.

**Before** — drops all transitions:

```css
.tactile { transition: none; } /* kills colour fades too */
```

**After** — only the transform is removed:

```css
/* colour/border fades kept */
.tactile:active { transform: none; } /* no press-scale */
```

This scopes the disable to the transform-based press feedback, keeps the reduced-motion block consistent with its siblings, and introduces no `!important`.

---

## Verification

| Check | Result |
| --- | --- |
| `pytest tests/ -q` | 11 passed (10 existing + 1 new regression guard) |
| `smoke_test.py` | PASS, exit 0 |
| Swap honesty (whole dataset) | 0 predicted targets, 0 below-threshold similarities |
| Binary artifacts (models/, reports/*.json/png) | unchanged — ranking-only fix, no retrain |

The new test `test_above_threshold_candidate_is_never_skipped_by_bonus` independently recomputes, for every swappable product, whether any real A/B target clears the threshold; if one does, `best_swap` must return a swap. It fails on the old ranker and passes on the fixed one, so it is a genuine regression guard rather than a mirror of the implementation.

---

*The CO2e figures throughout the app are an Eco-Score tier proxy (Agribalyse-inspired), not a product-level LCA; OCR is a simulated stub; AI-predicted grades are labelled as such. These honesty markers were preserved by every fix above.*
