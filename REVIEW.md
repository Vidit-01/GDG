
# Consistency issues I would still fix

## 1. "Near rank-1" vs "low-dimensional"

You alternate between:

* near-rank-1
* low-dimensional
* low effective dimension
* low-dimensional regime

These are not identical.

Example:

Section B:

> We call a raw residual layer near rank-1... 

Then later:

> low-dimensional raw residual regime 

Then:

> low-dimensional raw residual regimes 

A reviewer may ask:

> Are you studying low-dimensionality generally, or near-rank-1 specifically?

### Fix

Use:

* **low-dimensional** for generic discussion.
* **near-rank-1** only when referring to your formal criterion.

---

## 2. "Dominant raw direction" appears too often

This is now the biggest style issue.

Examples:

Abstract 

Results D 

Discussion 

Conclusion 

### Fix

Rotate between:

* dominant direction
* leading principal direction
* top-PC direction
* dominant component

Otherwise it feels repetitive.

---

## 3. Section G ordering is strange

Currently:

1. GPT/Pythia controls
2. Instruction tuning
3. MoE routing
4. Metric correlations

The flow feels odd.  

I'd reorder:

1. Instruction tuning
2. MoE routing
3. Metric agreement
4. GPT/Pythia scope statement

Then end with:

> observations are specific to the measured RMSNorm architectures

That makes the section progressively broader.

---

# Sentences I'd rewrite

Only a few remain.

### Literature Survey

Current:

> Since MoE work makes router load and entropy relevant possible confounds... 

This reads awkwardly.

Use:

> Since router load and entropy can act as confounds in MoE systems...

---

### Results D

Current:

> Raw near-rank-1 covariance should not be interpreted as rank-1 computation. 

Sounds slightly argumentative.

Use:

> Raw near-rank-1 covariance does not necessarily imply rank-1 computation.

---

### Results E

Current:

> Stage-wise measurements reveal consistent changes across block stages. 

A little redundant.

Use:

> Stage-wise measurements reveal a consistent pattern across block stages.

---

### Discussion

Current:

> Covariance rank and computational rank are different objects. 

Not wrong, but slightly abrupt.

Use:

> Covariance rank and computational rank describe different aspects of representation structure.

Reads smoother.

---

# One thing reviewers may notice

The paper is now **very results-heavy and very measurement-heavy**, but the Discussion remains relatively short. 

Not a writing flaw, but a presentation imbalance.

You have roughly:

* 3+ pages methodology/results
* 0.5 page discussion

A reviewer may think:

> "Interesting measurements. What do they imply?"

I would add maybe 1 more paragraph discussing:

* why covariance studies can be misleading without normalization,
* why RMSNorm changes interpretation,
* implications for interpretability studies.

No more than 8–10 sentences.
