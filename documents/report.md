---
title: "Survive the Scorch: k-Nearest Neighbours and Naive Bayes"
subtitle: "Artificial Intelligence, Mini Project 03"
author: "Group 15: Tayyab Ahmed Minhas (BSCS25031), Affan Saleem (BSCS25019)"
date: "December 2026"
geometry: margin=2.5cm
fontsize: 11pt
---

# 1. Results

Table 1 compares the majority baseline with our best classifier on each dataset. We chose every setting (k, distance, scaling, smoothing) using the validation set. We used the test set once per classifier, at the end. The baseline has no settings to choose, so we measured it on the test set too. Times are the average time to classify one validation example in our pure Python code.

| Dataset | Classifier | Train | Validation | Test | ms per example |
|:--------|:-----------|------:|-----------:|-----:|---------------:|
| scorch_map | majority baseline | 59.6% | 62.7% | 61.3% | 0.00 |
| scorch_map | 8-NN, euclidean | 90.4% | 87.3% | 84.0% | 0.15 |
| flare | majority baseline | 43.1% | 46.7% | 40.0% | 0.00 |
| flare | 15-NN, manhattan, scaled | 82.9% | 84.7% | 78.0% | 0.36 |
| transmissions | majority baseline | 51.0% | 48.5% | 52.5% | 0.00 |
| transmissions | Naive Bayes, smoothing 1 | 96.8% | 88.0% | 88.5% | 0.52 |

Table: Baseline and best classifier on each dataset.

**Why we chose these settings**

- **scorch_map: k = 8, euclidean.** Both distances reach 87.3% at k = 8. Euclidean is steadier: k = 6 to 10 all give between 84.0% and 87.3%, so the result does not depend on one lucky k.
- **flare: k = 15, manhattan, scaled.** This gave the best validation accuracy (84.7%). The best scaled euclidean result was 82.7% (k = 7).
- **transmissions: smoothing 1.** Smoothing 0.01, 0.1 and 1 all give 88.0% on validation. We took 1 because the smaller values fit the training set better (98.2% against 96.8%) without any gain on validation.

**Test accuracy against validation accuracy**

- For k-NN the test accuracy is lower. On scorch_map it falls from 87.3% to 84.0%, which is 3.3 percentage points. On flare it falls from 84.7% to 78.0%, which is 6.7 points.
- There are two reasons. Picking the best of many settings on the validation set makes the validation score a little too high. Also, 150 examples give a noise of about three points.
- The baseline changes between splits too (flare: 46.7% on validation, 40.0% on test), because each split has a different mix of labels.
- On the test set our classifiers beat their baselines by 22.7 points (scorch_map), 38.0 points (flare) and 36.0 points (transmissions).

# 2. Choosing k

Figure 1 shows the decision maps of euclidean k-NN on scorch_map for k = 1, 5, 25 and 99. Figure 2 and Table 2 show training and validation accuracy as k grows from 1 to 99.

![](/figures/maps_2x2.png)

Figure 1: Decision maps for k = 1 (top left), 5 (top right), 25 (bottom left) and 99 (bottom right).

![](/figures/k_sweep.png)

Figure 2: Training and validation accuracy of euclidean k-NN on scorch_map for k = 1 to 99.

| k | 1 | 3 | 5 | 8 | 10 | 15 | 25 | 50 | 99 |
|:--|--:|--:|--:|--:|---:|---:|---:|---:|---:|
| Training | 100.0% | 89.6% | 89.6% | 90.4% | 90.0% | 85.6% | 78.8% | 68.8% | 59.6% |
| Validation | 80.7% | 80.7% | 82.0% | 87.3% | 86.7% | 82.0% | 74.0% | 66.0% | 62.7% |

Table: Selected values from the k sweep (euclidean distance).

- **Overfitting (small k).** At k = 1 the map is broken into many small islands, one for each noisy training point. The top right Crank nest is split into pieces. Training accuracy is 100% but validation accuracy is only 80.7%. The classifier has memorised the training data.
- **Underfitting (large k).** At k = 25 the map is smooth, but the small Crank nest in the top right has disappeared (validation 74.0%). At k = 99 the whole map is predicted as safe, and validation accuracy is 62.7%, the same as the baseline. Both training and validation accuracy are low, so the model is too simple.
- **Why 1-NN has 100% training accuracy.** A training example is in the training set itself, at distance 0. It is its own nearest neighbour, so it always gets its own label.
- **k equal to the training set size.** Every query then has the same 250 neighbours, so every query gets the same vote. The classifier always predicts the most common training label, safe. This is exactly the majority baseline.
- **Our choice: k = 8.** Validation accuracy is highest for k = 6 to 10 and falls steadily after that. We chose k from validation accuracy only. If we chose it by looking at the test set, we would pick the k that happens to suit those 150 examples. The test set would become a second validation set, and the accuracy we report would be too optimistic.

# 3. Scaling

| 5-NN on flare, euclidean | Train | Validation |
|:-------------------------|------:|-----------:|
| raw features | 72.9% | 45.3% |
| scaled to [0, 1] | 87.1% | 80.0% |
| majority baseline | 43.1% | 46.7% |

Table: Effect of scaling on flare.

| Feature | Min | Max | Range |
|:--------|----:|----:|------:|
| age | 12 | 61 | 49 |
| temperature | 35.6 | 39.5 | 3.9 |
| heart_rate | 46 | 123 | 77 |
| pupil_response | 0.10 | 0.61 | 0.51 |
| tremor | 0.0 | 9.4 | 9.4 |
| killzone_activity | 2365 | 8002 | 5637 |
| days_in_scorch | 0 | 120 | 120 |
| water_litres | 0.5 | 3.5 | 3.0 |

Table: Range of each flare feature in the training set.

**What scaling changes.** Without scaling, validation accuracy is 45.3%, which is lower than the baseline (46.7%). With scaling it is 80.0%.

**Which feature dominates.** It is killzone_activity. Its range is 5637, while the next widest feature, days_in_scorch, has a range of 120. Euclidean distance squares each difference. A difference of 1000 in killzone_activity adds 1,000,000 to the sum. A difference of one degree in temperature adds 1. So killzone_activity decides which examples are nearest, and the medical features (temperature, pupil_response, tremor) hardly count. After scaling, every feature lies between 0 and 1 on the training set, so they all count about the same.

**Why the scaler is fitted on the training set only.**

- The minimum and maximum are learned from data, so they are part of training.
- If they came from validation or test examples, those examples would influence how they are scaled. Information about the data being evaluated would leak into the classifier, and the accuracy would look better than it really is.
- In real use, new examples do not exist yet when the classifier is built.
- We fit the scaler once and apply the same scaler to validation and test data. Values outside the training range are not clipped.

# 4. Naive Bayes

| Smoothing k | 0.01 | 0.1 | 1 | 10 |
|:------------|-----:|----:|--:|---:|
| Training | 98.2% | 98.2% | 96.8% | 83.2% |
| Validation | 88.0% | 88.0% | 88.0% | 72.5% |

Table: Naive Bayes on transmissions for four smoothing values.

**Trend.** The estimate of P(word | label) is (count + k) / (messages with the label + 2k). Each label has about 300 training messages.

- For k from 0.01 to 1 the estimates stay close to the counts, and validation accuracy is the same (88.0%).
- For k = 10 the estimates are pulled towards the same value for both labels. Take a word that appears in 3 messages of one label and in none of the other. With k = 1 the two probabilities are 0.013 and 0.003, a ratio of 4 to 1. With k = 10 they are 0.041 and 0.031, a ratio of about 1.3 to 1. Rare words carry most of the evidence, so the classifier loses it.
- The result is underfitting: training accuracy falls to 83.2% and validation accuracy to 72.5%. In the validation confusion matrix for k = 10, 53 of 103 wckd messages are predicted as rightarm.

**Most telling tokens** (`--top-words 10`). The number is P(token present | label) divided by P(token present | other label).

- rightarm: go (28.8), meet (21.1), they (21.1), until (21.1), take (20.2), away (18.3), from (18.3), lied (18.3), Hide (16.3), They (16.3)
- wckd: be (62.4), pick (26.0), up (23.9), immune (20.8), hurt (19.8), us (19.8), have (15.6), walk (15.6), BE (14.6), only (14.6)

Tokens are split at spaces only. So `They` and `they` are two tokens, and so are `be` and `BE`. The evidence for one word is split between them. A misspelling such as `y0ur` is also a token of its own.

**Where independence is wrong.** Take the message "the cure is real" (label wckd, validation examples 18 and 21). Given the label, the words *cure*, *is* and *real* appear together as a phrase, so they are not independent. Naive Bayes treats each word as separate evidence and counts the same fact several times. It also ignores word order, so it cannot see that "the cure is not real" (rightarm in the training set) means the opposite.

**Why it still works.** To classify, Naive Bayes only needs the right label to get the highest score. It does not need correct probabilities. Repeated evidence tends to push both scores in the direction the evidence already points, so the ranking of the labels often stays right while the probabilities become too confident. With smoothing 1 the classifier gets 88.0% on validation (176 of 200) and 88.5% on test.