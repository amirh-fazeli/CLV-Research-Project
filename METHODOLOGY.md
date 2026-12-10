# Methodology and differences from the reference paper

Reference: Haddadi & Hamidi (2025), *A hybrid model for improving customer lifetime value prediction using stacking ensemble learning algorithm*, Computers in Human Behavior Reports 18, 100616. https://doi.org/10.1016/j.chbr.2025.100616. Sections 3.1, 4.1–4.7, 5.1–5.2, 5.4.2 and 6.1 are the main reference points.

Research questions: Does the reference stacking framework transfer to grocery retail? Do BG-NBD, Gamma-Gamma, K-means and Markov features improve fixed-horizon household revenue prediction, and does their usefulness differ between linear stacking and standalone DNNs? How do PCA and model complexity affect performance relative to individual learners and simple historical spending extrapolation? This is a methodological adaptation, not an exact replication.

| Aspect | Paper | Local implementation |
|---|---|---|
| Data | Clothing company, 2018–2023 | Dunnhumby grocery panel, 2,500 households, relative weeks |
| Unit | Customer | Household at a cutoff; repeated snapshots are not independent households |
| Target | Formula-based CLV incorporating churn and profit margin (Eq. 4) | Observed revenue in next 12 weeks; no profit margin available; not lifetime profit |
| Temporal evaluation | 2018–2022 training, 2023 testing | Cutoffs 38, 51, 64 training; 77 validation; 90 test; each target covers next 12 recorded weeks (84 days nominally; 83 recorded days in the final test target) |
| Eligibility | At least two purchases | At least two historical baskets at each cutoff; zero future spending retained |
| Cleaning | Mean/mode imputation specified | Validate identifiers and basket consistency; retain investigated gasoline/discount anomalies; exclude baskets with zero sales and zero quantity |
| Demographics | Age, sex, marital status, marriage age, job, province | Available household demographic ranges/categories, Unknown for absent profiles; no invented unavailable fields |
| Restricted features | Annual frequency, monetary, year, demographics, preferred product/group | Historical RFM, tenure, average basket value, available demographics, preferred product and department; cutoff is a key, not predictor |
| BG-NBD | Weekly time units, next 12 months, penalty 0.01 | Daily shopping occasions, repeat frequency, 84-day forecast, penalty 0.05 |
| Gamma-Gamma | Expected average transaction value | Positive repeat-day average spend, penalty 0.001, q constrained >1, population fallback for no repeat spend |
| K-means | RFM/LRFM, elbow method, four clusters | Two clusters selected by silhouette on cumulative LRFM, retained for weekly-rate clustering after drift analysis; log1p and scaling |
| Markov | Active/inactive/churned using 1/2 years; customer status | 7/28-day active/inactive/dormant, empirical weekly transitions, probability of being active after four weeks (not probability of any purchase) |
| Encoding | Label encoding | One-hot, rare categories grouped at frequency <10; unseen categories handled |
| Imputation/scaling | Mean/mode, StandardScaler | Mean/mode; numerical scaling; fit separately within chronological folds and on final training set |
| PCA | Used, retention threshold unspecified | 95% variance; compare against no PCA |
| Base learners | Elastic Net, RF, XGBoost, SVM | Same families, different settings: Elastic Net alpha 1/l1_ratio .5; RF 200 trees/min leaf 5; XGB 250 trees/depth 4/lr .05; RBF SVR C=5/epsilon=.1 on standardized target |
| Meta-learner | Linear regression | Linear regression trained on chronological out-of-fold predictions for weeks 51 and 64; nonnegative prediction clipping |
| Metrics | nMAE, nRMSE, R² | Same normalization by mean actual revenue, plus MAE/RMSE and percentage errors; MAPE restricted to positive actuals |
| Comparators | Multiple ML benchmark models, including a standalone DNN | Four constituent learners, standalone DNN, training mean, historical spending rate (84 × monetary/(tenure+1)); not all paper benchmarks reproduced |
| Standalone DNN | 64 and 32 hidden neurons with ReLU, linear output, Adam, learning rate 0.001, 100 epochs, batch size 32, MSE | Same architecture and training schedule using scikit-learn MLPRegressor; training-only target standardization, half squared error on standardized target, alpha=0, no early stopping, negative predictions clipped to zero after inverse transformation |
| DNN evaluation | Standalone benchmark | Restricted and Full, each with and without PCA; five seeds per configuration (42, 123, 2026, 7, 314); lowest mean validation MAE determines selected DNN; average metrics across independent networks, not a prediction ensemble |
| Sensitivity | SHAP and feature importance | Seven feature-subset configurations and paired household bootstrap (5,000 draws); not SHAP |

## Final experimental findings

Test MAE (USD; lower is better). DNN entries are means over five independent training runs.

| Configuration | Linear stacking | Standalone DNN |
|---|---:|---:|
| Restricted + PCA | 189.87 | 241.84 |
| Full + PCA | 191.47 | 233.61 |
| Restricted without PCA | 195.59 | 273.41 |
| Full without PCA | 192.97 | 256.20 |

- Stacking outperforms its constituent learners in MAE; the Restricted PCA stack also outperforms the standalone DNN configurations. The best individual XGBoost test MAE is 199.03.
- PCA reduces MAE for both stacking and DNN architectures in both evaluation periods.
- The four statistical features together reduce mean DNN test MAE by 3.40% with PCA and 6.29% without PCA. The Full PCA DNN was selected by validation MAE (196.65); its mean test MAE is 233.61 and mean test R² is 0.5070. This is a descriptive architecture-dependent benefit, not a demonstrated statistically significant Full-versus-Restricted DNN effect.
- For PCA stacking, the Full-minus-Restricted test MAE difference is approximately +1.60 USD, with a paired 95% bootstrap interval spanning zero. There is no established predictive advantage of the combined four features for this architecture.
- Normalizing K-means frequency and monetary value by observed tenure reduces aggregate cluster drift from 20.20 to 0.74 percentage points; Markov recency states distinguish households with different observed four-week return rates (92.59%, 74.84%, 40.32%). These behavioral findings are distinct from evidence of predictive improvement.
- The historical spending-rate baseline achieves test MAE 186.14 and R² 0.6777, outperforming all tested stacking and standalone DNN configurations on test MAE, although stacking outperforms it on validation.
- DNN bootstrap comparisons use per-household absolute errors averaged across the five fitted seeds, with paired household resampling (5,000 draws). They compare DNNs to existing benchmarks, not directly the Full and Restricted DNNs.

Overall, the reference methodology is partially supported: stacking and PCA perform well, behavioral methods are adaptable, and statistical feature enrichment has architecture-dependent predictive benefits. More complex models do not consistently outperform a strong simple baseline.

## Limitations
- The target is a fixed-window revenue proxy, not observed lifetime profit. The final test target contains 83 recorded days; BG-NBD and the historical baseline retain their nominal 84-day forecast horizon.
- The same households recur across cutoffs; this evaluates future behavior for an existing panel, not generalization to entirely new households. Observed tenure is not necessarily actual customer lifetime.
- Demographics are absent for most households; the panel is not representative of all potential customers. Dormancy does not imply permanent churn.
- Statistical feature models are fitted using history through week 38; subsequent feature values use history through their respective cutoffs. The final test period was inspected during development, so subsequent test comparisons are exploratory, not a fresh confirmatory holdout.
- Bootstrap intervals condition on trained models and evaluation periods, assume household resampling is appropriate, and are not adjusted for multiple comparisons or training uncertainty.
- The environment is recorded in notebook 10 reproducibility exports and notebook 11 experiment settings; historical versions outside these captures are not inferred. Joblib checkpoints are version-sensitive.
- The standalone DNN is a benchmark, not a neural meta-learner. Linear regression remains the stacking meta-learner. The DNN implementation uses scikit-learn and standardized targets, rather than reproducing every original software detail. Other reference benchmarks and SHAP are not reproduced.
- DNN results are conditional on the specified architecture, training schedule and five seeds; they do not establish that all possible neural-network architectures underperform stacking. A direct paired comparison of Full versus Restricted DNN errors was not conducted.
