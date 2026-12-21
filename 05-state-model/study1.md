# Study 1 -- Sensitivity to temporal window length and covariance regularization

## Abstract

This study investigates how the choice of feature extraction and training hyperparameters affects the performance of a Gaussian hidden Markov model (HMM) for estimating the operational and thermal state of a computer. We compare seven temporal windows, ranging from 30 to 120 seconds, and six covariance shrinkage coefficients, ranging from full covariance to diagonal covariance, yielding 42 independently fitted configurations. The evaluation considers held-out observation likelihood, future temperature prediction, workload transition detection, and the behavior of the FSM guard to HMM outputs.

Learning state dependent covariance improves mean held-out observation likelihood in all 35 non-diagonal configurations relative to their corresponding diagonal baselines. The shrinkage coefficient maximizing held-out likelihood increases with window length, although the exact optima remain uncertain. The 30 second window achieves the best aggregate temperature forecasting score at every tested shrinkage coefficient. Finally, decoupling the temporal window used by the FSM from that used by the HMM reduces mean disagreement between the two estimators in all 36 longer-window configurations. These findings indicate that statistical fit, predictive performance, and operational consistency are distinct criteria for model selection.

## 1. Motivation

The model is intended to estimate operational states from a continuous stream of hardware telemetry. Two design choices determine how it interprets those measurements:

- **Temporal window length $W$:** the amount of history used to estimate changes in measured quantities.
- **Covariance shrinkage $\lambda$:** the degree to which correlations between features are retained in the Gaussian emission distributions.

A longer window may reduce the influence of short term fluctuations, but it may also obscure transitions between states. Similarly, learning covariance allows the model to account for relationships between measurements, but estimating these relationships introduces additional parameters and may reduce generalization to unfamiliar operating conditions.

The purpose of this study is not only to identify a configuration with the highest score, but also characterize how these choices affect the model and determine which improvements transfer to held-out observations, while also identifying trade offs relevant to future development.

## 2. Model and experimental design

### 2.1. Gaussian HMM and guarded state estimation

The hidden state $z_t$ belongs to the set

$$
\mathcal{S}=\{\mathrm{IDLE},\mathrm{LOAD\_RISING},\mathrm{SUSTAINED\_LOAD},\mathrm{THERMAL\_RESPONSE},\mathrm{THERMAL\_STEADY},\mathrm{COOLING}\}.
$$

The observation vector consists of five instantaneous measurements and four temporal derivatives:

$$
\mathbf{x}_t^{(W)} =
\begin{pmatrix}
 u_{\mathrm{CPU}} & u_{\mathrm{GPU}} & T_{\mathrm{CPU}} & T_{\mathrm{GPU}} & f &
 \dot u_{\mathrm{CPU}}^{(W)} & \dot T_{\mathrm{CPU}}^{(W)} & \dot T_{\mathrm{GPU}}^{(W)} & \dot f^{(W)}
\end{pmatrix}^{\!\top}.
$$

Here, $u$ denotes utilization, $T$ temperature, and $f$ fan speed. The derivatives are estimated by linear regression over the preceding $W$ seconds. The observation dimensionality remains nine for every configuration, and the HMM advances at one-second intervals irrespective of $W$.

The state dependent emission distributions are multivariate Gaussians:

$$
p(\mathbf{x}_t\mid z_t=k)=\mathcal{N}(\mathbf{x}_t;\boldsymbol\mu_k,\Sigma_k).
$$

The filtered posterior is

$$
\alpha_t(k)=P(z_t=k\mid\mathbf{x}_{1:t}).
$$

The raw maximum a posteriori (MAP) estimate is $m_t=\arg\max_k\alpha_t(k)$. A separate FSM produces the reported state $g_t$ by accepting or rejecting MAP candidates according to the transition topology, minimum state residence times, and telemetry-dependent guards. The guards do not modify the HMM posterior.

### 2.2. Temporal window and covariance shrinkage

The study varies

$$
W\in\{30,45,60,75,90,105,120\}\ \mathrm{s},
\qquad
\lambda\in\{0,0.1,0.25,0.5,0.75,1\}.
$$

For each state, the estimated covariance $\widehat\Sigma_k$ is regularized during the Baum–Welch M-step according to

$$
\Sigma_{k,\lambda}=(1-\lambda)\widehat\Sigma_k+\lambda\operatorname{diag}(\widehat\Sigma_k).
$$

At $\lambda=1$, the emissions are diagonal, imposing conditional independence of the nine features given the hidden state which restricts physical interpretations. At $\lambda=0$, no diagonal shrinkage is applied. Intermediate values weaken the estimated off diagonal entries corresponding to our choice of how much imporatnce we place on them. 

### 2.3. Data and evaluation split

The experiment uses a single synthetic telemetry recording sampled at 1 Hz, containing 37,567 observations over approximately 10.4 hours. The recording includes CPU-dominant (Cinebench), GPU-dominant (FurMark), and mixed workloads, across Silent, Balanced, and Turbo performance modes.

The recording is partitioned at the midpoints of sufficiently long idle periods (at least 300 rows), retaining short sequences of workload bursts within the same block. Blocks are grouped by their dominant workload, and a stratified holdout split is generated with seed 42.

| Workload | Training blocks | Held-out blocks |
|---|---:|---:|
| Cinebench | 7 | 2 |
| FurMark | 7 | 2 |
| Mixed | 7 | 2 |
| **Total** | **21** | **6** |

The training and evaluation partitions contain 29,485 and 8,082 raw rows, respectively. All 42 configurations use this same split. Temporal features are computed separately within each block, so feature windows do not cross partition boundaries. The first 119 rows of every block are excluded from training and scoring to ensure that the longest feature window is fully populated. This leaves 26,986 training rows and 7,368 held-out rows before horizon specific forecast exclusions. Evaluation filtering processes the initial history before scoring begins.

## 3. Evaluation criteria

### 3.1. Held-out observation likelihood

The forward algorithm calculates the likelihood of an observed feature sequence under the fitted model:

$$
\ell_r(\theta)=\log p_\theta(\mathbf{x}^{(r)}_{1:N_r}).
$$

The reported score gives each recording equal weight:

$$
L(\theta)=\frac{1}{R}\sum_{r=1}^{R}\frac{\ell_r(\theta)}{N_r}.
$$

Here $N_r$ is the number of scored rows containing observations in recording $r$. The likelihood is evaluated on each scored suffix as a fresh sequence in standardized feature space, using the corresponding training scaler. Training and validation likelihoods are computed in the same manner, and their difference is reported as the train–validation gap.

### 3.2. Forecasting common physical observables

To compare models across window lengths, we evaluate predictions of future CPU and GPU temperatures at horizons $h\in\{30,60,120\}$ seconds. These targets are identical across configurations and expressed in degrees Celsius.

The HMM predicts the future state distribution using its autonomous transition dynamics:

$$
\mathbf{w}_{t+h}=\boldsymbol\alpha_t A^h.
$$

The resulting temperature distribution is a Gaussian mixture over the possible future states:

$$
p_\theta(T_{t+h}\mid\mathbf{x}_{1:t})=
\sum_{k=1}^{6}w_{t+h,k}\mathcal{N}(T_{t+h};\mu_{k,T},\sigma^2_{k,T}),
$$

where the means and variances are transformed back to physical units.

We compare this distribution against a probabilistic persistence baseline,

$$
p_{\mathrm{pers}}(T_{t+h}\mid T_t)=\mathcal{N}(T_{t+h};T_t,s_h^2),
$$

with $s_h$ estimated from the root mean squared temperature change over horizon $h$ in the training partition. The log skill score is

$$
S_h(\theta)=\frac{1}{N}\sum_t\log\frac{p_\theta(T_{t+h}\mid\mathbf{x}_{1:t})}{p_{\mathrm{pers}}(T_{t+h}\mid T_t)}.
$$

Positive values favor the HMM, negative values favor persistence. We also evaluate the mean absolute error (MAE) of the mixture mean. Aggregate forecasting scores average the six sensor horizon tasks with equal weight, and each held-out recording contributes equally within a task.

### 3.3. Operational performance

Workload labels provide observable references for transitions into and out of active workloads. We measure the rate and delay of fresh `LOAD_RISING` and `COOLING` detections following workload onsets and terminations. The search ends at the next workload boundary or after 120 seconds, whichever occurs first. A target state already reported before the event does not count as a fresh detection.

We also measure the fraction of scored time during which the guarded state differs from the raw MAP state,

$$
D=\frac{1}{N}\sum_t\mathbb{1}[g_t\ne m_t],
$$

and the longest uninterrupted disagreement. Disagreement measures consistency between the two estimators, not ground-truth state accuracy.

To separate the effect of feature extraction on the HMM from its effect on the FSM, each MAP trajectory is passed through two guard configurations:

- **Matched window:** guard derivatives use the HMM's feature window $W$.
- **Fixed window:** guard derivatives are always computed over 30 seconds, independently of $W$.

Both use the same MAP candidates, topology, dwell times and guard predicates. No additional HMM training is required for the fixed-window replay.

### 3.4. Statistical comparisons

For paired configurations $a$ and $b$, we calculate a difference $d_r=S_r(a)-S_r(b)$ on each held-out recording. We report the mean difference, recording level standard deviation, win count and 95% percentile bootstrap interval, based on 2,000 resamples of the six recording blocks. Shrinkage contrasts use the diagonal model at the same $W$ as the reference, window contrasts use the 30-second model with the same $\lambda$.

## 4. Results

### 4.1. Learning covariance improves generalization in feature space

The following table contains mean held-out observation log-likelihood per observed row. Bold values indicate the highest score **within each window**, not across windows.

| Window (s) | $\lambda=0$ | $0.1$ | $0.25$ | $0.5$ | $0.75$ | $1$ |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | **−2.067** | −2.078 | −2.258 | −2.478 | −2.809 | −3.581 |
| 45 | **−2.059** | −2.243 | −2.283 | −2.539 | −2.923 | −3.485 |
| 60 | −2.436 | **−2.238** | −2.287 | −2.552 | −2.958 | −3.655 |
| 75 | −2.548 | **−2.288** | −2.366 | −2.620 | −3.021 | −3.807 |
| 90 | −2.639 | **−2.366** | −2.429 | −2.687 | −3.099 | −3.916 |
| 105 | −2.785 | −2.462 | **−2.440** | −2.662 | −3.173 | −4.014 |
| 120 | −2.955 | −2.656 | **−2.366** | −2.670 | −3.247 | −4.103 |

All 35 non diagonal configurations improve average held-out likelihood relative to the diagonal model at their respective window lengths. Of these comparisons, 31 have paired bootstrap intervals entirely above zero, and 20 improve likelihood on all six held-out recordings.

At $W=30$ s, the covariance benefit is particularly clear:

| Shrinkage | Mean LL gain over diagonal | 95% bootstrap interval | Recordings improved |
|---:|---:|---:|---:|
| 0 | +1.514 | [0.545, 2.218] | 5/6 |
| 0.1 | +1.504 | [0.710, 2.135] | 5/6 |
| 0.25 | +1.324 | [0.721, 1.869] | 6/6 |
| 0.5 | +1.104 | [0.758, 1.607] | 6/6 |
| 0.75 | +0.772 | [0.515, 1.159] | 6/6 |

For $\lambda=0.1$, the gain of 1.504 nats per observed row corresponds to a factor of $e^{1.504}\approx4.50$ in the geometric mean sequence likelihood density per observation, relative to the diagonal configuration.

![Paired likelihood gains by feature window](outputs/study1/paired_likelihood_gain.png)

**Figure 1. Learning covariance improves mean held-out fit at every window.** Dots show mean gains over the diagonal model at the same window. Bars give 95% paired bootstrap intervals across six held-out blocks. Counts show how often the candidate wins. All 35 means are positive, although some intervals include zero.

**Finding:** the assumption of conditional independence discards statistically useful relationships between telemetry features. The benefit of learning covariance persists on held-out blocks and is not restricted to the training data.

### 4.2. The preferred regularization depends on temporal context

At $W=30$ s, reducing shrinkage consistently improves training likelihood, but the improvement in validation likelihood eventually saturates.

| Shrinkage | Training LL | Held-out LL | Train–validation gap | Maximum condition number |
|---:|---:|---:|---:|---:|
| 0 | −0.475 | −2.067 | 1.593 | 218.0 |
| 0.1 | −0.708 | −2.078 | 1.370 | 166.2 |
| 0.25 | −1.098 | −2.258 | 1.160 | 129.6 |
| 0.5 | −1.582 | −2.478 | 0.896 | 112.2 |
| 0.75 | −1.991 | −2.809 | 0.818 | 96.9 |
| 1 | −2.495 | −3.581 | 1.086 | 89.0 |

Removing the final 0.1 of shrinkage improves training likelihood by 0.233 nats per row, but validation likelihood by only 0.010. Thus, most of the additional gain in training fit does not appear on the held-out blocks.

The interaction becomes more apparent as the feature window increases. The observed likelihood-optimal shrinkage is zero at 30 and 45 seconds, 0.1 at 60–90 seconds, and 0.25 at 105 and 120 seconds. At 120 seconds, $\lambda=0.25$ achieves a held-out likelihood of −2.366, compared to −2.955 for zero shrinkage, despite the latter achieving better training fit.

![Training and held-out likelihood shortfalls by window](outputs/study1/likelihood_optima.png)

**Figure 2. The preferred shrinkage changes with window length.** Each cell gives the loss in nats per observed row relative to the best shrinkage in that column and panel. Outlines mark the observed optima. Training favors zero shrinkage throughout. The held-out optimum moves from 0 to 0.1 and then 0.25. Small gaps alone cannot establish a unique winner.

![Fit and covariance diagnostics at 30 seconds](outputs/study1/shrinkage_tradeoff.png)

**Figure 3. Regularization changes both fit and conditioning.** At 30 s, increasing shrinkage suppresses within-state correlations. The lower panels show how the largest condition number and mean absolute correlation change alongside the likelihood curves above. The condition number uses a logarithmic scale.

Additional direct paired comparisons between the nearly optimal configurations yield:

| Window | Candidate vs. reference shrinkage | Mean LL gain | 95% bootstrap interval |
|---:|---|---:|---:|
| 30 | 0 vs. 0.1 | +0.010 | [−0.241, +0.226] |
| 120 | 0.25 vs. 0 | +0.590 | [−0.324, +1.669] |
| 120 | 0.25 vs. 0.1 | +0.290 | [−0.119, +0.767] |

These supplementary intervals use the same recording-level percentile bootstrap with 2,000 resamples and seed 42. The evidence supports learning covariance more strongly than it identifies a particular optimum. The observed progression toward stronger regularization should therefore be treated as a descriptive interaction, not a statistically established monotonic relationship.

The GPU-dominant held-out block `eval_17.csv` accounts for a substantial part of this effect. On that block, the zero-shrinkage model underperforms the diagonal model by 0.807 nats per row at 30 seconds and by 2.192 nats at 120 seconds. Conversely, $\lambda=0.5$ and $\lambda=0.75$ improve held-out likelihood on every individual block at every tested window length. Stronger shrinkage sacrifices some mean likelihood in exchange for more consistent improvements over the baseline across the observed workloads.

**Finding:** the best observed strength of covariance regularization varies with temporal feature extraction. Longer, overlapping regression windows may make covariance estimates more specific to the training trajectories, but that proposed mechanism requires further investigation.

### 4.3. Longer windows do not improve temperature forecasting

Mean forecast log skill, averaged over the two sensors, three horizons, six held-out blocks, and six shrinkage settings, is summarized below.

| Window (s) | Mean forecast log skill (nats) |
|---:|---:|
| 30 | **+0.0915** |
| 45 | +0.0597 |
| 60 | +0.0382 |
| 75 | +0.0404 |
| 90 | +0.0325 |
| 105 | +0.0310 |
| 120 | +0.0144 |

For every shrinkage coefficient considered individually, the highest aggregate forecast log skill occurs at 30 seconds. The best observed configuration is $W=30$, $\lambda=0.75$, with a score of +0.1068 nats. Its recording-level bootstrap interval is [−0.102, +0.323], however, so even this configuration does not establish a clear improvement over persistence.

![Forecast log skill and mean absolute error gain relative to persistence](outputs/study1/forecast_skill.png)

**Figure 4. The two forecast criteria give different answers.** Purple favors the HMM and orange favors persistence. Each cell averages both sensors and all three horizons within each block, then weights blocks equally. The 30 s window maximizes log skill in every row, while every mean absolute error gain is negative. The panels use different units and color scales.

The results are also dependent on the prediction horizon. For example, the 30 second, $\lambda=0.1$ model has negative log skill for 30 second GPU temperature forecasts (approximately −0.473 nats), but positive skill for 120 second GPU forecasts (+0.263). Short-horizon persistence is difficult to outperform because of thermal inertia. More generally, none of the 42 configurations achieves lower recording averaged MAE than persistence on any of the six sensor horizon tasks.

This limitation is consistent with the forecast construction. The HMM summarizes the past in its discrete state posterior and predicts future temperatures using state conditional marginal distributions. It does not explicitly propagate the current continuous temperature within a state. Two operating trajectories assigned to the same latent state may have substantially different temperatures, but the conditional future distribution does not preserve that distinction beyond its influence on the state posterior. The HMM is an operational state estimator, not a dedicated thermal dynamics model.

**Finding:** within the tested 30--120 second range, longer temporal windows provide no consistent benefit in forecasting the common physical observables. The strong improvement in joint observation likelihood from covariance learning also does not imply a corresponding improvement in temperature prediction.

### 4.4. Guard behavior depends on an independently chosen time scale

When the HMM and FSM receive derivatives calculated over the same feature window, longer windows generally increase disagreement. Holding the FSM window fixed at 30 seconds reduces this disagreement in every one of the 36 longer-window configurations.

| HMM window (s) | Matched window disagreement | Fixed window disagreement |
|---:|---:|---:|
| 30 | 12.55% | 12.55% |
| 45 | 13.33% | 10.66% |
| 60 | 17.98% | 14.66% |
| 75 | 17.53% | 12.93% |
| 90 | 19.00% | 13.23% |
| 105 | 27.10% | 20.39% |
| 120 | 35.24% | 29.83% |

The table averages recording-level disagreement rates across shrinkage coefficients. The matched and fixed versions receive identical MAP trajectories, the improvement therefore arises from changing the guard inputs rather than retraining the HMM.

![Reduction and residual disagreement with fixed guards](outputs/study1/guard_window_effect.png)

**Figure 5. Fixing the guard window reduces disagreement in all 36 longer-window configurations.** The left panel subtracts fixed from matched disagreement in percentage points. The right shows the percentage of time the fixed FSM still disagrees with MAP. At 120 s and λ = 0.5, disagreement falls by 2.12 points yet remains above 55%. Agreement alone cannot establish state accuracy.

At $W=120$ s and $\lambda=0.75$, fixed window guards reduce disagreement from 9.90% to 2.76%, and the longest uninterrupted disagreement decreases from 118 to 39 seconds. Both versions detect all 24 evaluated workload events. Thus, longer HMM histories do not inherently produce poor guarded behavior: the guard time scale can be a substantial contributor.

However, the guard adjustment is not sufficient for every configuration:

| Shrinkage at 120 s | Matched disagreement | Fixed disagreement | Matched events | Fixed events |
|---:|---:|---:|---:|---:|
| 0 | 33.60% | 28.22% | 18/24 | 18/24 |
| 0.1 | 34.04% | 27.18% | 18/24 | 20/24 |
| 0.25 | 48.67% | 44.76% | 12/24 | 12/24 |
| 0.5 | 57.47% | 55.35% | 10/24 | 10/24 |
| 0.75 | 9.90% | 2.76% | 24/24 | 24/24 |
| 1 | 27.78% | 20.71% | 24/24 | 24/24 |

For $\lambda=0.5$ at 120 seconds, the raw MAP trajectory detects only five of twelve workload onsets, despite detecting all twelve terminations. Both versions of the guarded FSM remain in `IDLE` for the entire scored interval in four of the six held-out blocks. The longest disagreement lasts 931 seconds.

The failure has two possible origins. The MAP estimator may briefly propose a legal intermediate state which is rejected by a guard, or it may never report that intermediate state at all. In either case, the FSM can remain in an outdated state, from which the subsequent MAP candidates are not admissible. Because the FSM only considers the current MAP candidate, there is no general recovery mechanism. A legal transition structure in the latent HMM does not guarantee legal transitions in the sequence of marginal MAP estimates, nor does it guarantee that a separate guarded estimator can follow them.

At 30 seconds, all six shrinkage configurations detect all twelve workload onsets and all twelve terminations in the guarded output. Their median onset and cooling detection delays are 3.5 and 2 seconds, respectively.

**Finding:** temporal requirements differ between statistical inference and deterministic constraints. Decoupling their feature windows can improve agreement, but persistent blocking also reveals a limitation of applying guards to an independently evolving MAP trajectory. Guarded/MAP agreement must not be interpreted as state accuracy in isolation.

### 4.5. Covariance changes the contribution of individual sensor groups

To examine measurement redundancy, we calculate the Bhattacharyya distance between Gaussian emissions for states adjacent in the transition topology. For two Gaussian distributions with mean difference $\delta=\mu_i-\mu_j$ and average covariance $\overline\Sigma=(\Sigma_i+\Sigma_j)/2$,

$$
D_B(i,j)=\frac18\delta^\top\overline\Sigma^{-1}\delta+
\frac12\log\frac{\det\overline\Sigma}{\sqrt{\det\Sigma_i\det\Sigma_j}}.
$$

Removing a group of features corresponds to marginalizing the Gaussian distributions onto the retained coordinates, rather than setting the removed features to zero. If $D_B^{(-G)}$ denotes the remaining distance after removing sensor group $G$, the relative loss is

$$
L_G=1-\frac{D_B^{(-G)}}{D_B}.
$$

The groups include CPU load and its slope, GPU load, CPU temperature and its slope, GPU temperature and its slope, fan speed and its slope, all thermal measurements, and all temporal derivatives.

At 30 seconds, reducing shrinkage decreases the relative contribution of thermal measurements to the separation of `IDLE` and `COOLING`. However, reporting relative loss alone would obscure an important distinction:

| State pair | Shrinkage | Full distance | Distance without all thermal features | Relative loss |
|---|---:|---:|---:|---:|
| IDLE / COOLING | 1 | 5.457 | 2.286 | 58.1% |
| | 0.1 | 3.731 | 2.128 | 43.0% |
| | 0 | 3.562 | 2.074 | 41.8% |
| THERMAL_RESPONSE / THERMAL_STEADY | 1 | 3.429 | 1.330 | 61.2% |
| | 0.1 | 2.463 | 1.372 | 44.3% |
| | 0 | 2.411 | 1.375 | 43.0% |

![Mean relative loss of separation by feature group](outputs/study1/grouped_ablation.png)

**Figure 6. Feature groups contribute differently as shrinkage changes.** Shading shows the mean percentage of Bhattacharyya distance lost across adjacent state pairs at 30 s. Each group is removed separately. Groups overlap, so percentages need not sum to 100%.

![Full and remaining distances for two state pairs](outputs/study1/thermal_separation.png)

**Figure 7. A smaller percentage loss can conceal weaker separation.** Shading gives the absolute distance lost when CPU and GPU temperatures and their slopes are removed. Compare the dashed curves at λ = 0 and λ = 1. Under full covariance the remaining distance falls for IDLE versus COOLING and rises slightly for THERMAL_RESPONSE versus THERMAL_STEADY.

For the first pair, full covariance produces a smaller relative loss, but also a smaller absolute remaining separation. For the second pair, the remaining separation is slightly larger. These results are consistent with covariance changing how information shared by multiple sensors contributes to the emission distributions. Since all models were fitted independently, changes in separation also reflect changes in estimated means and marginal variances, not solely the off diagonal covariance entries.

**Finding:** learning covariance changes the relative dependence of state separation on sensor groups. This motivates investigating resilience to missing measurements, but the present ablation is an analysis of fitted distributions, not an experiment on corrupted telemetry or a demonstration of improved noise tolerance.

## 5. Implications for model selection

There is no single configuration that optimizes every criterion.

| Objective | Best observed result or configuration |
|---|---|
| Held-out feature likelihood at 30 s | $\lambda=0$ (nearly tied with 0.1) |
| Held-out feature likelihood at 120 s | $\lambda=0.25$ |
| Aggregate temperature forecast log skill | $W=30$, $\lambda=0.75$ |
| Smallest train–validation likelihood gap at 30 s | $\lambda=0.75$ |
| Lowest fixed-guard disagreement | $W=120$, $\lambda=0.75$ (2.76%) |
| Complete guarded workload event detection at 30 s | All six shrinkage coefficients (24/24 events) |

The 30 second window is a reasonable working choice for subsequent experiments because it combines the highest observed aggregate forecast skill at every shrinkage level with reliable detection of the evaluated workload events. It is not necessarily optimal for every operational objective, and the study does not examine windows shorter than 30 seconds.

For covariance, the results justify retaining a correlated model rather than relying exclusively on diagonal emissions. A configuration with $\lambda=0.1$ offers nearly the same held-out likelihood as zero shrinkage at the 30-second window, with lower covariance condition numbers. Stronger shrinkage, such as $\lambda=0.75$, is also a useful reference because its likelihood gains are consistent across evaluation blocks and its aggregate forecast score is competitive. The diagonal model remains an essential baseline. These are development choices based on the observed trade offs, not independently established optimal settings.

## 6. Conclusion

The study establishes that choices made in temporal feature extraction and covariance regularization have measurable, and sometimes competing, effects on the operational state model.

1. Learning state dependent covariance improves held-out observation likelihood relative to diagonal covariance throughout the tested parameter grid.
2. The shrinkage coefficient maximizing held-out likelihood tends to increase with the temporal window.
3. Increasing temporal context beyond 30 seconds provides no consistent improvement in aggregate temperature forecasting, and even the best model does not consistently outperform persistence.
4. Separating the temporal window used by the guards from that used by the HMM reduces disagreement in every longer window configuration. Some failures nevertheless remain because the guarded estimator can become unable to follow the MAP trajectory.
5. Covariance changes the contribution of correlated sensor groups to emission separation, providing a mathematical motivation for studying measurement robustness separately.

The central conclusion is that a better generative fit does not necessarily yield better predictions or more reliable operational state reports. Model selection must therefore consider statistical generalization, responsiveness, and the interaction between probabilistic inference and deterministic constraints, rather than optimizing a single likelihood objective.

## Reproducibility

The experiment can be reproduced with:

```bash
uv run python -m state_model.analysis.study1 \
    --csv data/synthetic/synthetic_omen_telemetry.csv \
    --out outputs/study1 \
    --windows 30 45 60 75 90 105 120 \
    --shrinkages 0 0.1 0.25 0.5 0.75 1 \
    --horizons 30 60 120 \
    --iterations 15 \
    --warmup 119 \
    --holdout 0.25 \
    --seed 42 \
    --event-limit 120 \
    --bootstrap 2000
```

The numerical results in this report are derived from the completed Study 1 outputs, with equal weight recording averages for likelihood, aggregate forecast scores and disagreement. Event counts are pooled across blocks. Supplementary direct shrinkage contrasts are calculated from the per-recording likelihoods in `summary.json`.

- [Study summary](outputs/study1/summary.json) — full per-model and per-recording results.
- [Configuration table](outputs/study1/configurations.csv) — one row per configuration.
- [Paired comparisons](outputs/study1/paired_comparisons.csv) — effect sizes and bootstrap intervals.
- [Data split](outputs/study1/split.json) — recording boundaries and partition membership.
- [CPU temperature forecasting](outputs/study1/forecast_cpu_temp.png), [GPU temperature forecasting](outputs/study1/forecast_gpu_temp.png), [event detection](outputs/study1/event_detection.png), [guard disagreement](outputs/study1/guard_disagreement.png), [state agreement](outputs/study1/state_agreement.png), and [state timelines](outputs/study1/timelines.png).
