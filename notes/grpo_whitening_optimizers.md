# Whitening optimizers for GRPO

*December 6, 2026*

Statistical whitening ([arXiv:2610.24839](https://arxiv.org/abs/2610.24839)) has three steps.
We choose a model for the gradient distribution, track it by KL-regularized maximum likelihood,
and step along the whitened mean. Here we choose the model from the structure of the GRPO
gradient. Background is in [robust_covariance_research.tex](robust_covariance_research.tex) and
[grpo_gradient_properties.ipynb](../notebooks/grpo_gradient_properties.ipynb).

## 1. Setup

The sampled actor gradient, in ascent convention, is $g_t=m_t+\epsilon_t$, with
$\operatorname{Cov}(\epsilon_t)=V_t$. The whitened step is

$$
d_t=(\hat V_t+\tau I)^{-1/2}\hat m_t,\qquad \theta_{t+1}=\theta_t+\eta d_t .
$$

The diagonal model gives an Adam-like method. The Kronecker model gives MN/MND.

## 2. Structure of the GRPO gradient

**One group.** A prompt has $K$ responses with $M$ successes. Let $f=M/K$ and
$s_M^2=Kf(1-f)/(K-1)$. The group gradient is

$$
G_K=c_M(\bar S_1-\bar S_0),\qquad c_M=\frac{f(1-f)}{s_M},
$$

where $\bar S_r$ is the mean score of responses with reward $r$. If $M=0$ or $M=K$, then
$G_K=0$.

**Equal variance.** Suppose both classes have score covariance $\Sigma$. Then

$$
c_M^2=\frac{f(1-f)(K-1)}{K},\qquad
\operatorname{Cov}(\bar S_1-\bar S_0)=\frac{\Sigma}{Kf(1-f)},\qquad
\operatorname{Cov}(G_K\mid M)=\frac{K-1}{K^2}\Sigma .
$$

Every mixed group adds the same noise, whatever $M$ is.

**One batch.** A batch has $J$ groups, of which $n_t$ are mixed. Let $\mu$ be the expected
gradient per mixed group and $\Sigma'=(K-1)\Sigma/K^2$. With the sequence-mean reduction,

$$
g_t\mid n_t\sim\mathcal N\!\Big(\frac{n_t}{J}\mu,\;\frac{n_t}{J^2}\Sigma'\Big).
$$

The mean and the noise both scale with $n_t$, and $n_t$ is observed.

**Kurtosis.** If $X=\sqrt v\,Z$ with $Z\sim\mathcal N(0,1)$ and $v$ random, then
$\mathbb EX^2=\mathbb Ev$ and $\mathbb EX^4=3\,\mathbb Ev^2$, so

$$
\text{excess kurtosis}=3\,\frac{\operatorname{Var}(v)}{(\mathbb Ev)^2}.
$$

A mixture of Gaussians with different variances has heavy tails. Here $v\propto n_t$ and
$n_t\sim\operatorname{Bin}(J,\pi)$, so

$$
\text{excess kurtosis}\approx\frac{3(1-\pi)}{J\pi}.
$$

At SFT, $J=64$ and $\pi=.049$, so on average 3.1 groups per batch are mixed. The formula gives
$0.91$. The measured value is $0.96$. Most of the observed tail comes from variation in $n_t$.
The formula ignores token-mean weighting and the KL term. It predicts that kurtosis falls as
$\pi$ grows. Step 500 (0.13–0.15) fits $\pi\approx .25$.

## 3. Why robust estimators fail here

A Student model assumes $g_t\mid\lambda_t\sim\mathcal N(m,S/\lambda_t)$: one mean, random
scale. It infers $\lambda_t$ from the residual and down-weights large residuals. Robust
M-estimators (Huber, signed rank, Catoni) clip the innovation. They converge to the point where
$\mathbb E\phi=0$, which equals the mean only under symmetric noise.

Both fail for GRPO, for three reasons.

1. *Mean and scale move together.* Down-weighting noisy batches down-weights the batches with
   the most signal. A batch with $n_t=0$ has a small residual, so it gets the largest weight and
   carries no reward signal. At SFT this happens in 5% of batches.
2. *The objective needs the mean.* The policy gradient is $\mathbb Eg=\pi\mu$. The gradient is
   zero-inflated and skewed, so a robust location is biased toward zero. In synthetic rare-signal
   tests, Student momentum had bias $-0.19$ on the signal coordinate.
3. *The tails are mild.* Excess kurtosis is at most 1.1. Robust scores reduced frozen error by
   at most 6%. A slower EMA reduced it by 13%, but tracked shifts worse. The bottlenecks are
   noise/signal of 50–380 and drift.

Robust scores remain useful as a guard against numerical spikes.

## 4. Hurdle tracking

Write $m=\pi\mu$, where $\pi=\mathbb En_t/J$. For $n_t>0$, observe

$$
u_t=\frac{J}{n_t}g_t\sim\mathcal N\!\Big(\mu,\frac{\Sigma'}{n_t}\Big).
$$

Batches with more mixed groups are more precise observations of $\mu$. With forgetting factor
$\beta$, the regularized MLE is weighted least squares:

$$
W_t=\beta W_{t-1}+n_t,\qquad
\hat\mu_t=\hat\mu_{t-1}+\frac{n_t}{W_t}(u_t-\hat\mu_{t-1}),\qquad
\hat\pi_t=\beta_\pi\hat\pi_{t-1}+(1-\beta_\pi)\frac{n_t}{J}.
$$

Equivalently, $\hat\mu_t=J\sum_s\beta^{t-s}g_s/\sum_s\beta^{t-s}n_s$, a ratio estimator. A
batch with $n_t=0$ leaves $\hat\mu$ unchanged and lowers $\hat\pi$. The mean estimate is
$\hat m=\hat\pi\hat\mu$.

For the token-mean loss, replace the model by $g_t\sim\mathcal N(a_t\mu,v_t\Sigma')$. Here
$v_t\propto\sum_iA_i^2L_i/T_t^2$, where $A_i$ is the advantage and $L_i$ the length of
response $i$, and $T_t=\sum_iL_i$. The weight $n_t$ becomes $a_t^2/v_t$. Take $a_t$ to be the
token share of mixed groups, and verify by regression on probe gradients.

Track the covariance on standardized residuals $(g_t-a_t\hat\mu)/\sqrt{v_t}$. Ignoring a rank-one
term, $V\approx\pi\Sigma'/J$, so

$$
d=V^{-1/2}\hat m=\sqrt{\hat\pi J}\;\Sigma'^{-1/2}\hat\mu .
$$

The step length grows as $\sqrt\pi$. Treat the KL gradient separately; its noise trace is
$10^{-4}$ of the reward trace.

The weights on $g_t$ are nearly uniform, so $\hat m$ is only slightly better than an EMA. The
gains are elsewhere: no informative batch is down-weighted, the per-batch noise level is
correct, and the step has the $\sqrt\pi$ scaling.

## 5. Within-batch covariance and step-driven drift

**Covariance.** The paper's tracker uses one gradient per step. A GRPO batch splits into $J$
independent shards with $g_{t,j}\sim\mathcal N(m_t,JV_t)$. The regularized MLE gives

$$
\hat V^+=\beta_V\hat V+(1-\beta_V)\frac{1}{J(J-1)}\sum_{j=1}^J(g_{t,j}-g_t)(g_{t,j}-g_t)^\top .
$$

Each step contributes $J-1$ degrees of freedom, so $\beta_V$ can be small. Drift in $m_t$ does
not enter $\hat V$. Diagonal storage costs two buffers. MND costs $J$ Gram products per matrix.
The split-half appendix of the note is $J=2$.

**Mean: regularized MLE with a varying weight.** We keep the paper's regularized MLE for the
mean and choose its weight $\beta$ each step. The Kalman filter tells us how to choose it.

*Fixed weight.* Hold $V$ fixed. The paper's mean update solves

$$
\min_m\;(1-\beta)\,\tfrac12\|g_t-m\|^2_{V^{-1}}+\beta\,\mathrm{KL}\big(\mathcal N(m_-,V)\,\|\,\mathcal N(m,V)\big).
$$

With equal covariances the KL term is $\tfrac12\|m-m_-\|^2_{V^{-1}}$, so
$m=m_-+(1-\beta)(g_t-m_-)$. This is an EMA.

*The same objective as Bayes.* Divide by $1-\beta$. The penalty is a Gaussian prior on $m$,
centered at $m_-$ with covariance $P^-=\frac{1-\beta}{\beta}V$. The data term is an
observation with noise covariance $R=V$. The MAP estimate is a Kalman update with gain

$$
k=\frac{P^-}{P^-+R}=1-\beta .
$$

A fixed $\beta$ fixes the prior uncertainty at a constant multiple of the noise. It assumes the
mean drifts by the same relative amount every step.

*Computed weight.* Model the drift as $m_t=m_{t-1}+w_t$ with $w_t\sim\mathcal N(0,Q_t)$. The
Kalman filter computes the prior uncertainty instead of fixing it:

$$
P^-_t=P_{t-1}+Q_t,\qquad \beta_t=\frac{R_t}{P^-_t+R_t},\qquad P_t=(1-\beta_t)P^-_t .
$$

The regularized MLE is unchanged; only its KL weight $\beta_t$ varies. This matters because no
single $\beta$ works. A slow EMA was best on frozen probes and worst after shifts.

*Drift from the step.* The mean changes because $\theta$ changes, roughly as
$\Delta m\approx H\Delta\theta$. We know $\Delta\theta$, so we let the drift scale with the last
step:

$$
Q_t=q_t\Sigma',\qquad q_t=c\,\frac{\eta^2\|d_{t-1}\|^2}{p}.
$$

The scalar $c$ is fit by one-step predictive likelihood. A variant uses the measured policy KL
in place of $\eta^2\|d_{t-1}\|^2$.

*Scalar recursion.* Combine this with the hurdle observation of §4,
$u_t\sim\mathcal N(\mu,\Sigma'/n_t)$. Then $R_t=\Sigma'/n_t$, $Q_t=q_t\Sigma'$ and
$P_t=p_t\Sigma'$ are all multiples of $\Sigma'$. The filter reduces to one scalar recursion per
block:

$$
k_t=\frac{p_{t-1}+q_t}{p_{t-1}+q_t+1/n_t},\qquad
\hat\mu_t=\hat\mu_{t-1}+k_t(u_t-\hat\mu_{t-1}),\qquad
p_t=(1-k_t)(p_{t-1}+q_t).
$$

This is the regularized MLE with $\beta_t=1-k_t$.

- $n_t$ sets how much one batch is worth.
- $q_t$ sets how far the target moved since the last step.
- $n_t=0$ gives $k_t=0$: $\hat\mu$ stays put while $p_t$ grows by $q_t$, so the next informative
  batch counts more.

Large steps shorten the memory; small steps lengthen it.

*Why not the same treatment for $V$?* A computed weight is possible for $V$ but not needed. Each
step already gives $J-1$ degrees of freedom for $V$. The residuals within a step contain no
drift. A fixed $\beta_V$ suffices.

*What is essential.* Three things matter:

1. The observation weight $n_t$.
2. A KL weight $\beta_t$ that depends on how far the policy moved.
3. The uncertainty $p_t$, which the shrinkage in §7 uses.

The name "Kalman filter" is only a convenience. The method is the paper's regularized MLE with
$\beta_t$ given by the recursion above.

## 6. A baseline that minimizes whitened variance

Replace the group-mean baseline by a cross-group baseline $b$:

$$
\hat g_b=\frac1N\sum_{i=1}^N(R_i-b)S_i .
$$

Since $\mathbb E_\pi S_i=0$, $\hat g_b$ is unbiased for any fixed $b$. Minimizing
$\operatorname{tr}(B^{-1}\operatorname{Cov}\hat g_b)$, the error that enters the whitened step,
gives

$$
b^\star=\frac{\mathbb E\big[R\,\|S\|^2_{B^{-1}}\big]}{\mathbb E\big[\|S\|^2_{B^{-1}}\big]}
\approx\frac{\sum_iR_iL_i}{\sum_iL_i}.
$$

The whitening matrix determines the baseline. Fit $b^\star$ on the other half of the batch to
keep the estimator unbiased. All-fail groups, 95% of groups at SFT, now contribute. In synthetic
rare-success tests, error fell from $.556$ to $.018$. The target is $\nabla J$, not the
normalized GRPO objective, so this requires a separate live comparison.

## 7. Shrinkage of the whitened step

Put the prior $m_b\sim\mathcal N(0,s_b^2S_b)$ on each block $b$ of size $p_b$. The tracker error
is $P_b=p_t\Sigma'_b$ from §5. For a fixed-$\beta$ EMA it is $S_b/n_{\rm eff}$, with
$n_{\rm eff}=(1+\beta)/(1-\beta)$. The positive-part
James–Stein estimate is

$$
d_b\leftarrow\Big(1-\frac{p_b-2}{n_{\rm eff}\|d_b\|^2}\Big)_+d_b .
$$

With the recursion of §5, the error of $d_b$ has covariance $\hat\pi Jp_t\,I$, so replace
$1/n_{\rm eff}$ by $\hat\pi Jp_t$. Blocks with no signal take no step. For $p_b\ge3$ this lowers the error in the Gaussian model.

## 8. Algorithm

At each step $t$:

1. Compute shard gradients $g_{t,j}$, their mean $g_t$, and $n_t$, $a_t$, $v_t$.
2. Update $\hat V$ from the within-batch covariance.
3. Update $\hat\pi$.
4. Update $\hat\mu$ and $p_t$ by the scalar recursion of §5, with $q_t=c\,\eta^2\|d_{t-1}\|^2/p$.
5. Set $d=(\hat V+\tau I)^{-1/2}\hat\pi\hat\mu$, and add the KL gradient.
6. Shrink each block of $d$.
7. Set $\theta\leftarrow\theta+\eta d$.

The baseline of §6 is a separate experiment.

## 9. Experiments

| Test | Data | Cost |
|---|---|---|
| Kurtosis vs. $3(1-\pi)/(J\pi)$ at all 25 probes | Existing probes | CPU |
| Hurdle replay; refit $\nu$ to standardized residuals (should rise from 6 to above 30) | Existing probes with success histograms | CPU |
| Shrinkage replay | Existing probes | CPU |
| Fit drift coefficient $c$ | Training traces with update norms | CPU |
| Within-batch covariance, $J=8$ | New per-shard probe sketches | Small GPU |
| Full method vs. tuned Muon and AdamW: tokens to two dev evaluations $\ge3\%$ pass@1 (Muon 147M, AdamW 206M) | Live runs | GPU |
| Cross-group baseline | Live runs | GPU |

We do not pursue further robust score functions, median of means, or weights estimated from
residuals.
