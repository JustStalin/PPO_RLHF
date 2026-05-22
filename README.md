# GDCA-PPO-RLHF

 **Gated Detached Critic Adapter PPO for RLHF**.


```python
h_v = lambda_ * h + (1.0 - lambda_) * h.detach()
lambda_ = sigmoid(alpha)
value = value_head(critic_adapter(h_v))
```

## Структура

```text
gdca_ppo_rlhf/
  modeling.py   # GDCA actor-critic модель
  ppo.py        # logprobs, KL rewards, GAE, PPO losses
  rewards.py    # простой heuristic RM и frozen HF reward wrapper
  trainer.py    # короткий PPO-RLHF trainer
notebooks/
  gdca_ppo_rlhf_colab.ipynb
```


## Reward model

Формально твоя текущая архитектура:


## 1. Последовательность

Дан prompt:

$$
x = (x_1,\dots,x_m)
$$

Модель генерирует ответ:

$$
y = (y_1,\dots,y_T)
$$

Полный вход:

$$
X = [x,y]
$$

---

## 2. Actor / policy

Actor — causal LM:

$$
\pi_\theta(y_t \mid s_t)
$$

где состояние:

$$
s_t = (x, y_{<t})
$$

Параметры actor:

$$
\theta = \{\theta_{body}, \theta_{LM}\}
$$

Backbone строит hidden states:

$$
H = Transformer_{\theta_{body}}(X)
$$

Для токена ответа:

$$
h_t = h_{m+t-1}
$$

Actor logits:

$$
o_t = W_{LM}h_t
$$

Policy:

$$
\pi_\theta(\cdot \mid s_t) = softmax(o_t)
$$

Log-prob выбранного токена:

$$
\ell_t^\theta = \log \pi_\theta(y_t \mid s_t)
$$

---

## 3. Reference model

Есть frozen reference model:

$$
\pi_{ref}
$$

Она считает:

$$
\ell_t^{ref} = \log \pi_{ref}(y_t \mid s_t)
$$

KL-сигнал по токену:

$$
k_t = \ell_t^\theta - \ell_t^{ref}
$$

---

## 4. Gated detached critic

Critic использует тот же hidden state, но через gated stop-gradient:

$$
h_t^V =
\lambda h_t + (1-\lambda)SG(h_t)
$$

где:

$$
\lambda = \sigma(\alpha)
$$

В forward pass:

$$
h_t^V = h_t
$$

Но в backward pass:

$$
\frac{\partial h_t^V}{\partial h_t} = \lambda
$$

Значит value loss влияет на shared backbone только частично:

$$
\nabla_{\theta_{body}} L_{value}
=
\lambda
\nabla_{\theta_{body}} L_{value}^{shared}
$$

---

## 5. Critic adapter

Critic не является просто линейной value head. Сначала применяется adapter:

$$
z_t = Adapter_\phi(h_t^V)
$$

В реализации это bottleneck residual adapter:

$$
z_t =
h_t^V
+
W_{up}
\sigma
(
W_{down}h_t^V + b_{down}
)
+
b_{up}
$$

где:

$$
\phi_{adapter} = \{W_{down}, b_{down}, W_{up}, b_{up}\}
$$

---

## 6. Value head

Value estimate:

$$
V_\phi(s_t) = W_V z_t + b_V
$$

Итого critic:

$$
V_\phi(s_t)
=
W_V
Adapter_{\phi}
\left(
\lambda h_t + (1-\lambda)SG(h_t)
\right)
+
b_V
$$

Это центральная формула архитектуры.

---

## 7. Frozen LLM reward model

Reward model теперь тоже LLM, но замороженная:

$$
RM_\psi
$$

где:

$$
\nabla_\psi = 0
$$

Для пары prompt-response строится judge prompt:

$$
q = JudgePrompt(x, y)
$$

Есть множество оценочных меток:

$$
C = \{c_1,\dots,c_K\}
$$

Например:

$$
C =
\{
\text{terrible},
\text{bad},
\text{okay},
\text{good},
\text{excellent}
\}
$$

Каждой метке соответствует численный score:

$$
r_i \in [-1,1]
$$

Например:

$$
(-1, -0.5, 0, 0.5, 1)
$$

LLM reward model считает likelihood каждой метки:

$$
a_i =
\frac{1}{|c_i|}
\sum_{j=1}^{|c_i|}
\log RM_\psi(c_{i,j} \mid q, c_{i,<j})
$$

Затем:

$$
p_i =
softmax
\left(
\frac{a_i}{\tau}
\right)
$$

И sequence-level reward:

$$
R_{RM}(x,y)
=
\sum_{i=1}^{K}
p_i r_i
$$

То есть reward model возвращает один scalar за весь ответ:

$$
RM_\psi(x,y) \rightarrow \mathbb{R}
$$

---

## 8. KL-penalized token rewards

Reward model дает reward только за весь ответ, поэтому PPO reward строится по токенам:

$$
r_t =
-\beta k_t
+
\mathbf{1}_{t=T}R_{RM}(x,y)
$$

То есть:

$$
r_t = -\beta(\ell_t^\theta - \ell_t^{ref}), \quad t<T
$$

$$
r_T =
R_{RM}(x,y)
-
\beta(\ell_T^\theta - \ell_T^{ref})
$$

---

## 9. Returns и advantage

Returns:

$$
G_t =
\sum_{j=t}^{T}
\gamma^{j-t}r_j
$$

GAE advantage:

$$
A_t =
\sum_{l=0}^{T-t}
(\gamma \eta)^l
\delta_{t+l}
$$

где:

$$
\delta_t =
r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)
$$

и:

$$
V_\phi(s_{T+1}) = 0
$$

Здесь $\eta$ — GAE lambda, не путать с gate $\lambda$.

---

## 10. PPO ratio

Во время rollout сохраняется old log-prob:

$$
\ell_t^{old}
=
\log \pi_{old}(y_t \mid s_t)
$$

PPO ratio:

$$
\rho_t(\theta)
=
\exp(\ell_t^\theta - \ell_t^{old})
$$

---

## 11. Policy loss

Clipped PPO loss:

$$
L_{policy}
=
-
\frac{1}{T}
\sum_{t=1}^{T}
\min
\left(
\rho_t A_t,
clip(\rho_t, 1-\epsilon, 1+\epsilon)A_t
\right)
$$

---

## 12. Value loss

Value target:

$$
V_t^{target} = G_t
$$

или GAE-return:

$$
V_t^{target} = A_t + V_\phi(s_t)
$$

Value loss:

$$
L_{value}
=
\frac{1}{T}
\sum_{t=1}^{T}
\left(
V_\phi(s_t) - V_t^{target}
\right)^2
$$

Но из-за gated detach:

$$
\nabla_{\theta_{body}}L_{value}
=
\lambda
\nabla_{\theta_{body}}L_{value}^{shared}
$$

---

## 13. Entropy bonus

Entropy:

$$
H_t =
-
\sum_v
\pi_\theta(v \mid s_t)
\log \pi_\theta(v \mid s_t)
$$

Средняя entropy:

$$
L_{entropy}
=
\frac{1}{T}
\sum_{t=1}^{T}
H_t
$$

---

## 14. Gate regularization

Gate regularization:

$$
L_{gate}
=
\max(0, \lambda - \lambda_{max})^2
$$

или более жестко:

$$
L_{gate} = \lambda^2
$$

---

## 15. Total loss

В основном варианте KL уже встроен в reward:

$$
L_{total}
=
L_{policy}
+
c_V L_{value}
-
c_H L_{entropy}
+
c_G L_{gate}
$$

Где:

$$
r_t
=
-\beta(\ell_t^\theta - \ell_t^{ref})
+
\mathbf{1}_{t=T}R_{RM}(x,y)
$$

---

## 16. Gradient flow

Actor loss обновляет:

$$
\theta_{body}, \theta_{LM}
$$

Critic loss обновляет:

$$
\phi_{adapter}, \phi_V
$$

Backbone от critic loss получает только gated gradient:

$$
\nabla_{\theta_{body}}L_{value}
=
\lambda
\nabla_{\theta_{body}}L_{value}^{shared}
$$

Reward model frozen:

$$
\nabla_\psi = 0
$$

Reference model frozen:

$$
\nabla_{\theta_{ref}} = 0
$$

---

Кратко:

$$
\boxed{
V_\phi(s_t)
=
W_V
Adapter_\phi
\left(
\lambda h_t + (1-\lambda)SG(h_t)
\right)
+
b_V
}
$$

и:

$$
\boxed{
R_{RM}(x,y)
=
\sum_i
softmax
\left(
\frac{
\log RM_\psi(c_i \mid JudgePrompt(x,y))
}{\tau}
\right)
r_i
}
$$

