# Acrobot swing-up and stabilization using DDP

This project implements Differential Dynamic Programming (DDP) to swing an
acrobot from rest in the downward position to the fully extended upright
position. It compares DDP with iLQR, then evaluates whether the resulting
feedback controller can complete the maneuver and keep the arm upright.

The implementation follows [the project manual](Acrobot%20Project%20-%20DDP%20Vs%20iLQR.pdf).
The code for the robot's model, optimization, comparisons, and evaluation are all in
[Acrobot_DDP.ipynb](Acrobot_DDP.ipynb).

![DDP swing-up with feedback, followed by a five-second LQR hold](visual_outputs/acrobot_swingup_hold.gif)

## Model and objective

The acrobot has two links and one motor, located at the elbow. The shoulder is
unactuated. Both links have mass 1 kg and length 1 m, with their centers of mass
at half-length and moments of inertia `m l² / 12`. Joints are ideal, friction is
neglected, and gravity is 9.81 m/s².

The state is `x = [q1, q2, q1_dot, q2_dot]`, where `q1` is measured from the
downward vertical and `q2` is the relative elbow angle. The initial state is
`[0, 0, 0, 0]`; the target is `[π, 0, 0, 0]`. Since the motor acts on the relative
angle `q2`, its virtual work is `u δq2`, giving generalized forces `[0, u]`.

The equations of motion are integrated with fourth-order Runge–Kutta (RK4),
with torque held constant over each control interval. Equilibrium checks and an
unforced energy-conservation simulation are included in the notebook.

The objective penalizes state error and torque throughout the maneuver, with a
larger state penalty at the final time:

$$
J = \frac{\Delta t}{2}\sum_{k=0}^{N-1}
\left[(x_k-x_g)^\top Q(x_k-x_g)+r u_k^2\right]
+\frac12(x_N-x_g)^\top Q_N(x_N-x_g).
$$

| Setting | Value used in the main comparison |
| --- | --- |
| Maneuver duration | 6 s |
| Control interval | 0.02 s, giving 300 intervals |
| Running state weight `Q` | `diag(1, 1, 0.1, 0.1)` |
| Torque weight `r` | `0.1` |
| Terminal weight `QN` | `diag(1000, 1000, 100, 100)` |
| Control-correction tolerance | `1e-3` |
| Relative objective-reduction tolerance | `1e-6` |
| Maximum solver iterations | 600 |

The six-second horizon follows the brief's suggested starting point. The weight
sweeps examine the trade-off between reaching the target and using torque;
`r = 0.1` reduces peak torque compared with the `r = 0.01` baseline. The terminal
penalty is soft, so reaching the target exactly is not guaranteed. There is no
hard torque constraint.

## DDP and iLQR

JAX computes derivatives of the discrete dynamics in double precision. Full DDP
retains the second-derivative dynamics terms in the backward recursion; the
iLQR option omits them. Both use regularization and a forward rollout with line
search, with the same dynamics, cost, initial guesses, and stopping rules.

Five initial torque sequences are tested: zero, small Gaussian noise, larger
Gaussian noise, a sinusoid, and a sign-based heuristic. Parameter sweeps also
vary the cost weights and horizon. The notebook records objective value,
iterations, solve time, terminal error, peak torque, and solver status.

For zero initial torque, the saved comparison gives:

| Metric | DDP | iLQR |
| --- | ---: | ---: |
| Objective | 32.6169 | 32.6169 |
| Iterations | 176 | 519 |
| Reported solve time | 2.37 s | 1.29 s |
| Terminal state-error norm | 0.00225 | 0.00225 |
| Peak torque | 11.78 N·m | 11.78 N·m |

DDP reaches the same objective in fewer iterations, but takes longer in this
run. The times are specific to the recorded environment and can include JIT
compilation within each solve. With the large random initial guess, DDP finds a
lower-cost solution (`J = 28.4597`), while iLQR returns `J = 32.6169`. These
results show that the initial guess matters; neither method guarantees a global
minimum.

![DDP and iLQR convergence for zero and large random initial guesses](visual_outputs/fig_convergence.png)

Each objective-gap curve uses its own run's final cost as the reference.

Unsuccessful cases are retained in the baseline-weight sweeps (`r = 0.01`).
Increasing both running velocity weights to `1.0` reaches the 600-iteration limit with terminal
error approximately `0.646`. A two-second horizon is marked converged by the
optimizer but leaves terminal error approximately `0.251` and requires peak
torque approximately `88.81 N·m`. Solver convergence alone does not establish a
successful swing-up.

## Execution and stabilization

The evaluation uses the zero-initialized DDP solution. Open-loop execution
replays its planned torque, while feedback corrects deviations from the nominal
state trajectory:

$$
u_k^{\mathrm{open}}=\bar u_k,\qquad
u_k^{\mathrm{feedback}}=\bar u_k-K_k(x_k-\bar x_k).
$$

Both are first tested with the optimizer's discrete model, then with the same
continuous-time equations integrated using 20 RK4 substeps per control interval.
In the saved nominal runs, both execution modes succeed on the discrete model.
On the finer integration, open loop misses the target, while feedback retains a
terminal error of approximately `0.00225`.

The comparison is repeated with initial-state perturbations and velocity kicks
halfway through the maneuver. At three seconds, the example below adds
`0.1 × [1, −1] / √2 rad/s` to the joint velocities.

![Open-loop and feedback responses to a velocity kick at three seconds](visual_outputs/fig_velocity_kick.png)

Feedback passes the swing-up and hold tests in all 20 initial-state trials at
perturbation norms `0.001` and `0.003`, and in 15 of 20 at `0.01`. Open loop fails
those tests in all these trials. Feedback also passes for each of the four
velocity kicks tested: `0.02`, `0.05`, `0.1`, and `0.2 rad/s`.

After the maneuver, a local discrete LQR controller is applied for five seconds,
using `Q_L = diag(10, 10, 1, 1)` and `R_L = 1`. This hold controller is used after
both open-loop and feedback maneuvers.

Swing-up succeeds when both angle errors stay below 0.1 rad and both angular
velocities stay below 0.5 rad/s for the final 0.5 s of the maneuver. Stabilization
succeeds when those bounds hold throughout the following five seconds. The first
angle error is wrapped to `[-π, π)`; the second is unwrapped. Terminal error norms
combine the angle and velocity components without normalization. Values of
`1000` in the failure summaries are a divergence sentinel or reporting cap,
not a torque limit.

The figures and numbers above are from the notebook's saved experiments.

## Running the notebook

1. Install the environment and dependencies declared in `pyproject.toml` and `uv.lock` with
   `uv sync`.
2. Open `Acrobot_DDP.ipynb` in any Jupyter-compatible editor and
   select the repository's `.venv` Python interpreter as the kernel.
3. Start from the repository directory and run the cells in order. The weight
   and horizon sweeps run before the main comparison and evaluation.

`acrobot_utils.py` contains the reusable simulation and visualization helpers.
All produced PNG figures and GIF animations are in `visual_outputs/`.
