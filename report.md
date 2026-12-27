
---

### Results and Discussion

Evaluated across 12 unseen test missions (mean distance $62.4\text{ km}$, spanning $16.0\text{–}125.8\text{ km}$), the proposed QNAV-AI pipeline demonstrates a **94.6% reduction** in median 3D Final Displacement Error (FDE) relative to pure ensemble odometry, progressing from $4{,}248.23\text{ m}$ ($9.767\%$ of distance traveled) to **$230.57\text{ m}$ ($0.465\%$)**.

#### Progression Across Algorithmic Stages

* **Pure Odometry (Baseline):** Blending XGBoost and the Physics-Informed Transformer through an Adaptive 9-state CA-EKF yields low per-step error ($36.48\text{ m}$ horizontal MAE, $0.47\text{ m}$ vertical MAE). However, uncompensated per-step biases compound over full flights, producing a median 3D FDE of $4{,}248.23\text{ m}$ ($9.767\%$) and severe divergence on long, low-dynamic trajectories (worst-case $39{,}782.48\text{ m}$ on Mission 8).
* **Greedy Nearest-Node Snapper ($50\text{ m}$ grid):** Adding a 2D geomagnetic reference grid immediately bounds runaway drift, lowering median 3D FDE to $1{,}096.09\text{ m}$ ($1.516\%$) and worst-case error to $6{,}510.50\text{ m}$. Nevertheless, discrete snapping ignores temporal dynamics and remains susceptible to local magnetic ambiguities.
* **Fixed SIR Particle Filter ($50\text{ m}$ bilinear grid, $N=1{,}000$):** Replacing discrete KD-Tree snapping with $O(1)$ bilinear interpolation provides a smooth magnetic likelihood surface, reducing median 3D FDE to $412.44\text{ m}$ ($0.690\%$) and mean ATE MAE to $665.18\text{ m}$. However, static process and measurement noise parameters ($\sigma_{\text{odom}} = 60\text{ m}$, $\sigma_{\text{mag}} = 20\text{ nT}$) struggle in extreme-noise or flat-gradient regimes, leaving worst-case error at $3{,}464.66\text{ m}$.
* **PPO-Adaptive SIR PF ($50\text{ m}$ bilinear grid, $N=1{,}000$, Baro Z-Stabilized):** Training a lightweight 6D-state, 3D-action PPO policy directly on the $50\text{ m}$ bilinear field using batched multi-mission rollouts and validation early stopping enables online adaptation of $\sigma_{\text{odom}}$, $\sigma_{\text{mag}}$, and scale jitter. Compared to the Fixed SIR PF, PPO reduces **median 3D FDE by 44.1%** ($412.44\text{ m} \rightarrow 230.57\text{ m}$, **$0.465\%$**), **mean CEP50 by 52.3%** ($684.31\text{ m} \rightarrow 326.59\text{ m}$), and **worst-case FDE by 40.9%** ($3{,}464.66\text{ m} \rightarrow 2{,}046.58\text{ m}$).

#### Role of Barometric Z-Stabilization

Because a 2D geomagnetic map only constrains horizontal $(E, N)$ coordinates, earlier 3D evaluations carried uncompensated vertical drift ($340\text{–}700\text{ m}$ on Missions 8, 53, and 66), inflating 3D FDE to $0.776\%$ despite horizontal FDE already reaching $0.465\%$. Rather than constructing a sparse, memory-prohibitive 3D geomagnetic grid, decoupling the vertical axis with a complementary-filtered barometric altimeter constraint ($\sigma = 2.0\text{ m}$, $\alpha = 0.25$)—mirroring operational aviation MagNav architectures—bounded vertical error to $\sim 2\text{ m}$ RMS and aligned full 3D FDE directly with horizontal accuracy ($0.465\%$).

#### Comparison to Industry Benchmarks

With a **$0.465\%$ median 3D FDE** and **$326.59\text{ m}$ mean CEP50**, QNAV-AI operates squarely within the published **$0.14\%\text{–}0.6\%$** accuracy band of Q-CTRL’s onboard strapdown *Ironstone Opal* quantum MagNav system ($\sim 200\text{–}300\text{ m}$ average error over $365\text{–}800\text{ km}$). Moreover, the **94.6% error reduction** over pure odometry closely tracks the **89% relative improvement** over traditional backup navigation reported in the September 2026 U.S. DIU / Honeywell demonstration—achieved here entirely via ML/RL odometry fusion and adaptive particle filtering without quantum magnetometers.

---