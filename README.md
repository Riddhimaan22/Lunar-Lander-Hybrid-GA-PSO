# Lunar Lander (`LunarLander-v3`) — Hybrid GA + PSO Neuroevolution

Solving Gymnasium's **`LunarLander-v3`** environment using a compact feedforward neural network trained with a **Hybrid Genetic Algorithm (GA) + Particle Swarm Optimization (PSO)** optimizer written from scratch in NumPy.

The best saved policy (`bp_store/420best_policy.npy`, **420 parameters**, ~3.4 KB) achieves an average reward of **290.92** over 100 seeded episodes (**100/100** episodes ≥ 200) and **285.90** across 300 unseeded episodes — comfortably clearing the environment's `200` solved threshold.

> **Course Context:** CS236 – Artificial Intelligence (Project 01). Constraints: compatible with `evaluate_agent.py`, executes within 100 seconds, and each submitted file stays under 1 MB.

---

## Results

Evaluated in `LunarLander-v3` with `evaluate_agent.py`-compatible policy functions.

### 100 Episodes (Fixed Seeds `42`–`141`)

| Policy File | Architecture | Params | Mean | Median | Std | Min | Max | ≥ 200 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bp_store/420best_policy.npy` | `8 → 32 (tanh) → 4` (`my_policy.py`) | 420 | **290.92** | 290.54 | 18.12 | 249.05 | 324.81 | **100/100** |
| `bp_store/212best_policy.npy` | `8 → 16 (tanh) → 4` (`idea2/my_policy.py`) | 212 | **288.93** | 290.91 | 28.78 | 69.65 | 322.65 | 99/100 |
| `best_policy.npy` | `8 → 32 (tanh) → 4` (`my_policy.py`) | 420 | **288.08** | 289.08 | 17.60 | 247.70 | 319.98 | **100/100** |
| `idea2/best_policy.npy` | `8 → 16 (tanh) → 4` (`idea2/my_policy.py`) | 212 | **287.03** | 289.36 | 28.18 | 72.28 | 321.63 | 99/100 |

### 3 × 100 Unseeded Episodes

| Policy File | Run Means | Overall Mean | Std | ≥ 200 |
| --- | --- | ---: | ---: | ---: |
| `bp_store/420best_policy.npy` | `286.36`, `283.14`, `288.20` | **285.90** | 32.16 | **296/300** |
| `best_policy.npy` | `275.99`, `281.37`, `285.45` | **280.94** | 37.54 | 294/300 |

Notice the clear bias–variance trade-off: the **420-parameter** policies are more consistent (lower standard deviation, higher minimum score, `100/100` solved on the seeded benchmark), while the compact **212-parameter** policies still nearly match the mean with half the weights.

---

## Core Idea: Why Combine GA and PSO?

Gradient-free neuroevolution faces a classic **exploration vs. exploitation** dilemma:

- **Pure Genetic Algorithm (GA)** is strong at **global exploration**. Crossover and mutation let it jump across disconnected basins in a non-convex weight landscape and avoid getting trapped early. However, near a good solution, random perturbations often overshoot fine control gains (e.g., landing leg angle or vertical thrust timing).
- **Pure Particle Swarm Optimization (PSO)** is strong at **local refinement**. Because each particle maintains a continuous velocity pulled toward its personal best (`pbest`) and the swarm's global best (`gbest`), it smoothly glides down narrow reward ridges in continuous space. However, on its own, a swarm can collapse prematurely onto a mediocre local optimum.

By interleaving **GA for global search** and **PSO for local refinement** inside `train_agent_hybrid.py`, each algorithm covers the other's weakness:

```mermaid
flowchart TD
    A["Initialize Population (100 policies)<br/>+ optional resume from best_policy.npy"] --> B["Progressive Fitness Evaluation<br/>(6 → 10 → 15 → 25 episodes)"]
    B --> C["Verify Generation Leader<br/>(50 eps; 150 eps if score > 288)"]
    C --> D{"PSO Trigger?<br/>gen < 100: every 10<br/>100–200: every 5<br/>gen > 200: every 3"}
    D -- Yes --> E["Stratified Swarm (20 particles)<br/>10 elites + 5 mid + 5 diverse"]
    E --> F["PSO Local Refinement<br/>(15 or 25 iters, decaying w, c1, c2)"]
    F --> G["Save gbest if verified better (50 eps)<br/>Merge top refined particles into population"]
    G --> H["Tiered Elitist Reproduction<br/>SBX crossover + mutation + Gaussian noise"]
    D -- No --> H
    H --> B
```

---

## Policy Architecture

The starter baseline (`Resources/my_policy.py`) uses a single linear layer (`8 → 4`, **36 parameters**). Upgrading to a single hidden layer with `tanh` gives the agent the non-linearity needed to couple position, velocity, tilt angle, and leg-contact signals while staying ultra-fast and tiny:

| Variant | Layer Sizes | Activation | Total Params | File Size |
| --- | --- | --- | ---: | ---: |
| Starter baseline (`Resources/`) | `8 → 4` (linear) | None | 36 | 416 B |
| Compact (`idea2/my_policy.py`) | `8 → 16 → 4` | `tanh` | 212 | 1.8 KB |
| **Main (`my_policy.py`)** | **`8 → 32 → 4`** | **`tanh`** | **420** | **3.4 KB** |

In `my_policy.py`:

```python
def policy_action(params, observation):
    observation = np.clip(observation, -1, 1)

    W1 = params[:256].reshape(8, 32)   # input → hidden weights (256)
    b1 = params[256:288]               # hidden biases (32)

    W2 = params[288:416].reshape(32, 4) # hidden → action weights (128)
    b2 = params[416:420]                # action biases (4)

    h = np.tanh(np.dot(observation, W1) + b1)
    logits = np.dot(h, W2) + b2

    return np.argmax(logits)
```

- **Observation clipping (`[-1, 1]`):** Prevents extreme velocity/position spikes early in an episode from saturating `tanh` neurons.
- **Weight clipping (`[-5, 5]`):** Enforced during both PSO updates and GA reproduction to keep weights well-conditioned and numerically stable.

---

## Code Walkthrough & Intuitions (`train_agent_hybrid.py`)

### 1. Stratified Swarm Construction (`pso_refine`)

Instead of blindly running PSO on only the top 20 individuals, the 20-particle swarm is deliberately stratified:

```python
particles.extend(population[:10])                          # 10 elites (exploit best basins)
idx = np.random.choice(range(10, 20), 5, replace=False)    # 5 near-elites (adjacent basins)
idx = np.random.choice(range(20, 100), 5, replace=False)   # 5 random (preserve diversity)
```

**Intuition:** Optimizing only the top 20 wastes effort on near-duplicates already clustered around one basin. Including 5 mid-ranked and 5 lower-ranked individuals lets PSO occasionally refine an under-explored strategy into a stronger optimum.

### 2. Dual-Decay PSO Velocity Schedule

At each PSO iteration, inertia (`w`), cognitive pull (`c1`), and social pull (`c2`) decay both **across generations** (`global_decay`) and **within the current PSO burst** (`iter_decay`):

```python
global_decay = 1 - (global_gen / max_gen)
iter_decay   = 1 - (it / iterations)

w  = 0.9 * global_decay * iter_decay      # inertia
c1 = 1.2 * iter_decay * global_decay      # pull toward personal best (pbest)
c2 = 2.2 * (1 - iter_decay * 0.5)         # pull toward swarm best (gbest)
```

**Intuition:**
- Early in training (and early in each PSO call), higher `w` and `c1` let particles roam widely around their own promising neighborhoods.
- Later on, `w` and `c1` cool down while `c2` remains strong, pulling the swarm into tight consensus to polish fine-grained control parameters around `gbest`.

### 3. Adaptive PSO Frequency, Budget & Re-injection

PSO runs more frequently and invests more iterations as the GA matures:

| Generation Phase | PSO Frequency | PSO Iterations | Top Particles Re-injected |
| --- | --- | ---: | ---: |
| `gen < 100` | Every 10 gens | 15 | Top 5 |
| `100 ≤ gen ≤ 200` | Every 5 gens | 25 | Top 7 |
| `gen > 200` | Every 3 gens | 25 | Top 10 |

**Intuition:** Running heavy local refinement on random early policies wastes compute. Once the GA has discovered viable hovering/landing strategies, spending more compute on PSO yields much higher reward gains per rollout. Refined particles are merged back into the GA population (along with any new verified best candidates) and re-ranked so the best improvements immediately enter the gene pool.

### 4. Progressive Episode Scaling (Noise Curriculum)

Because each `LunarLander-v3` episode has random initial conditions and terrain, low episode counts produce noisy fitness estimates:

| Generation Phase | Evaluation Episodes / Individual |
| --- | ---: |
| `gen < 60` | 6 |
| `60 ≤ gen < 140` | 10 |
| `140 ≤ gen < 200` | 15 |
| `gen ≥ 200` | 25 |

**Intuition:** Early in training, good and bad policies are separated by hundreds of points, so 6 episodes are plenty to filter them cheaply. Past 270+, policies differ by tiny fuel-efficiency and touchdown margins, so scaling up to 25 episodes suppresses lucky-seed noise.

### 5. Two-Stage Verification Gatekeeping

Every candidate "new best" must survive progressively stricter checks before overwriting `best_policy.npy`:

- **Inside PSO:** Particles are ranked on `8` episodes; only when `max(pbest_scores) > best_reward` does the code spend compute on a **50-episode** verification of `gbest`.
- **Inside GA:** The generation leader is checked on **50 episodes**. Once `real_score > 288`, both the challenger **and** the incumbent `best_params` are re-evaluated on **150 episodes** before deciding whether to replace the saved checkpoint.

**Intuition:** Prevents a single lucky rollout from overwriting a genuinely stronger policy, while avoiding the huge runtime cost of 150-episode evaluations on mediocre candidates.

### 6. Tiered Reproduction & Quadratic Cooling

Compared to the starter GA (which breeds only elites with fixed mutation rates), `train_agent_hybrid.py` splits the next generation of 100 policies into four roles:

1. **10 Elites** — copied unchanged (guarantees monotonic retention of top solutions).
2. **10 Elite × Elite** — SBX crossover (`eta_c=15`) + polynomial-triggered Gaussian perturbation. After generation 200, extra Gaussian noise is scaled down by `0.3×` (`sigma * 0.3`) to avoid breaking delicate landing reflexes.
3. **10 Elite × Non-Elite** — injects good building blocks from elites into diverse genetic material.
4. **70 Non-Elite × Non-Elite** — keeps broad exploration alive across the rest of the population.

Both mutation rate and Gaussian noise sigma decay quadratically toward small floors:

```python
mutation_rate = max(0.01,  0.15 * (1 - gen / generations) ** 2)
sigma         = max(0.005, 0.10 * (1 - gen / generations) ** 2)
```

**Intuition:** Aggressive early exploration decays smoothly into gentle micro-adjustments late in training, while the minimum floors (`0.01`, `0.005`) prevent total stagnation.

### 7. Checkpoint Resuming

If `filename` already exists at startup, `genetic_algorithm()` loads it, evaluates it on 50 episodes, and seeds `population[0]` with it — making it easy to run training across multiple sessions.

---

## Project Structure

```text
.
├── my_policy.py              # Main 420-parameter MLP policy (8 → 32 → 4)
├── best_policy.npy           # Main saved 420-parameter policy
├── train_agent_hybrid.py     # Hybrid GA + PSO training script (420 params)
├── evaluate_agent.py         # Standard 100-episode evaluator (renders first 5)
├── play_lunar_lander.py      # Play LunarLander-v3 manually with W/A/D keys
├── bp_store/
│   ├── 420best_policy.npy    # Strongest saved 420-param checkpoint (290.92 seeded)
│   └── 212best_policy.npy    # Strongest saved 212-param checkpoint (288.93 seeded)
├── idea2/                    # Compact 212-parameter experiment (8 → 16 → 4)
│   ├── my_policy.py
│   ├── best_policy.npy
│   ├── train_agent_hybrid.py
│   └── evaluate_agent.py
└── Resources/                # Original course starter files & problem statement
    ├── AILab_Project.pdf
    ├── evaluate_agent.py
    ├── evaluate.bat.txt
    ├── my_policy.py
    ├── best_policy.npy
    └── train_agent.py
```

---

## Quickstart

### 1. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install numpy "gymnasium[box2d]" pygame
```

### 2. Evaluate the Saved Policies

Evaluate the strongest saved **420-parameter** policy:
```bash
python evaluate_agent.py --filename bp_store/420best_policy.npy --policy_module my_policy
```

Evaluate the root `best_policy.npy`:
```bash
python evaluate_agent.py --filename best_policy.npy --policy_module my_policy
```

Evaluate the compact **212-parameter** policy:
```bash
cd idea2
python evaluate_agent.py --filename best_policy.npy --policy_module my_policy
```

### 3. Train with Hybrid GA + PSO

```bash
python train_agent_hybrid.py --train --filename best_policy.npy
```

### 4. Play Manually

```bash
python play_lunar_lander.py
```
Controls: `W` (main engine), `A` (left/right side engine), `D` (opposite side engine).
