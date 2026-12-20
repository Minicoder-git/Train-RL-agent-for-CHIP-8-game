# CHIP-8 Pong with a Reinforcement-Learning Agent

A from-scratch CHIP-8 emulator, a Pong ROM assembled from CHIP-8 assembly, a Gym-style environment,
a pure-NumPy Double-DQN agent, and the tools to build, test, train, watch and benchmark it. No
PyTorch, no Gym — the emulator, the network and its backprop are all plain Python + NumPy.

## Setup

```bash
pip install -r requirements.txt   # numpy (always) + pygame 2.5.2 (windows only)
```

Python 3.8+. Run every command from the repository root. Everything except the window-based entry
points (`main.py`, `--watch`, `watch_agent.py`) is headless, so training, evaluation, the benchmark
and the ROM tests need only NumPy.

```bash
python src/main.py roms/pong_dql.ch8                          # play: 1 = up, Q = down, Esc = quit
python src/train_dqn.py --watch models/pong_dqn.npz           # watch the trained agent
python src/train_dqn.py --episodes 300 --seed 1               # train (Ctrl+C keeps the best model)
python src/train_dqn.py --eval models/pong_dqn.npz --games 20 # headless win rate
```

## Tools

| Tool | Purpose | Output |
| --- | --- | --- |
| `src/main.py` | Play the ROM yourself | window |
| `tools/build_pong.py` | Assemble a Pong ROM from source (default bot or harder bot) | `roms/*.ch8` |
| `tools/test_pong.py` | Headless ROM/emulator test suite (6 checks) | pass/fail |
| `src/train_dqn.py` | Train Double-DQN, `--watch`, `--eval` | `*.npz`, optional CSV |
| `tools/watch_agent.py` | Render any agent (learned or scripted) playing | window |
| `tools/benchmark.py` | Run several frozen agents on the same games | 2 CSV files in `results/` |
| `tools/compare_agents.py` | Paired A/B test of two agents | 1 CSV in `results/` |
| `tools/make_vi_baseline.py` | Build the value-iteration baseline policy | `models/pong_vi.npz` |

### Agent specs

`benchmark.py`, `compare_agents.py` and `watch_agent.py` accept the same spec strings:

| Spec | Agent |
| --- | --- |
| `random`, `idle` | uniform random / never moves |
| `track` | centres the paddle on the ball |
| `top`, `bottom` | aims for the paddle's upper / lower edge to bend the ball |
| `smart` | aims for the edge that sends the ball away from the AI |
| `vi:FILE.npz`, `dqn:FILE.npz` | saved value-iteration table / trained Q-network |

Agents are frozen during evaluation — no learning happens in a benchmark run.

## Tool usage

### Build the ROM — `tools/build_pong.py`

```bash
python tools/build_pong.py                        # roms/pong_dql.ch8, 30 steps/s
python tools/build_pong.py --ai-rest 8 -o roms/pong_hard.ch8
```

Two ROMs ship with the repo:

- `roms/pong_dql.ch8` — original bot, `--ai-rest 4`: rests every 4th step → **0.75 px/step**.
- `roms/pong_hard.ch8` — harder bot for week 8, `--ai-rest 8` (everything else default): rests every
  8th step → **0.875 px/step**, i.e. 7 moves of 1 px in 8 steps instead of 6. Same game rules,
  rewards and observation; only the right paddle's rest mask differs (`AI_MASK = 7`).

| Flag | Default | Meaning |
| --- | --- | --- |
| `--step-ticks` | `2` | 60 Hz ticks per game step → 30 steps/s |
| `--ball-speed` | `1` | ball px per step (1–3) |
| `--paddle-speed` | `2` | player paddle px per step |
| `--ai-speed` | `1` | AI paddle px per AI move (1–3) |
| `--ai-rest` | `4` | AI skips every Nth step (0/2/4/8/16/32; 0 = never) |
| `--win-score` | `10` | points to win |
| `--serve-ticks` | `45` | pause after each point |
| `-o`, `--out` | `roms/pong_dql.ch8` | output path |

The assembler accepts the classic mnemonics, labels, `.byte` data and Python expressions in
operands. Rebuilding with the default arguments reproduces the committed ROM byte for byte. If you
change `--step-ticks`, pass the same value as `PongEnv(ticks_per_step=N)`; the default `2` matches
the committed ROM.

### Test the ROM — `tools/test_pong.py`

```bash
python tools/test_pong.py     # exit code 0 = all passed
```

Rebuilds the ROM from source and runs six checks without a display:

1. **Flicker** — every frame the main loop would present matches the picture implied by the
   registers (30 games of random input); no half-drawn frame is ever shown.
2. **Tunnelling** — the ball stays in `x ∈ [3, 62]`, paddles in `y ∈ [0, 26]`, and every paddle
   contact is a hit exactly when the ball's current or next row overlaps the paddle.
3. **Pacing** — a game step is exactly `STEP_TICKS` ticks at 100 and 400 cycles/tick, and fits in
   one 100-cycle tick.
4. **Determinism** — same seed ⇒ identical trace; different seed ⇒ different trace.
5. **Fairness** — a ball-tracking policy is never beaten by the physics.
6. **Game over** — 40 games end with one side on 10, then state and picture freeze.

### Train — `src/train_dqn.py`

```bash
python src/train_dqn.py --episodes 300 --seed 1 --csv results/train_log.csv
python src/train_dqn.py --help                                  # all flags
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--watch MODEL` | — | play a saved model in a window |
| `--eval MODEL` | — | evaluate a saved model headless |
| `--games` | `20` | games for `--eval` |
| `--fps` | `30` | window speed for `--watch` |
| `--rom ROM` | `roms/pong_dql.ch8` | opponent ROM: easy bot by default, pass `roms/pong_hard.ch8` for the harder bot |
| `--reward-mode {shaped,paper}` | `shaped` | **training** reward: `shaped` = ours (+1 point, −1 conceded, +0.1 per return); `paper` = the paper's baseline (+1 / −2 per point, +20 win / −20 loss) |
| `--save` | `pong_dqn.npz` | best checkpoint (relative to CWD) |
| `--csv` | off | one row per episode (points, paper reward, training return, ε, mean max-Q, …) |
| `--episodes`, `--max-steps` | `150`, `6000` | episode cap, steps per episode |
| `--hit-reward` | `0.1` | bonus for returning the ball (`0` = off) |
| `--gamma`, `--lr`, `--batch` | `0.99`, `1e-3`, `64` | discount, Adam rate, batch |
| `--buffer`, `--learn-start` | `100000`, `2000` | replay size, warm-up steps |
| `--eps-start/-end/-decay` | `1.0`, `0.05`, `60000` | ε-greedy schedule |
| `--eval-every`, `--eval-games` | `20`, `3` | greedy checkpoint evaluation |

Every 20 episodes the greedy policy plays 3 games; if (win rate, score difference) improves, the
network is saved to `--save`. On exit the current network always goes to `*_last.npz`.

Reward modes. `--reward-mode shaped` (default) is the reward this project proposes: dense points
`+1 / −1` plus `--hit-reward 0.1` for returning the ball. `--reward-mode paper` reproduces the
reference paper's reward (`+1` own point, `−2` conceded point, `+20 / −20` at game end); it is kept
for the baseline comparison. The paper branch ignores `--hit-reward`, so pass `--hit-reward 0` to
record it as off. `paper_reward` in the CSV is always the paper score of the episode; the
`shaped_return` column is the return actually trained on (shaped reward under `shaped`, paper
reward under `paper`). The CSV also records `reward_mode`, `hit_reward`, `seed` and the `rom` file
on every row, so runs can be aggregated without guessing from the filename.

### Watch — `tools/watch_agent.py`

```bash
python tools/watch_agent.py --agent dqn:models/pong_dqn.npz --games 3
python tools/watch_agent.py --agent smart --fps 10              # slow motion
python tools/watch_agent.py --agent vi:models/pong_vi.npz --seed 20000
```

Game *i* uses seed `--seed + i`, so any benchmark row can be replayed exactly. `--games 0`
(default) runs until you close the window; Esc or the window button quits.

### Benchmark — `tools/benchmark.py`

```bash
python tools/benchmark.py                                    # six scripted baselines
python tools/benchmark.py --agents random track dqn:models/pong_dqn.npz vi:models/pong_vi.npz
python tools/benchmark.py --split val --games 50
```

Runs each agent on identical seeds and prints games, wins, win rate + 95 % CI, mean points, score
difference, mean steps, paper reward and truncations. Writes
`results/benchmark_games.csv` (per game) and `results/benchmark_summary.csv` (per agent).

| Flag | Default | Meaning |
| --- | --- | --- |
| `--agents` | 6 baselines | list of agent specs |
| `--split` | `test` | `val` (seeds 10000–10099) or `test` (20000–20099) |
| `--games` | `100` | games per agent |
| `--max-steps` | `30000` | truncation limit per game |
| `--out` | `results/` | CSV directory |

### Compare two agents — `tools/compare_agents.py`

```bash
python tools/compare_agents.py --a dqn:models/pong_dqn.npz --b track --games 100
```

Both agents play the same seeds. Prints both summaries, a 2×2 per-seed outcome table, an exact
sign test (McNemar) p-value, a paired bootstrap 95 % CI for the score-difference gap, and a verdict
(A better / B better / no reliable difference). Writes `results/compare_games.csv`.
Flags: `--a`, `--b` (required), `--split`, `--games`, `--max-steps`, `--rom`, `--out`.

### Build the value-iteration baseline — `tools/make_vi_baseline.py`

```bash
python tools/make_vi_baseline.py --steps 200000
```

Plays random actions, estimates `P(s'|s,a)` and `R(s,a)` over a discretised state (624 states +
1 terminal), runs value iteration to convergence and saves the greedy action per state to
`models/pong_vi.npz` (plus `V` and `gamma`). Flags: `--steps`, `--gamma`, `--hit-reward`, `--seed`,
`--rom`, `--out`.

## Usage workflow

```bash
python tools/build_pong.py                                  # 1. build the ROM
python tools/test_pong.py                                   # 2. verify it
python src/train_dqn.py --episodes 300 --csv results/train_log.csv   # 3. train
python src/train_dqn.py --watch models/pong_dqn.npz         # 4. look at it
python tools/benchmark.py --agents track smart dqn:models/pong_dqn.npz vi:models/pong_vi.npz
python tools/compare_agents.py --a dqn:models/pong_dqn.npz --b vi:models/pong_vi.npz
```

`src/train_dqn.py` saves to the current directory by default, so pass `--save models/pong_dqn.npz`
to overwrite the shipped checkpoint.

## Environment contract

`src/pong_env.py` — `reset()`, `step(action)`, `render(fps)`, `close()`:

- **Actions**: `0` stay, `1` up (CHIP-8 key `1`), `2` down (key `4`).
- **Observation** (7 floats, from the ROM's registers — no pixels): ball x, ball y, vx sign, vy,
  agent paddle centre y, ball−paddle offset, AI paddle centre y.
- **Reward**: shaped by default (`+1` score, `−1` concede, `+0.1` per return); `reward_mode="paper"`
  gives the paper baseline's `+1 / −2 / ±20`; train with it via `--reward-mode paper`.
  `obs_mode="pixels"` gives the previous + current 32×64 screens (4096
  values) instead of the 7 registers.
- **End**: first to 10 points, or `max_steps` (`info["truncated"]`).

## The ROM and the emulator

- `roms/pong_dql.ch8` — 524 bytes at `0x200`; first to 10; the winner's half spells `VICTORY` and
  the ROM halts. Registers: `V6,V7` ball x,y · `V8,V9` ball vx,vy · `VA,VB` left paddle ·
  `VC,VD` right paddle · `VE` left score · `V3` right score.
- `src/chip8.py` — 4 KB memory, `V0`–`VF`, stack, 60 Hz timers, 64×32 display; full classic CHIP-8
  opcode set (`0NNN` is a no-op); modern quirks (VF written last, `BNNN = NNN + V0`, `DXYN` wraps).
- `src/main.py` — one 60 Hz tick per loop (`--cycles`, default 150), and presents a frame only when
  the ROM is idle-polling its delay timer (`frame_ready`), so erase/redraw never flickers.
- PC keys mirror the hex keypad 4×4: `1234/QWER/ASDF/ZXCV`; Pong uses `1` (up) and `Q` (down).

## Layout

```
roms/   pong_dql.ch8  pong_hard.ch8                   game ROMs: original bot / harder bot (ai-rest 8)
src/    chip8.py  display.py  keyboard.py  main.py    emulator + local play
        pong_env.py  train_dqn.py  pong_agents.py  pong_eval.py    RL layer
tools/  build_pong.py  test_pong.py                   ROM source + tests
        watch_agent.py  benchmark.py  compare_agents.py  make_vi_baseline.py
models/ pong_dqn.npz  pong_vi.npz                     checkpoints
```

## Notes

- Classic CHIP-8 only — no Super-CHIP/XO-CHIP; the sound timer runs but is silent.
- The emulator runs other classic ROMs (`python src/main.py other.ch8`), but the environment, agents
  and tools rely on this ROM's register map.
- No license file yet.
