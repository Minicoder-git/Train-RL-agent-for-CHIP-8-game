# Week 8 runbook — nhiều seed, bot khó hơn, shaped reward vs paper reward

Trạng thái: **code và ROM đã chuẩn bị xong; các run bên dưới chưa chạy** (người dùng tự
chạy thủ công, mỗi run ghi vào file riêng nên không ghi đè nhau).

Mọi lệnh chạy từ **thư mục gốc repo** (`Train-RL-agent-for-CHIP-8-game`), dùng `.venv`.

## Đã thay đổi gì

| File | Thay đổi |
| --- | --- |
| `roms/pong_hard.ch8` | ROM mới, build bằng `python tools/build_pong.py --ai-rest 8 -o roms/pong_hard.ch8`. Bot nghỉ 1 trong 8 bước → 0,875 px/bước (ROM cũ 0,75), các tham số khác giữ nguyên. `roms/pong_dql.ch8` vẫn là ROM gốc. |
| `src/train_dqn.py` | Thêm `--reward-mode {shaped,paper}` (mặc định `shaped`) truyền thẳng vào `PongEnv`. CSV có thêm 4 cột `reward_mode,hit_reward,seed,rom` ở cuối mỗi dòng. |
| `README.md` | Cập nhật bảng cờ `--rom`, `--reward-mode`, mô tả CSV, hai ROM. |
| `results/probe_hard/` | Benchmark thăm dò ROM khó (30 ván/agent) — chỉ để biết độ khó, không phải log huấn luyện. |

`shaped` = của chúng ta: `+1` ghi điểm, `−1` để thủng, `+0,1` mỗi lần trả bóng thành công.
`paper` = baseline của bài nghiên cứu: `+1` mỗi điểm ghi được, `−2` mỗi điểm để thua,
`+20` thắng / `−20` thua. Chế độ `paper` không dùng `--hit-reward` (truyền `0` cho rõ).

Cột `shaped_return` trong CSV là **return thực sự được dùng để train**: shaped reward nếu
`--reward-mode shaped`, paper reward nếu `--reward-mode paper`. Cột `paper_reward` luôn là
điểm paper của episode, dùng để so sánh đường học của hai chế độ trên cùng thang đo.

## Thiết kế thí nghiệm

| Nhóm | Tên file (seed s) | ROM (đối thủ) | Reward | Mục đích |
| --- | --- | --- | --- | --- |
| A | `shaped_hard_s{s}` | `roms\pong_hard.ch8` (0,875 px/bước) | shaped, hit 0.1 | phương pháp của chúng ta trên bot khó |
| B | `paper_hard_s{s}` | `roms\pong_hard.ch8` | paper, hit 0 | baseline bài nghiên cứu trên cùng bot khó |
| C (tuỳ chọn) | `shaped_easy_s{s}` | `roms\pong_dql.ch8` (0,75 px/bước) | shaped, hit 0.1 | shaped trên bot gốc |
| D (tuỳ chọn) | `paper_easy_s{s}` | `roms\pong_dql.ch8` | paper, hit 0 | paper trên bot gốc |
| E (tuỳ chọn) | `shaped0_hard_s{s}` | `roms\pong_hard.ch8` | shaped, hit 0 | ablation: chỉ dense reward +1/−1, không hit bonus |

- Seed: `0..4` (5 seed) cho mỗi nhóm.
- Episode: 150. `--max-steps 30000` bằng giới hạn của benchmark (mặc định train 6000 dễ
  cắt game dài); đổi so với các lệnh cũ.
- So sánh chính: **A vs B** trên cùng seed/bot → shaped có học nhanh hơn paper không
  (episode/bước tới lần thắng đầu tiên, tốc độ lên win rate, điểm cuối).
- C/D trả lời câu hỏi lợi thế shaped còn lại hay mất đi khi bot dễ hơn. E cho biết
  hit bonus đóng góp bao nhiêu so với phần dense +1/−1.
- Cùng seed 0 + ROM dễ, shaped từng cho checkpoint `models/pong_dqn.npz` (90 episode,
  protocol khác); với protocol tuần 8 nên chạy lại thành `shaped_easy_s0` để đủ 5 seed
  đồng nhất.

## Chuẩn bị thư mục

```powershell
cd C:\Users\duyth\Train-RL-agent-for-CHIP-8-game\Train-RL-agent-for-CHIP-8-game
.\.venv\Scripts\Activate.ps1
New-Item -ItemType Directory -Force results\week8, models\week8 | Out-Null
```

## Ưu tiên 1 — A: shaped trên bot khó (5 seed)

```powershell
foreach ($s in 0..4) {
    python src\train_dqn.py --rom roms\pong_hard.ch8 --reward-mode shaped --hit-reward 0.1 `
        --episodes 150 --max-steps 30000 --seed $s `
        --csv "results\week8\shaped_hard_s$s.csv" --save "models\week8\shaped_hard_s$s.npz"
}
```

Hoặc chạy lẻ một seed:

```powershell
python src\train_dqn.py --rom roms\pong_hard.ch8 --reward-mode shaped --hit-reward 0.1 --episodes 150 --max-steps 30000 --seed 0 --csv results\week8\shaped_hard_s0.csv --save models\week8\shaped_hard_s0.npz
```

## Ưu tiên 1 — B: paper trên bot khó (5 seed)

```powershell
foreach ($s in 0..4) {
    python src\train_dqn.py --rom roms\pong_hard.ch8 --reward-mode paper --hit-reward 0 `
        --episodes 150 --max-steps 30000 --seed $s `
        --csv "results\week8\paper_hard_s$s.csv" --save "models\week8\paper_hard_s$s.npz"
}
```

## C/D — tuỳ chọn: lặp lại trên bot gốc (dễ) cho cả hai reward

```powershell
foreach ($s in 0..4) {
    python src\train_dqn.py --rom roms\pong_dql.ch8 --reward-mode shaped --hit-reward 0.1 `
        --episodes 150 --max-steps 30000 --seed $s `
        --csv "results\week8\shaped_easy_s$s.csv" --save "models\week8\shaped_easy_s$s.npz"
}
foreach ($s in 0..4) {
    python src\train_dqn.py --rom roms\pong_dql.ch8 --reward-mode paper --hit-reward 0 `
        --episodes 150 --max-steps 30000 --seed $s `
        --csv "results\week8\paper_easy_s$s.csv" --save "models\week8\paper_easy_s$s.npz"
}
```

## E — tuỳ chọn: ablation bỏ hit bonus trên bot khó

```powershell
foreach ($s in 0..4) {
    python src\train_dqn.py --rom roms\pong_hard.ch8 --reward-mode shaped --hit-reward 0 `
        --episodes 150 --max-steps 30000 --seed $s `
        --csv "results\week8\shaped0_hard_s$s.csv" --save "models\week8\shaped0_hard_s$s.npz"
}
```

## Đánh giá frozen agent trên tập test 20000–20099 (sau khi train)

Nhóm A (nhóm B thay `shaped_hard` → `paper_hard`; các nhóm khác đổi tên và `--rom` tương ứng;
nhóm C/D dùng `--rom roms\pong_dql.ch8` hoặc bỏ cờ `--rom`):

```powershell
foreach ($s in 0..4) {
    python tools\benchmark.py --agents "dqn:models\week8\shaped_hard_s$s.npz" smart track random `
        --rom roms\pong_hard.ch8 --split test --games 100 --out "results\week8\bench_shaped_hard_s$s"
}
```

Mỗi thư mục `bench_*` có `benchmark_summary.csv` (1 dòng/agent) và `benchmark_games.csv`
(1 dòng/ván) để tính trung bình ± độ lệch chuẩn giữa 5 seed. Có thể xem trực quan:

```powershell
python src\train_dqn.py --watch models\week8\shaped_hard_s0.npz --rom roms\pong_hard.ch8
```

Lưu ý: checkpoint để báo cáo là file `*.npz` (best theo eval greedy nội bộ, 3 ván mỗi 20
episode); file `*_last.npz` chỉ là trạng thái cuối. `--eval` của `train_dqn.py` dùng
seed `--seed + i` chứ không phải tập test; muốn số trên tập test hãy dùng `benchmark.py`.

## Kết quả thăm dò ROM khó (trước khi train, `results\probe_hard\benchmark_summary.csv`)

30 ván đầu tập test (seed 20000–20029), đối thủ `roms\pong_hard.ch8`:

| Agent | Thắng | Điểm (agent–AI) | Bước/ván | Paper reward |
| --- | --- | --- | --- | --- |
| `smart` (heuristic) | 30/30 | 10,0 – 0,0 | 5.013 | +30,0 |
| `track` (heuristic) | 30/30 | 10,0 – 0,0 | 4.270 | +30,0 |
| `random` | 0/30 | 0,0 – 10,0 | 1.001 | −40,0 |
| DQN cũ `models\pong_dqn.npz` (train trên bot dễ) | 30/30 | 10,0 – 1,3 | 4.790 | +27,3 |

Diễn giải nhanh: bot mới **khó hơn nhưng chưa phải bức tường** — heuristic vẫn thắng
30/30 nhưng ván dài gần gấp đôi (4.270–5.013 bước so với 2.001–2.135 bước trên bot cũ).
DQN cũ (train trên bot 0,75 px/bước) vẫn thắng 30/30 nhưng không còn giữ sạch lưới:
để thua trung bình 1,3 điểm/ván (trên bot cũ: 0,0). Vì vậy đây là mức tăng độ khó hợp lý
để test nhiều seed và so sánh shaped vs paper.
