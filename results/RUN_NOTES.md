# Số liệu tái lập — 2026-11-30

Mục đích: mọi con số trong báo cáo tuần 6 phải có lệnh chạy kèm theo, không phải số
chép từ lần train không lưu lại.

- Máy đo: Windows, Python 3.11.3, numpy 2.4.6, 1 CPU, dùng `.venv` của repo.
- Mọi lệnh dưới đây chạy từ **thư mục gốc repo**.
- Phiên bản code: sau khi đổi tên `src/agents.py → src/pong_agents.py`,
  `src/evaluate.py → src/pong_eval.py`.

## 1. Huấn luyện — `results/train_log.csv`

```
python src\train_dqn.py --episodes 90 --eval-games 5 --seed 0 ^
    --csv results\train_log.csv --save models\pong_dqn.npz
```

| Hạng mục | Giá trị |
|---|---|
| Số episode | 90 |
| Tổng bước | 181.455 |
| Thời gian | 126,5 giây (máy này; lần đo cũ 64,7 giây — thời gian phụ thuộc máy, không dùng để so sánh thuật toán) |
| Thắng ep 1–20 / 21–40 / 41–90 | 0/20 · 13/20 · 50/50 |
| Chuỗi 5 thắng đầu tiên | episode 29, `total_steps` = 45.203 |
| ε = 0,05 từ | episode 34 |
| `avg_q` | 1,637 (ep 1) → 0,728 (ep 90) |

- Checkpoint dùng để báo cáo: **`models/pong_dqn.npz`** (best, chọn bằng eval greedy
  5 ván mỗi 20 episode; lần lưu cuối: win rate 100%, chênh điểm +10,0).
- `models/pong_dqn_last.npz` là trạng thái cuối, không dùng để báo kết quả.
- Hai bản trùng `pong_dqn.npz` / `pong_dqn_last.npz` ở thư mục gốc đã xoá để tránh
  nhầm checkpoint (trước đây chúng khác hash với bản trong `models/`).

## 2. Đánh giá trên tập test 20000–20099 — `results/benchmark_*.csv`

```
python tools\benchmark.py --agents dqn:models\pong_dqn.npz random track smart ^
    --split test --games 100
```

| agent | thắng | CI 95% (Wilson) | điểm trung bình | bước/ván |
|---|---|---|---|---|
| `dqn:models/pong_dqn.npz` | 100/100 | 96–100% | 10,0 – 0,0 | 2.567 |
| `random` | 0/100 | 0–4% | 1,4 – 10,0 | 1.110 |
| `track` | 100/100 | 96–100% | 10,0 – 0,0 | 2.001 |
| `smart` | 100/100 | 96–100% | 10,0 – 0,0 | 2.135 |

- 100 ván DQN: độ dài **836–5.674** bước, trung bình 2.567, độ lệch chuẩn 784.
- 30 seed đầu (20000–20029): **836–4.730** bước, trung bình 2.606, độ lệch chuẩn
  881 (ddof=1) / 866 (ddof=0) — khớp slide 9 của báo cáo tuần 6.
- **Bão hoà:** `track` và `smart` cũng thắng 100%, nên tỉ lệ thắng **không** chứng minh
  DQN hơn heuristic; chỉ số phân biệt là chênh điểm và số bước (DQN 2.567 so với
  track 2.001 — trên tập này DQN chậm hơn, không phải tốt hơn).
- Cột `agent` trong CSV chỉ ghi tên file (`pong_dqn.npz`), **không** ghi thư mục; lệnh
  chạy ở trên mới là nguồn xác định checkpoint.

## 3. Kiểm thử ROM/emulator

```
python tools\test_pong.py
```

Kết quả 2026-11-30: **ALL PASSED** (40/40 ván kết thúc đúng ở 10 điểm, 0 khung hình
lỗi, 0 va chạm xử lý sai, 5.246/5.246 bước khớp `main.py`, phím nhanh 52/60).
