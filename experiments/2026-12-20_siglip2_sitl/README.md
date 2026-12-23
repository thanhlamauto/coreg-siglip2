# CoREG với SigLIP2 (SiT-B/2) và DINOv2 (SiT-L/2)

**Mỗi thí nghiệm là một job riêng.** Chạy được trên A100 hoặc H100, với 1, 2, 4 hay 8 GPU; không phải sửa gì trong code. Lúc train và đo máy **không cần mạng**, không cần Hugging Face hay W&B. Kết quả gửi về là một file markdown.

| Job | Làm gì | Bước |
|---|---|---|
| `siglip2_b` | SiT-B/2, encoder semantic SigLIP2, teacher REPA SigLIP2 | 200K |
| `siglip2_b_dinorepa` | SiT-B/2, encoder semantic SigLIP2, teacher REPA DINOv2 | 200K |
| `dino_l` | SiT-L/2, encoder semantic DINOv2, teacher REPA DINOv2 | 400K |
| `dino_b_ref` | Không train, chỉ đo checkpoint DINOv2 SiT-B/2 có sẵn để làm mốc so sánh | - |

## Cách chạy

**1. Tải dữ liệu**, trên máy có mạng (khoảng 125 GB, không cần tài khoản; đứt thì chạy lại đúng lệnh này):

```bash
python3 -m pip install 'huggingface_hub>=0.27,<1'
```

```bash
python3 fetch_assets.py /duong/dan/data
```

Chép thư mục đó và repo này sang máy GPU bằng `rsync -a` hoặc `tar` (phải giữ symlink).

**2. Cài đặt một lần** (cần Python 3.11, driver CUDA 12.6 trở lên, khoảng 300 GB trống):

```bash
export ROOT=/duong/dan/data
```

```bash
bash run.sh setup
```

**3. Gửi từng job**, xin bao nhiêu GPU cũng được. Ví dụ với Slurm:

```bash
sbatch --gres=gpu:1 --cpus-per-task=16 --wrap "ROOT=$ROOT bash run.sh siglip2_b"
```

```bash
sbatch --gres=gpu:1 --cpus-per-task=16 --wrap "ROOT=$ROOT bash run.sh siglip2_b_dinorepa"
```

```bash
sbatch --gres=gpu:4 --cpus-per-task=40 --wrap "ROOT=$ROOT bash run.sh dino_l"
```

```bash
sbatch --gres=gpu:1 --cpus-per-task=16 --wrap "ROOT=$ROOT bash run.sh dino_b_ref"
```

Không dùng Slurm thì chạy thẳng `bash run.sh siglip2_b`, chọn GPU bằng `CUDA_VISIBLE_DEVICES`.

- Job train xong thì tự đo. **Hết giờ hoặc bị ngắt: gửi lại đúng lệnh cũ**, nó chạy tiếp từ checkpoint gần nhất (lưu mỗi 2.500 bước). Lần sau xin số GPU khác cũng được.
- Batch tổng luôn là 256. Kích thước micro-batch tự chọn theo bộ nhớ GPU và tự giảm khi thiếu bộ nhớ.
- Muốn có kết quả sớm: gửi thêm job `bash run.sh siglip2_b eval` ngay trong lúc train, cùng `ROOT`.
- Muốn thử nhanh vài phút trước khi chạy thật: `bash run.sh siglip2_b test`.
- Xem tiến độ: `bash run.sh status`.

**4. Gửi kết quả:** file `$ROOT/out/REPORT.md`, gửi giữa chừng cũng được. Kèm `$ROOT/out/REPORT_IMAGES.md` nếu được phép gửi ảnh. Nếu các job chạy ở các `ROOT` khác nhau thì mỗi nơi có một file, gửi đủ. **Đừng xóa** `$ROOT/work/runs/*/checkpoints` trước khi hai bên đọc xong, vì không đo lại được.

## REPORT.md ghi những gì

| Mục | Nội dung | Dùng để trả lời |
|---|---|---|
| 0 | Trạng thái từng run, số phép đo xong/lỗi, cảnh báo tự động | Run có đáng tin không |
| 1 | Bảng tóm tắt: FID chính, CKA, hạng, probe | Đọc nhanh |
| 2 | Loss, gradient, RMS, hạng và within-class theo thời gian, dày hơn quanh bước 5K | Encoder có sụp khi mở băng không |
| 3 | FID và Recall: Euler 2/3/4/5/15/250, UniPC 2/3/4/5, SDE 250; quét α; CFG 2.3; FID-50K; F*(r,N) | Chất lượng ảnh, nhất là ở ít bước |
| 4 | SigLIP2 trước và sau khi train: CKA, hạng, within-class; probe màu, kết cấu, bố cục, lớp theo từng block; attention của đầu MAP; ghép patch gốc với MAP đã train và ngược lại; mức dịch trọng số | **SigLIP2 thay đổi thế nào, ở đâu** |
| 5 | CKA, 10-NN, attention giữa SigLIP2 và DINOv2, trước và sau khi train | **Hai encoder khác nhau ra sao, có tiến gần nhau không** |
| 6 | Gradient của ảnh, sem_in, sem_tgt, REPA; mức triệt tiêu; tác động lên phương sai | Hai nhánh semantic có tự cân bằng như ở DINOv2 không |
| 7 | Retrieval của token tự sinh ở từng bước; token giúp dự đoán ảnh bao nhiêu | Ngay bước 2 token đã mang thông tin riêng của ảnh chưa |
| 8 | Hiệp phương sai token sinh so với thật; best-of-N; độ trễ | Đổi thêm tính toán lấy chất lượng |
| 9 | Phép đo lỗi hoặc còn thiếu, kèm cuối log | Cần sửa gì |
| 10 | Toàn bộ FID dạng CSV, số liệu biểu diễn dạng JSON | Phân tích lại từ xa |

Đo tại 25K, 50K, 100K, 200K (SiT-B) và 100K, 200K, 300K, 400K (SiT-L). Ma trận α và NFE đầy đủ chạy ở mốc cuối, các mốc trước chạy bản rút gọn.

## Công thức train

CoREG-Full: β = 0.03, λ_REPA = 0.5, gradient REPA đi vào encoder, batch 256, seed 0, lr 1e-4 (SiT) và 2e-5 (encoder), EMA 0.9999. Encoder đóng băng 5K bước đầu, sau đó train 4 block cuối, LayerNorm cuối và `mu_delta`; với SigLIP2 train thêm đầu MAP. Không scale control, không stop-gradient, không DualClock.

SigLIP2 không có CLS. Token semantic là đầu ra của đầu MAP trước chuẩn hóa L2; REPA dùng 256 patch token; không nạp text encoder.

**Thang đo token SigLIP2.** Token gốc có RMS 0.415, nhỏ hơn DINOv2 (1.711) khoảng 4 lần, nên khi trộn với nhiễu chuẩn thì tín hiệu yếu hơn khoảng 17 lần. Mặc định token được nhân với **một hằng số cố định 4.12** để RMS lúc đầu bằng DINOv2; hằng số giống nhau cho mọi ảnh và không cập nhật. Muốn dùng token gốc: đặt `SEM_SCALE=1` từ đầu run.

## Đọc kết quả hai nhánh SigLIP2

| Quan sát | Cách hiểu |
|---|---|
| Cả hai tốt ngang hoặc hơn `dino_b_ref` | Co-evolution không phụ thuộc vào DINOv2 |
| `siglip2_b_dinorepa` tốt, `siglip2_b` kém | Teacher REPA DINOv2 mới là phần quan trọng |
| `siglip2_b` tốt hơn | Teacher và token cùng encoder có lợi |
| Cả hai kém `dino_b_ref` | Token của đầu MAP khó sinh hơn CLS của DINOv2; xem mục 4 và 7 |

Hạn chế: chưa có nhánh SigLIP2 đóng băng hoàn toàn, nên chưa chứng minh được rằng train SigLIP2 tốt hơn giữ nguyên nó. Mỗi run một seed.

## Khi có lỗi

Run gặp NaN/Inf thì dừng hẳn và ghi vào báo cáo, không tự sửa. Phép đo lỗi được thử lại một lần rồi ghi vào mục 9; sửa nguyên nhân xong, đo lại bằng hai lệnh sau:

```bash
source env.sh && $PYBIN p33_jobs.py retry
```

```bash
bash run.sh siglip2_b eval
```

Log nằm trong `$ROOT/out/logs`. Train chậm vì chờ dữ liệu thì đặt `WORKERS=16` và để `ROOT` trên ổ nhanh.
