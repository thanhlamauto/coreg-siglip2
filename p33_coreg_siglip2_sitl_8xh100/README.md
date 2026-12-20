# P3.3: SigLIP2 trên SiT-B/2 (200K) và CoREG trên SiT-L/2 (400K), một máy 8×H100

Ba run chạy song song trên một máy, và mọi phép đo chạy ngay trong lúc train. Lúc train và đo, máy **không cần mạng**, không cần token Hugging Face hay W&B. Kết quả gửi về là một file: `out/REPORT.md`.

| Run | Backbone | Encoder semantic (được train) | Teacher REPA (đóng băng) | Bước | GPU | Đo tại |
|---|---|---|---|---|---|---|
| **S1** | SiT-B/2 | SigLIP2-B/16-256 | SigLIP2-B | 200K | 0 | 25K, 50K, 100K, 200K |
| **S2** | SiT-B/2 | SigLIP2-B/16-256 | DINOv2-B | 200K | 1 | 25K, 50K, 100K, 200K |
| **L** | SiT-L/2 | DINOv2-B/14 | DINOv2-B | 400K | 2, 3, 4, 5 | 100K, 200K, 300K, 400K |
| **REF** | SiT-B/2 | DINOv2-B/14 (đã train xong, chỉ đo lại) | DINOv2-B | - | - | 25K, 50K, 100K, 200K |

GPU 6 và 7 chuyên đo. GPU nào train xong thì chuyển sang đo.

## Cách chạy

### Bước 1. Tải dữ liệu, trên máy bất kỳ có mạng

Khoảng 125 GB, không cần GPU, không cần tài khoản. Đứt giữa chừng thì chạy lại đúng lệnh đó.

```bash
python3 -m pip install 'huggingface_hub>=0.27,<1'
```

```bash
python3 fetch_assets.py /duong/dan/p33
```

Nếu máy H100 không có mạng, chép cả thư mục `p33` và repo này sang. Phải giữ symlink: `rsync -a` hoặc `tar`.

### Bước 2. Cài đặt, trên máy H100

Cần Python 3.11, driver hỗ trợ CUDA 12.6 và khoảng 300 GB trống ở `ROOT` (tính cả 125 GB đã tải).

```bash
export ROOT=/duong/dan/p33
```

```bash
bash setup.sh
```

### Bước 3. Kiểm tra trước khi train

Kiểm tra encoder, train thử 20 bước cho cả ba run, rồi chạy thử từng loại phép đo. Tốc độ thật xem bằng lệnh `status` sau khi chạy. Phải thấy `PREFLIGHT PASS`.

```bash
bash launch_p33.sh preflight
```

### Bước 4. Chạy

```bash
bash launch_p33.sh start
```

```bash
bash launch_p33.sh status
```

Tắt terminal không ảnh hưởng. Muốn dừng thì dùng `bash launch_p33.sh stop`, chạy tiếp thì dùng lại `start`. Run tự khởi động lại từ checkpoint gần nhất nếu bị lỗi. Nếu gặp gradient NaN/Inf thì run đó dừng hẳn và ghi vào báo cáo, không tự sửa.

### Bước 5. Gửi kết quả

- **`$ROOT/out/REPORT.md`**: gửi file này. Nó được viết lại sau mỗi phép đo, nên gửi giữa chừng cũng được (nên gửi sau mốc 25K, 100K và khi xong).
- `$ROOT/out/REPORT_IMAGES.md`: ảnh mẫu và bản đồ attention. Gửi thêm nếu được phép.
- Nếu preflight hỏng: gửi `$ROOT/out/logs/preflight.log`.
- **Đừng xóa** `$ROOT/work/runs/*/checkpoints` cho tới khi hai bên đã đọc xong báo cáo. Checkpoint không được đưa ra ngoài, nên xóa là không đo lại được.

## Công thức train

Cả ba run dùng CoREG-Full: β = 0.03, λ_REPA = 0.5, gradient REPA đi vào encoder, batch 256, seed 0, lr 1e-4 (SiT) và 2e-5 (encoder), EMA 0.9999. Encoder đóng băng 5K bước đầu, sau đó train 4 block cuối, LayerNorm cuối và `mu_delta`; với SigLIP2 train thêm đầu MAP. Không có scale control, không stop-gradient, không DualClock. S1, S2 cùng khởi tạo SiT và cùng thứ tự dữ liệu.

SigLIP2 không có token CLS. Token semantic là đầu ra của đầu MAP **trước** chuẩn hóa L2; REPA dùng 256 patch token. Không nạp text encoder.

**Thang đo của token SigLIP2.** Token gốc có RMS khoảng 0.42, nhỏ hơn DINOv2 (khoảng 1.72) chừng 4 lần. Semantic flow matching trộn token với nhiễu chuẩn, nên để nguyên thì tín hiệu yếu hơn khoảng 16 lần và so sánh với DINOv2 không công bằng. Mặc định, token được nhân với **một hằng số cố định** để RMS lúc đầu bằng DINOv2. Hằng số này giống nhau cho mọi ảnh và không cập nhật, nên sau đó thang đo vẫn tự do thay đổi. Muốn chạy với token gốc thì đặt `SEM_SCALE=1` trước khi chạy preflight và start.

## REPORT.md ghi những gì

| Mục | Nội dung | Dùng để trả lời |
|---|---|---|
| 0 | Trạng thái từng run, số phép đo xong/lỗi, hằng số SigLIP2, cảnh báo tự động | Run có đáng tin không |
| 1 | Một bảng tóm tắt: FID chính, CKA, hạng, probe | Đọc nhanh |
| 2 | Loss, gradient, RMS; hạng và within-class theo thời gian, dày hơn quanh bước 5K | Encoder có sụp khi mở băng không, khi nào hồi phục |
| 3 | FID và Recall: Euler 2/3/4/5/15/250, UniPC 2/3/4/5, SDE 250; quét α; CFG 2.3; FID-50K; F*(r,N) | Chất lượng ảnh, đặc biệt ở ít bước |
| 4 | Thay đổi của SigLIP2: CKA, hạng, within-class; probe màu, kết cấu, bố cục, lớp theo từng block; attention của đầu MAP; ghép patch gốc với MAP đã train và ngược lại; mức dịch trọng số | **SigLIP2 thay đổi thế nào, ở đâu** |
| 5 | CKA, 10-NN, attention giữa SigLIP2 và DINOv2, trước và sau khi train | **Hai encoder có hội tụ về cùng biểu diễn không** |
| 6 | Gradient của ảnh, sem_in, sem_tgt, REPA; mức triệt tiêu; tác động lên phương sai | sem_in và sem_tgt có tự cân bằng như ở DINOv2 không |
| 7 | Retrieval của token tự sinh ở từng bước; token giúp dự đoán ảnh bao nhiêu | Ngay bước 2 token đã mang thông tin riêng của ảnh chưa |
| 8 | Hiệp phương sai token sinh so với thật; best-of-N và độ trễ | Chi phí và khả năng đổi thêm tính toán lấy chất lượng |
| 9 | Phép đo lỗi hoặc còn thiếu, kèm cuối log | Cần sửa gì |
| 10 | Toàn bộ FID dạng CSV và số liệu biểu diễn dạng JSON | Phân tích lại từ xa |

Ma trận α và NFE đầy đủ (α ∈ {1, 1.5, 2, 3, 4, 6, 8}) chạy ở mốc cuối của mỗi run; các mốc trước chạy bản rút gọn. `python p33_jobs.py list` in toàn bộ danh sách phép đo.

## Đọc kết quả S1 và S2

| Quan sát | Cách hiểu |
|---|---|
| S1 và S2 đều tốt ngang hoặc hơn REF | Co-evolution không phụ thuộc vào DINOv2 |
| S2 tốt, S1 kém | Teacher REPA DINOv2 mới là phần quan trọng |
| S1 tốt hơn S2 | Teacher và token cùng encoder có lợi |
| Cả hai kém REF | Token của đầu MAP khó sinh hơn CLS của DINOv2; xem mục 4 và 7 |

Chưa có nhánh SigLIP2 đóng băng hoàn toàn. Vì vậy kết quả này **chưa** chứng minh được rằng train SigLIP2 tốt hơn giữ nguyên nó; muốn kết luận cần thêm hai run đóng băng. Mỗi run chỉ có một seed.

## Khi gặp lỗi

| Triệu chứng | Cách xử lý |
|---|---|
| `setup.sh` báo thiếu file | Chép lại thư mục, nhớ giữ symlink |
| Có phép đo lỗi (mục 9) | Sửa nguyên nhân, chạy `bash launch_p33.sh retry`, rồi `stop` và `start` |
| GPU khác số thứ tự hoặc ít GPU hơn | `S1_GPUS=0 S2_GPUS=1 L_GPUS=2,3 EVAL_GPUS=4 bash launch_p33.sh start`. Số GPU của L phải chia hết 256 |
| Train chậm vì chờ dữ liệu | Tăng `WORKERS_B`, `WORKERS_L`; để `ROOT` trên NVMe |
