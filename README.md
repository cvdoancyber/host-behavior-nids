# host-behavior-nids

**Lớp hành vi theo host, không cần nhãn, giúp phát hiện xâm nhập mạng bắt được tấn công chưa từng thấy.**

Ở repo trước ([soc-threat-detection-ml](https://github.com/cvdoancyber/soc-threat-detection-ml)) mình rút ra ba điều trên CIC-IDS2017 khi chia dữ liệu theo thời gian (train thứ Hai đến thứ Năm, test thứ Sáu):

1. Mô hình có giám sát (LightGBM, Random Forest) bỏ sót hoàn toàn PortScan và Bot, là những loại chưa có khi train.
2. Isolation Forest chạy trên từng flow cũng thất bại, vì từng flow của một cuộc scan trông hoàn toàn bình thường.
3. Ngưỡng đặt trên dữ liệu thứ Hai bị trôi: FPR 1% thành 7,2% vào thứ Sáu.

Repo này kiểm chứng giả thuyết rút ra từ đó: **cái bất thường nằm ở hành vi của host theo thời gian, không nằm ở từng flow**. Repo đề xuất và đánh giá:

- **HostBehavior**: gộp flow thành cửa sổ (host, phút) theo hai chiều, toả ra (IP nguồn) và dồn vào (IP đích). Mỗi cửa sổ được so với toàn mạng **và với lịch sử của chính host đó** (self-deviation). Chỉ học trên một ngày traffic bình thường, không cần nhãn, không dùng danh tính IP làm đặc trưng.
- **Ngưỡng robust bám thang đo** (`median + k·MAD` của 60 phút trước): theo kịp drift nhưng kẻ tấn công không kéo lệch được. Kèm phiên bản ngưỡng tĩnh hiệu chỉnh theo số flow.
- **Kết hợp** với mô hình có giám sát bằng p-value conformal (min-p, hiệu chỉnh Bonferroni).
- **Đánh giá có xử lý nhãn lỗi** của CIC-IDS2017 (Engelen et al., 2021): báo cáo FPR cả trên nhãn gốc lẫn khi bỏ các flow BENIGN thực chất thuộc cuộc tấn công.

## Kết quả chính (thứ Sáu, tấn công chưa thấy khi train, ngân sách FPR 1%)

| Phương pháp | Cần nhãn | Recall @FPR 1% | PortScan | DDoS | Bot | Nhóm cảnh báo giả / giờ |
|---|---|---|---|---|---|---|
| LightGBM trên flow (baseline) | có | 0,337 | 0,006 | 0,752 | 0,023 | 184 |
| Isolation Forest trên flow (baseline) | không | 0,076 | 0,002 | 0,168 | 0,016 | 264 |
| **HostBehavior (đề xuất)** | **không** | **0,994** | **0,998** | **1,000** | 0,295 | **20 đến 46** |
| **LightGBM + HostBehavior (đề xuất)** | có | **0,994** | **0,999** | **1,000** | 0,217 | 125 đến 148 |

Kết quả không tô hồng: trên brute-force FTP/SSH (thứ Ba) và Web Attack (thứ Năm), HostBehavior **không** tốt hơn baseline. Chi tiết, ablation và các giới hạn nằm trong **[docs/REPORT.md](docs/REPORT.md)**.

![Friday](results/figures/friday_roc_pr.png)

## Chạy lại

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./scripts/download_data.sh data                      # khoảng 1,2 GB
python run_experiment.py --data data --cache data/cic_tl.pkl   # khoảng 4 phút, cần khoảng 10 GB RAM
python -m pytest
```

Kết quả đầy đủ được ghi ra `results/results.json`.

## Cấu trúc

```
src/hbnids/
├── data.py        # đọc CIC-IDS2017 TrafficLabelling, chuẩn hoá timestamp
├── windows.py     # gộp flow thành cửa sổ (host, phút), hai chiều src/dst
├── detector.py    # HostBehaviorDetector, RobustScaleThreshold, p-value conformal
├── labels.py      # đánh dấu flow BENIGN mơ hồ (nhãn lỗi của dataset)
├── experiment.py  # giao thức đánh giá, baseline, ablation, fusion
├── metrics.py     # recall@FPR, precision@k
└── plots.py
```

## Tác giả

ChuVanDoan
