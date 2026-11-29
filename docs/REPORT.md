# Báo cáo: Lớp hành vi theo host cho phát hiện xâm nhập mạng

Tác giả: ChuVanDoan

## 1. Động cơ

Repo [soc-threat-detection-ml](https://github.com/cvdoancyber/soc-threat-detection-ml) (mục 3.4) cho thấy, trên CIC-IDS2017 chia theo thời gian (train thứ Hai đến thứ Năm, test thứ Sáu):

- Mô hình có giám sát đạt F1 0,997 khi chia ngẫu nhiên nhưng **bỏ sót gần như toàn bộ PortScan và Bot** khi gặp chúng lần đầu.
- Isolation Forest trên từng flow cũng không cứu được, vì từng flow của một cuộc scan hay DDoS trông bình thường.
- Ở NSL-KDD, anomaly detection làm tốt hơn nhờ dataset có sẵn đặc trưng gộp theo cửa sổ thời gian.

**Giả thuyết:** dấu hiệu tấn công nằm ở *hành vi của host theo thời gian* (một máy bỗng mở kết nối tới hàng trăm cổng, một máy chủ bỗng nhận lượng kết nối gấp nhiều lần bình thường), không nằm ở từng flow. Nếu đúng, một lớp phát hiện không cần nhãn trên cửa sổ hành vi host sẽ bắt được những tấn công mà mô hình có giám sát bỏ sót.

## 2. Phương pháp

### 2.1 Cửa sổ hành vi (`windows.py`)

Flow được gộp theo cặp (host, phút), theo hai chiều:

- **src-view** (host = IP nguồn): bắt hành vi toả ra như scan, brute force, C2.
- **dst-view** (host = IP đích): bắt hành vi dồn vào như DoS/DDoS.

Mỗi cửa sổ có 10 đặc trưng: số flow, số peer khác nhau, số cổng đích khác nhau (cả ba lấy log), entropy cổng đích, tỉ lệ flow không có phản hồi, tỉ lệ flow ngắn (≤ 2 gói), thời lượng trung bình, byte đi/về trung bình, tỉ lệ cổng well-known. **Không dùng IP, cổng hay giao thức làm đặc trưng.** Điều này quan trọng vì gần như mọi tấn công trong CIC-IDS2017 đi từ cùng một IP (172.16.0.1, firewall NAT). Một mô hình được thấy IP sẽ chỉ cần học thuộc IP đó.

### 2.2 Bộ phát hiện (`detector.py`)

Vector của mỗi cửa sổ gồm:

1. Đặc trưng chuẩn hoá robust (median/IQR) theo **toàn mạng**.
2. **Độ lệch so với lịch sử của chính host** (self-deviation) cho số flow, số peer, số cổng. Host có ít nhất 5 cửa sổ ở baseline dùng median và khoảng 10%-90% của riêng nó; host mới dùng thống kê toàn mạng. Ý tưởng: 200 kết nối/phút bình thường với máy chủ DNS nhưng bất thường với một máy trạm.

Isolation Forest được fit trên 70% cửa sổ của **thứ Hai** (toàn traffic bình thường, không cần nhãn). 30% còn lại dùng để hiệu chỉnh. Điểm của cửa sổ được chuyển thành p-value conformal rồi chiếu ngược về từng flow: p của flow = min(p_src, p_dst) × 2 (Bonferroni).

### 2.3 Ngưỡng (`RobustScaleThreshold`)

So sánh hai cách đặt ngưỡng, đều với ngân sách FPR α = 1% chia đều cho hai view:

- **Tĩnh, hiệu chỉnh theo flow**: quantile của điểm trên baseline, có trọng số theo số flow của cửa sổ. Cách này đảm bảo FPR tính theo *flow* đúng α trên baseline.
- **Thích nghi robust**: `thr = median + k·MAD` tính trên các cửa sổ của **60 phút liền trước** (chỉ quá khứ), trong đó k được chọn trên baseline. Median và MAD chịu được tới khoảng 50% dữ liệu nhiễm bẩn, nên một vài host tấn công không kéo được ngưỡng lên (có unit test kiểm chứng). Ngưỡng dựa trên quantile thì bị kéo: một cuộc DDoS chiếm phần lớn flow trong giờ đó sẽ tự che mình.

### 2.4 Kết hợp với mô hình có giám sát

LightGBM học trên flow thứ Hai đến thứ Năm. Điểm của nó được chuyển thành p-value conformal trên 20% flow bình thường của thứ Năm (được giữ lại, không dùng để train). Điểm kết hợp = min(p_sup, p_host) × 2. Flow bị gắn cờ nếu một trong hai lớp gắn cờ với ngân sách α/2.

### 2.5 Xử lý nhãn lỗi (`labels.py`)

Engelen et al. (2021) chỉ ra CIC-IDS2017 gán BENIGN cho nhiều flow thực chất thuộc cuộc tấn công. Một bộ phát hiện theo host sẽ gắn cờ đúng những flow này nhưng lại bị tính là cảnh báo giả. Ta đánh dấu "mơ hồ" (116.756 flow, khoảng 6,7% số flow BENIGN của thứ Ba đến thứ Sáu) theo hai quy tắc:

1. Flow BENIGN có cặp IP trùng với flow tấn công cùng ngày, trong vòng ±2 phút (chủ yếu là flow chiều ngược).
2. Flow đi ra từ máy nạn nhân Infiltration trong khoảng thời gian bị xâm nhập. Theo mô tả chính thức của dataset, máy này chạy Nmap quét mạng nội bộ, nhưng các flow quét lại mang nhãn BENIGN.

**Mọi phương pháp, kể cả baseline**, được báo cáo FPR trên cả nhãn gốc (`raw`) lẫn sau khi bỏ flow mơ hồ (`clean`). Recall @FPR 1% dùng ngưỡng sao cho FPR trên flow BENIGN sạch đúng bằng 1%.

## 3. Kết quả

Toàn bộ số liệu nằm trong `results/results.json` (seed 42).

### 3.1 Thứ Sáu: Bot, PortScan, DDoS chưa từng thấy khi train

Recall @FPR 1% (xếp hạng, ngưỡng chọn theo FPR sạch = 1%):

| Phương pháp | Cần nhãn | PR-AUC | Recall @FPR 1% | PortScan | DDoS | Bot |
|---|---|---|---|---|---|---|
| LightGBM trên flow | có | 0,831 | 0,337 | 0,006 | 0,752 | 0,023 |
| Isolation Forest trên flow | không | 0,875 | 0,076 | 0,002 | 0,168 | 0,016 |
| **HostBehavior** | không | **0,996** | **0,994** | **0,998** | **1,000** | **0,295** |
| **LightGBM + HostBehavior** | có | **0,996** | **0,994** | **0,999** | **1,000** | 0,217 |

Ở ngưỡng vận hành thật (ngưỡng đã chốt trước, không nhìn nhãn thứ Sáu):

| Phương pháp | Recall | PortScan | DDoS | Bot | FPR raw | FPR clean | Nhóm cảnh báo giả / giờ |
|---|---|---|---|---|---|---|---|
| LightGBM | 0,335 | 0,006 | 0,748 | 0,023 | 3,3% | 0,94% | 184 |
| Isolation Forest trên flow | 0,077 | 0,002 | 0,171 | 0,018 | 7,9% | 1,11% | 264 |
| HostBehavior, ngưỡng thích nghi | 0,651 | 0,998 | 0,228 | 0,253 | 8,1% | **0,53%** | **20** |
| HostBehavior, ngưỡng tĩnh theo flow | **0,994** | 0,998 | **1,000** | 0,243 | 8,7% | 1,04% | 46 |
| Kết hợp, ngưỡng thích nghi | 0,853 | 0,999 | 0,682 | **0,271** | 8,6% | 1,01% | 125 |
| Kết hợp, ngưỡng tĩnh | **0,994** | **0,999** | **1,000** | 0,261 | 9,1% | 1,49% | 148 |

"Nhóm cảnh báo giả / giờ" = số cặp (IP nguồn, phút) khác nhau trong các flow BENIGN sạch bị gắn cờ, chia cho 8,5 giờ làm việc. Đây là đơn vị gần với khối lượng việc của analyst hơn số flow.

![Friday](../results/figures/friday_roc_pr.png)

### 3.2 Lớp không giám sát trên từng ngày

Vì HostBehavior và Isolation Forest trên flow chỉ học trên thứ Hai, có thể đánh giá chúng trên cả thứ Ba đến thứ Sáu:

| Ngày (tấn công) | Phương pháp | PR-AUC | Recall @FPR 1% | Recall vận hành | FPR clean | Nhóm cảnh báo giả / giờ |
|---|---|---|---|---|---|---|
| Thứ Ba (FTP/SSH brute force) | Isolation Forest trên flow | 0,101 | 0,000 | 0,000 | 1,30% | 290 |
| | HostBehavior (thích nghi) | 0,097 | 0,019 | 0,008 | 1,09% | 5 |
| | HostBehavior (tĩnh) | 0,097 | 0,019 | 0,062 | 2,34% | 95 |
| Thứ Tư (DoS) | Isolation Forest trên flow | 0,833 | 0,159 | 0,195 | 1,06% | 271 |
| | HostBehavior (thích nghi) | **0,956** | **0,416** | 0,887 | 1,57% | 48 |
| | HostBehavior (tĩnh) | **0,956** | **0,416** | **0,999** | 2,03% | 117 |
| Thứ Năm (Web attack, Infiltration) | Isolation Forest trên flow | 0,019 | 0,013 | 0,013 | 1,09% | 246 |
| | HostBehavior (thích nghi) | 0,111 | 0,000 | 0,007 | 1,35% | 43 |
| | HostBehavior (tĩnh) | 0,111 | 0,000 | 0,347 | 1,69% | 84 |
| Thứ Sáu (Bot, PortScan, DDoS) | Isolation Forest trên flow | 0,875 | 0,076 | 0,077 | 1,11% | 264 |
| | HostBehavior (thích nghi) | **0,996** | **0,994** | 0,651 | 0,53% | 20 |
| | HostBehavior (tĩnh) | **0,996** | **0,994** | **0,994** | 1,04% | 46 |

### 3.3 Ablation: vai trò của self-deviation

| Ngày | Có self-deviation: Recall @FPR 1% | Không có | Ghi chú |
|---|---|---|---|
| Thứ Tư | **0,416** | 0,007 | DoS GoldenEye 0,93 so với 0, DoS Hulk 0,38 so với 0 |
| Thứ Sáu | 0,994 | 0,992 | Bot ở ngưỡng vận hành: **0,25** so với 0,00 |
| Thứ Ba, Năm | khoảng 0 | khoảng 0 | không khác biệt |

So một máy với chính lịch sử của nó là thành phần tạo ra phần lớn khác biệt ở DoS và Bot. Những tấn công này làm tăng lưu lượng của một host *so với chính nó*, nhưng vẫn nằm trong khoảng bình thường của toàn mạng.

## 4. Thảo luận

**Giả thuyết được xác nhận cho tấn công dạng "khối lượng/độ toả":** PortScan, DDoS, DoS. Lớp không cần nhãn bắt được 99% flow tấn công thứ Sáu ở FPR 1%, so với 34% của LightGBM được train với nhãn đầy đủ của bốn ngày trước. Kết hợp hai lớp không làm mất gì so với từng lớp riêng, và giữ được khả năng của LightGBM với các tấn công đã biết.

**Tải cảnh báo thấp hơn nhiều.** Ở cùng ngân sách FPR khoảng 1%, HostBehavior tạo 20 đến 46 nhóm cảnh báo giả/giờ, so với 184 của LightGBM và 264 của Isolation Forest trên flow. Lý do: cảnh báo giả của nó tập trung vào ít host-phút, còn cảnh báo giả của mô hình trên flow rải khắp mạng.

**Không có tác dụng với tấn công "trông như phiên bình thường":** brute-force FTP/SSH (khoảng 15 đến 40 kết nối/phút, giống người dùng thật), Web Attack (vài chục request HTTP), SQL injection (21 flow). Ở đây cần đặc trưng tầng ứng dụng (log xác thực, nội dung HTTP), đúng như kết luận ở repo trước với R2L/U2R của NSL-KDD. Bot chỉ bắt được 25 đến 30%, vì C2 của botnet Ares có lưu lượng rất thấp và đều đặn. Muốn bắt cần đặc trưng tính chu kỳ (beaconing) trên cửa sổ dài hơn.

**Đánh đổi giữa hai cách đặt ngưỡng (kết quả trung thực, không có người thắng tuyệt đối):**

- Ngưỡng thích nghi robust giữ FPR gần ngân sách nhất qua các ngày (0,5% đến 1,6%) và ít cảnh báo nhất. Nhưng nó bỏ lỡ phần lớn DDoS thứ Sáu (recall 0,23), vì traffic buổi chiều có thang điểm rộng hơn, đẩy ngưỡng lên trên mức điểm của các cửa sổ DDoS.
- Ngưỡng tĩnh hiệu chỉnh theo flow bắt gần hết DoS/DDoS/PortScan, nhưng vượt ngân sách vào thứ Ba (2,3%) và thứ Tư (2,0%).
- Gợi ý vận hành: dùng ngưỡng thích nghi để *tạo cảnh báo*, và ngưỡng tĩnh để *tăng độ ưu tiên* cho cảnh báo từ lớp có giám sát.

**Đính chính kết luận ở repo trước.** Repo trước ghi rằng ngưỡng Isolation Forest "trôi" từ FPR 1% lên 7,2% vào thứ Sáu. Đo lại ở đây, FPR raw của Isolation Forest trên flow thứ Sáu là 7,9% nhưng FPR clean chỉ còn 1,1%. Phần lớn cái gọi là drift thực chất là **flow tấn công bị gán nhãn BENIGN**, không phải traffic bình thường thay đổi. Drift thật có tồn tại nhưng nhỏ hơn (1% thành khoảng 2% ở thứ Ba, thứ Tư). Bài học: trước khi kết luận mô hình có vấn đề, cần kiểm tra nhãn.

## 5. Mức độ mới và các công trình liên quan

Gộp đặc trưng theo host và cửa sổ thời gian không phải ý tưởng mới. Kitsune (Mirsky et al., NDSS 2018) dùng thống kê theo host với damped window kết hợp autoencoder. NSL-KDD cũng đã có đặc trưng cửa sổ 2 giây. p-value conformal cho phát hiện bất thường cũng đã có (Laxhammar & Falkman, 2015). Phần đóng góp của repo này nằm ở:

1. **Bằng chứng định lượng trên giao thức chia theo thời gian:** lớp hành vi host không cần nhãn bắt được tấn công mà mô hình có giám sát tốt nhất bỏ sót (PortScan 0,6% lên 99,8% ở cùng FPR 1%). Phần lớn các bài báo trên CIC-IDS2017 chỉ chia ngẫu nhiên nên không thấy được điều này.
2. **Self-deviation theo từng host** như một thành phần tách riêng, có ablation cho thấy nó quyết định hiệu quả với DoS và Bot.
3. **Ngưỡng robust bám thang đo chống bị kẻ tấn công kéo lệch**, có so sánh trung thực với ngưỡng tĩnh, kể cả chỗ nó thua.
4. **Giao thức đánh giá có xử lý nhãn lỗi của CIC-IDS2017** áp dụng cho mọi phương pháp, và chỉ ra rằng "drift" báo cáo trước đó phần lớn do nhãn.
5. **Đo khối lượng việc của analyst** (nhóm cảnh báo/giờ) bên cạnh FPR theo flow.

## 6. Giới hạn

- Chỉ đánh giá trên một dataset sinh trong phòng lab, với một kẻ tấn công duy nhất (qua NAT). Trong mạng thật, kẻ tấn công phân tán (botnet DDoS từ nhiều IP) sẽ làm src-view kém đi. dst-view vẫn giữ được, nhưng cần kiểm chứng.
- Baseline chỉ có một ngày (thứ Hai). Self-deviation sẽ tốt hơn với nhiều tuần lịch sử, và cũng dễ bị đầu độc hơn nếu kẻ tấn công tăng dần lưu lượng (low-and-slow).
- Timestamp của CIC-IDS2017 chỉ có độ phân giải phút ở hầu hết các file, nên cửa sổ cố định là 60 giây. Chưa thử cửa sổ khác.
- p-value conformal bị bão hoà ở 1/(n+1). Nhiều cửa sổ cực kỳ bất thường có cùng điểm, nên đường ROC đi ngang ở FPR rất thấp.
- Quy tắc đánh dấu flow mơ hồ là heuristic. Bảng kết quả luôn báo cả FPR raw để người đọc tự đánh giá.
- Dataset được tải từ bản sao GitHub LFS. Số dòng khớp với bản chính thức.

## Tài liệu tham khảo

- Sharafaldin, I., Lashkari, A. H., Ghorbani, A. (2018). *Toward generating a new intrusion detection dataset and intrusion traffic characterization.* ICISSP.
- Engelen, G., Rimmer, V., Joosen, W. (2021). *Troubleshooting an intrusion detection dataset: the CICIDS2017 case study.* IEEE S&P Workshops.
- Mirsky, Y., Doitshman, T., Elovici, Y., Shabtai, A. (2018). *Kitsune: An ensemble of autoencoders for online network intrusion detection.* NDSS.
- Laxhammar, R., Falkman, G. (2015). *Inductive conformal anomaly detection for sequential detection of anomalous sub-trajectories.* Annals of Mathematics and AI.
- Liu, F. T., Ting, K. M., Zhou, Z.-H. (2008). *Isolation Forest.* ICDM.
- Ke, G. et al. (2017). *LightGBM: A highly efficient gradient boosting decision tree.* NeurIPS.
