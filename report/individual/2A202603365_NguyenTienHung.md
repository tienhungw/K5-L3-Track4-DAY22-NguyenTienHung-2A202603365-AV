# Báo cáo Day 22 · Nhánh AV · Nguyễn Tiến Hưng · 2A202603365

Môi trường: Python 3.11.9, numpy 2.4.6 (scipy 1.17.1), máy Windows 11, CPU Intel Core i5-1135G7 @ 2.40GHz. Lệnh đã chạy: `python run_all.py all`, `python run_all.py select`. Lệnh thêm: `python run_all.py reliability` (Bonus C), `python verify.py --rerun`.

Mọi tỉ lệ (precision, recall, mean IoU) trong báo cáo ghi theo thang 0–1. Số đo lấy từ `src/av/results.json` và `src/av/results/*.csv`.

## 1. Giai đoạn gây nhiều lỗi nhất

Bảng FN theo giai đoạn và FP theo loại, seed 0–4 (từ `results.json["failures"]`):

| Mức | FN ground | FN cluster | FN size_filter | FN box_or_merge | FP near_object | FP clutter |
|---|---|---|---|---|---|---|
| easy | 0 | 2 | 0 | 40 | 105 | 2710 |
| hard | 0 | 4 | 20 | 125 | 215 | 4351 |

Nhận xét (vì sao precision thấp dù recall cao):

- **FN:** giai đoạn gây nhiều FN nhất là `box_or_merge`: 40/42 FN ở easy và 125/149 FN ở hard. Cụm vẫn được tạo, nhưng tâm hộp lệch quá 2 m so với nhãn, hoặc hai vật đứng sát nhau bị gộp thành một cụm. Ở hard, vật đứng dày hơn nên lỗi gộp tăng mạnh, và xuất hiện thêm 20 FN `size_filter` (cụm gộp quá to hoặc mảnh quá nhỏ nên bị bộ lọc kích thước loại). RANSAC mặt đường không làm mất vật nào (FN `ground` = 0).
- **FP:** gần như toàn bộ FP là `clutter`: 2710/2815 (96%) ở easy và 4351/4566 (95%) ở hard. Đây là hộp nằm trên cột, tường, cây, tức là vật không có nhãn.
- **Vì sao P thấp, R cao:** pipeline cổ điển không có bộ phân loại. Mọi cụm điểm cao hơn mặt đường 0,25–3,5 m và có kích thước "giống xe" đều thành detection. Nhờ vậy gần như không bỏ sót xe (R = 0.833 ở easy với cấu hình mặc định), nhưng mọi vật thể tĩnh cũng thành hộp, nên P chỉ khoảng 0.069 ở easy và 0.073 ở hard (`results.json["faults"]` dòng `none`, `fusion.csv` dòng `all`). Lỗi nằm ở **ngữ nghĩa** (không biết cụm là gì), không nằm ở hình học. Cần thêm bộ phân loại cụm, bản đồ HD để lọc vật tĩnh, hoặc camera xác nhận (Q8).

## 2. Ngưỡng mặt đường và khoảng cách gom cụm

Dẫn các dòng từ `results.json["sweep"]["mean_over_seeds"]` (trung bình seed 0–4):

| Mức | Cụm | Khoảng cách (m) | ground_dist (m) | P | R | mean IoU |
|---|---|---|---|---|---|---|
| easy | grid | 0.2 | 0.15 | 0.0462 | 0.8748 | 0.4130 |
| easy | grid | 0.3 | 0.15 | 0.0691 | 0.8303 | 0.6281 |
| easy | grid | 0.5 | 0.15 | 0.0850 | 0.7604 | 0.8253 |
| easy | grid | 0.3 | 0.08 | 0.0693 | 0.8303 | 0.6284 |
| easy | grid | 0.3 | 0.30 | 0.0693 | 0.8303 | 0.6270 |
| hard | dbscan | 0.3 | 0.15 | 0.0573 | 0.7883 | 0.3142 |
| hard | dbscan | 0.8 | 0.15 | 0.0765 | 0.5833 | 0.6795 |

Tham số nào quan trọng hơn, và khoảng cách gom cụm nhỏ / lớn gây lỗi gì:

- **Khoảng cách gom cụm quan trọng hơn hẳn.** Với grid ở easy, đổi ô lưới từ 0.2 lên 0.5 m làm mean IoU tăng từ 0.413 lên 0.825 (gấp đôi), R giảm từ 0.875 xuống 0.760 và P tăng từ 0.046 lên 0.085. Ngược lại, đổi ngưỡng mặt đường từ 0.08 lên 0.30 m ở cùng ô 0.3 m chỉ làm số đo thay đổi ở chữ số thứ tư (R giữ nguyên 0.8303, mean IoU 0.6284 → 0.6270). Lý do: mặt đường tổng hợp phẳng, và bộ lọc độ cao `h_min = 0.25 m` vẫn bỏ được các điểm sát mặt đường, nên đổi ngưỡng inlier RANSAC gần như không đổi mặt phẳng tìm được.
- **Khoảng cách nhỏ (ô 0.2 m, eps 0.3 m):** một xe bị **tách thành nhiều mảnh**. Mảnh gần tâm vẫn khớp nên R cao, nhưng hộp chỉ bao một phần xe nên mean IoU thấp (0.41 ở easy, 0.31 ở hard), và các mảnh thừa thành FP `near_object` nên P thấp nhất.
- **Khoảng cách lớn (ô 0.5 m, eps 0.8 m):** hộp bao trọn xe nên mean IoU cao (0.82 ở easy), nhưng các vật đứng sát nhau **bị gộp**, nên FN `box_or_merge` tăng và R giảm. Ở hard (đông vật hơn), R giảm mạnh: DBSCAN eps 0.8 chỉ còn R = 0.583.

## 3. Grid và DBSCAN

Hai cấu hình gần nhau ở easy, ground 0.15 m (sweep, trung bình seed 0–4). Hàng thứ ba lấy cùng khoảng cách 0.5 m để so trực tiếp:

| Thuật toán | Khoảng cách (m) | P | R | mean IoU | ms/frame |
|---|---|---|---|---|---|
| grid | 0.3 (ô) | 0.0691 | 0.8303 | 0.6281 | 71.07 |
| dbscan | 0.5 (eps) | 0.0751 | 0.8229 | 0.6737 | 148.00 |
| grid | 0.5 (ô) | 0.0850 | 0.7604 | 0.8253 | 53.59 |

Độ trễ của pipeline mặc định (`results.json["latency"]`, easy, p50): grid 68.92 ms, DBSCAN 244.63 ms.

Nhận xét:

- **Tốc độ:** grid nhanh hơn DBSCAN khoảng 2–3,5 lần (71 so với 148 ms/frame trong sweep, p50 69 so với 245 ms trong latency). Grid chỉ băm điểm vào ô rồi chạy union-find trên các ô bị chiếm (vector hoá được). DBSCAN phải truy vấn láng giềng bán kính cho từng điểm rồi mở rộng cụm theo BFS. Bản DBSCAN của tôi duyệt bằng vòng lặp Python nên còn chậm thêm.
- **Chất lượng:** ở cấu hình mặc định (grid 0.3 / DBSCAN 0.5), DBSCAN có mean IoU và P cao hơn một chút (0.674 so với 0.628; 0.075 so với 0.069) với R gần bằng (0.823 so với 0.830). DBSCAN nối theo khoảng cách Euclid thật, nên ít bị lưới chia cắt xe ở biên ô. Khi tăng ô grid lên 0.5 m, grid đạt mean IoU còn cao hơn (0.825) nhưng R giảm. Kết luận: chênh lệch chất lượng giữa hai thuật toán nhỏ hơn chênh lệch do chọn khoảng cách, còn grid rẻ hơn nhiều. Trên xe cần chạy thời gian thực, grid là lựa chọn hợp lý.

## 4. L-shape và hộp thẳng trục (AABB)

Cùng các cụm của pipeline mặc định, seed 0–4 (`results.json["boxes"]`):

| Mức | mean IoU L-shape | mean IoU AABB |
|---|---|---|
| easy | 0.6295 (TP 210) | 0.6075 (TP 210) |
| hard | 0.4838 (TP 361) | 0.4839 (TP 362) |

Khi nào L-shape không giúp:

- Ở easy, L-shape tốt hơn AABB khoảng 0.022 mean IoU, vì xe quay so với trục x không còn bị hộp thẳng trục "phình" ra theo đường chéo. Ở hard, hai cách bằng nhau (0.4838 so với 0.4839).
- L-shape không giúp khi **cụm không có hình chữ L rõ ràng**: (1) cụm chỉ là một mảnh của xe (ô lưới nhỏ tách xe), nên hướng ước lượng từ một mảnh nhỏ là sai; (2) cụm gộp hai vật hoặc dính cây/cột (hard nhiều vật hơn), nên tiêu chí closeness bám theo cạnh của khối gộp chứ không theo xe; (3) vật xa hoặc thưa điểm, khi LiDAR chỉ thấy một cạnh và hướng có sai số lớn; (4) xe vốn song song trục x (yaw ≈ 0 hoặc π/2), khi AABB đã đúng sẵn. Với hard, lỗi chính là gộp và tách cụm (Q1), nên cải thiện hình dạng hộp không bù được lỗi phân cụm.

## 5. Lỗi cảm biến

Recall theo loại lỗi trên dữ liệu tổng hợp, seed 0–4, easy, cấu hình mặc định, cùng tập nhãn cho mọi điều kiện (`results.json["faults"]`):

| Lỗi | Mức | R | Recall giảm | P | mean IoU |
|---|---|---|---|---|---|
| none | 0 | 0.8333 | 0.0000 | 0.0694 | 0.6295 |
| noise (σ) | 0.05 m | 0.8214 | 0.0119 | 0.0660 | 0.5836 |
| noise (σ) | 0.10 m | 0.7976 | 0.0357 | 0.0651 | 0.5107 |
| noise (σ) | 0.20 m | 0.6230 | 0.2103 | 0.0547 | 0.3581 |
| dropout | 25% | 0.8294 | 0.0040 | 0.0645 | 0.5641 |
| dropout | 50% | 0.7381 | 0.0952 | 0.0575 | 0.4788 |
| dropout | 75% | 0.4246 | 0.4087 | 0.0617 | 0.2951 |
| sector | 90° | 0.6071 | 0.2262 | 0.0686 | 0.6044 |

Lỗi nào làm recall giảm mạnh nhất, vì sao:

- **Mất 75% điểm** làm recall giảm mạnh nhất: từ 0.833 xuống 0.425 (giảm 0.409, TP 210 → 107). Cụm của vật xa vốn chỉ có vài chục điểm. Khi mất 75%, cụm còn ít hơn `min_pts` (grid cần 8 điểm), hoặc hộp L-shape fit trên quá ít điểm nên bị hụt kích thước, bị bộ lọc kích thước loại hoặc lệch tâm quá 2 m. Mất 25% gần như không ảnh hưởng (giảm 0.004), nên quan hệ giữa mật độ điểm và recall là phi tuyến, có ngưỡng.
- **Mất một cung 90°** đứng thứ hai (giảm 0.226). Mọi vật trong cung đó biến mất hoàn toàn, nhưng mean IoU của các vật còn lại gần như giữ nguyên (0.604), vì phần còn lại của khung không bị ảnh hưởng.
- **Nhiễu 20 cm** (giảm 0.210) chủ yếu phá hình dạng: mean IoU giảm từ 0.630 xuống 0.358, vì nhiễu làm tiêu chí closeness L-shape mất cạnh rõ, và điểm nhiễu có thể rơi dưới `h_min` hoặc tách cụm.
- Precision gần như không đổi (0.055–0.069) vì FP chủ yếu là clutter, và clutter cũng bị mất điểm như xe.

Không làm bonus dữ liệu thật (Bonus A).

**Q5b (Bonus C).** Cờ tin cậy dùng 3 tín hiệu: `point_retention`, `ground_inlier_ratio`, `fusion_match_rate`. Ngưỡng chọn **chỉ trên seed 0–2** (`run_all.py reliability`, k = 0.6, điểm tuning 0.588):

- `point_retention`: DEGRADED < 0.7515, UNRELIABLE < 0.60;
- `ground_inlier_ratio`: DEGRADED < 0.2825, UNRELIABLE < 0.2311;
- `fusion_match_rate`: DEGRADED và UNRELIABLE < 0.558.

Tỉ lệ khung bị gắn cờ (DEGRADED hoặc UNRELIABLE) trên **seed 3–4** (held-out, 12 khung mỗi điều kiện), từ `results.json["reliability"]["rows"]`:

| Điều kiện | Mức | Gắn cờ dev (0–2) | Gắn cờ held-out (3–4) | UNRELIABLE held-out |
|---|---|---|---|---|
| none (sạch) | 0 | 0.000 | 0.167 | 0.167 |
| noise | 0.05 | 0.056 | 0.167 | 0.167 |
| noise | 0.10 | 0.278 | 0.417 | 0.167 |
| noise | 0.20 | 1.000 | 1.000 | 1.000 |
| dropout | 0.25 | 0.667 | 0.500 | 0.167 |
| dropout | 0.50 | 1.000 | 1.000 | 1.000 |
| dropout | 0.75 | 1.000 | 1.000 | 1.000 |
| sector | 90° | 0.778 | 0.583 | 0.333 |
| extrinsic 0.1 m / 2° | 0.1 | 0.389 | 0.583 | 0.583 |
| extrinsic 0.2 m / 5° | 0.2 | 0.778 | 0.917 | 0.917 |

- Cờ phát hiện chắc chắn các lỗi nặng: nhiễu 20 cm, mất 50% và 75% điểm đều bị gắn cờ 1.000 trên seed 3–4. Miscalibration 0.2 m / 5° bị gắn cờ 0.917 (chỉ `fusion_match_rate` phản ứng được, vì điểm LiDAR không đổi). Mất cung 90° chỉ được phát hiện 0.583, vì `point_retention` chỉ giảm khoảng 25%, gần ngưỡng.
- **Báo động giả trên dữ liệu sạch** (seed 3–4): 0.167 ở easy (`false_alarm_clean_easy_held`) và 0.25 ở hard (`false_alarm_clean_hard_held`), trong khi trên seed 0–2 là 0.000. Ngưỡng tuning trên dev hơi lạc quan khi gặp seed mới, đúng lý do phải báo trên tập giữ lại. Đây là bộ giám sát heuristic, không phải chứng nhận an toàn.

## 6. Đề xuất cấu hình và rủi ro còn lại

- Tiêu chí chọn (chỉ dùng seed 0–2): F1 cao nhất, tính từ precision và recall trung bình trên seed 0–2 (đúng quy tắc của `python run_all.py select`), riêng cho mỗi mức easy và hard. Không dùng seed 3–4 để chọn.
- Cấu hình chọn: easy **DBSCAN, eps = 0.8 m, ground_dist = 0.15 m** (dev: P 0.0830, R 0.7745, F1 0.1499); hard **grid, ô = 0.5 m, ground_dist = 0.30 m** (dev: P 0.0833, R 0.6202, F1 0.1469).
- Số đo held-out seed 3–4 (P / R / F1 / mean IoU):
  - easy (dbscan 0.8, ground 0.15): P 0.0941 / R 0.8154 / F1 0.1687 / mean IoU 0.8220;
  - hard (grid 0.5, ground 0.30): P 0.0713 / R 0.5000 / F1 0.1247 / mean IoU 0.6813.

  Ở hard, R giảm từ 0.620 (dev) xuống 0.500 (held-out): cấu hình khoảng cách lớn gộp vật nhiều hơn khi seed 3–4 có cảnh đông hơn. Nếu ưu tiên an toàn (không bỏ sót), tôi sẽ đổi tiêu chí sang "R cao nhất với mean IoU ≥ 0.6 trên seed 0–2" và chấp nhận P thấp hơn, vì FP clutter có thể lọc ở bước sau (camera, Q8), còn FN thì không lấy lại được.
- Một rủi ro còn lại khi đưa lên xe thật: **mặt đường không phẳng và precision rất thấp.** RANSAC một mặt phẳng được kiểm trên mặt đường tổng hợp phẳng (FN ground = 0). Trên đường dốc, gờ giảm tốc hoặc lề cao, một mặt phẳng duy nhất sẽ cắt mất phần thấp của xe hoặc để lại mảng đường thành cụm rác (nên dùng Patchwork++ hoặc mặt đường theo vùng). Đồng thời, với P khoảng 0.07–0.09, cứ khoảng 10 hộp thì 9 hộp là cột, tường, cây. Nếu đưa thẳng vào bộ lập kế hoạch, xe sẽ phanh gấp liên tục. Pipeline cần tầng phân loại hoặc hợp nhất camera, và camera đó lại có rủi ro riêng: lệch ngoại tham số (Q7) và tình huống "xe ma" khi camera và LiDAR bất đồng.

## 7. Lệch ngoại tham số camera

Tính độ lệch khi yaw 2° ở khoảng cách 30 m: lệch ngang trên mặt đất = 30 · tan 2° = 30 · 0.03492 ≈ 1.05 m. Tương tự, yaw 5° ở 30 m: 30 · tan 5° ≈ 2.62 m. Trên ảnh, với tiêu cự fx ≈ 1000 px, lệch pixel do quay ≈ fx · tan 2° ≈ 34.9 px, không phụ thuộc khoảng cách. Tịnh tiến 0.1 m ở 20 m chỉ lệch ≈ fx · 0.1 / 20 = 5 px.

- Kết quả tính tay (m): 1.05 (yaw 2° ở 30 m; yaw 5° ở 30 m cho 2.62 m)
- Số đo thực nghiệm: easy (0,1 m, 2°): lệch pixel trung vị 39.87 px, IoU 2D 0.439, recall sau hợp nhất 0.528, precision sau hợp nhất 0.783; easy (0,2 m, 5°): lệch 97.08 px, IoU 2D 0.165, recall 0.268, precision 0.418. Đối chiếu: không lệch (0, 0°) cho 0 px, IoU 2D 1.000, recall 0.780, precision 0.923; chỉ quay 2° (dt = 0) cho 34.99 px, gần đúng giá trị tính tay 34.9 px.

Vì sao tịnh tiến 0,1–0,2 m ít hại hơn quay 2–5°:

- Lệch pixel do **tịnh tiến** tỉ lệ với dt / Z, nên giảm theo khoảng cách: chỉ tịnh tiến 0.1 m cho 4.84 px trung vị (6.83 px khi < 20 m, 3.14 px khi ≥ 20 m) và IoU 2D vẫn 0.910. Tịnh tiến 0.2 m cho 9.68 px, IoU 2D 0.829, và recall sau hợp nhất gần như giữ nguyên (0.772 so với 0.780).
- Lệch do **quay** là fx · tan(yaw), giống nhau ở mọi khoảng cách: px trung vị < 20 m là 34.98 và ≥ 20 m là 34.99 với yaw 2°. Hộp 2D của xe xa chỉ rộng vài chục pixel, nên lệch 35–87 px đẩy hộp chiếu ra khỏi hộp camera (IoU 2D 0.479 với 2°, 0.194 với 5°). Phép khớp IoU ≥ 0.3 thất bại, và hợp nhất **bỏ luôn xe thật**: recall trong tầm nhìn giảm từ 0.780 xuống 0.293 ở yaw 5°. Trên mặt đất, sai số góc nhân với khoảng cách (1.05 m ở 30 m), nên vật càng xa càng sai.

## 8. Hợp nhất camera và LiDAR

Từ `results/fusion.csv` (phạm vi trong tầm nhìn camera, `scope = fov`):

- easy: precision trước/sau **0.087 → 0.923** (FP 1089 → 8), recall trước/sau **0.846 → 0.780** (TP 104 → 96);
- hard: precision trước/sau **0.096 → 0.917** (FP 1764 → 14), recall trước/sau **0.743 → 0.609** (TP 188 → 154).
- Trên toàn khung (`scope = all`, gồm vùng ngoài tầm nhìn được giữ nguyên), P chỉ tăng 0.069 → 0.104 (easy) vì phần lớn FP nằm ngoài tầm nhìn camera trước.

Camera ở đây là camera giả lập từ nhãn thật (lạc quan): hộp camera sinh từ chính nhãn chiếu lên ảnh, cộng nhiễu pixel σ = 4 px và bỏ sót 10% vật, **không bao giờ sinh phát hiện sai**. Vì vậy mọi FP clutter (cột, cây) không có hộp camera để khớp và bị loại gần hết, nên precision tăng lên khoảng 0.92 là cận trên. Camera thật có FP riêng (biển quảng cáo in hình xe, bóng đổ, phản chiếu), bỏ sót nhiều hơn khi trời tối hoặc ngược sáng, và hộp kém chính xác hơn. Precision thật sẽ thấp hơn, recall giảm nhiều hơn. Recall giảm vì luật "AND": một xe chỉ được giữ khi cả hai cảm biến cùng thấy, nên mọi lần camera bỏ sót (10%) hoặc khớp IoU < 0.3 đều thành FN. Hợp nhất cũng nhạy với hiệu chuẩn (Q7).

Độ trễ (`results.json["latency"]`, p50 / p95 ms/khung, 30 khung, máy i5-1135G7, một luồng):

| Mức | grid p50 / p95 | DBSCAN p50 / p95 |
|---|---|---|
| easy | 68.92 / 94.48 | 244.63 / 312.48 |
| hard | 125.78 / 387.36 | 300.07 / 411.20 |

Grid nhanh hơn DBSCAN khoảng 2,4–3,5 lần ở p50. Số trên máy tôi cao hơn số mẫu của README (grid khoảng 16–21 ms) vì laptop chạy chế độ tiết kiệm điện và vì DBSCAN, L-shape của tôi viết bằng NumPy/Python thuần. Chỉ nên so sánh trong cùng một máy. p95 của grid ở hard (387 ms) cao bất thường, do nhiễu thời gian của hệ điều hành trong lượt chạy. Với LiDAR 10 Hz (ngân sách 100 ms/khung), chỉ grid ở easy đạt yêu cầu thời gian thực trên máy này.

## Bonus (nếu làm)

**Bonus C · cờ tin cậy.** Đã cài `reliability_flag` trong `src/av/lidarlab/reliability.py`: bỏ qua tín hiệu thiếu hoặc `None`; nếu có tín hiệu dưới ngưỡng `unreliable` thì trả UNRELIABLE, nếu có tín hiệu dưới ngưỡng `degraded` thì trả DEGRADED, còn lại NORMAL. Test `test_reliability_flag_bonus_c` PASS. Chạy `python run_all.py reliability`: ngưỡng chọn trên seed 0–2, báo trên seed 3–4, kết quả ở `src/av/results/reliability.csv` và mục `reliability` trong `results.json`. Phân tích ở Q5b.

Ngoài ra, `fit_lshape` có thêm tiêu chí `"area"` và `"variance"` (một phần Bonus B), nhưng tôi chưa chạy so sánh, nên không tính phần này.

## Ghi nhận hỗ trợ

Tôi dùng trợ lý AI (Claude Code) để hỗ trợ đọc đề, viết mã các TODO 1–8 và Bonus C, chạy thí nghiệm và soạn nháp báo cáo này. Tôi đã kiểm tra lại từng hàm qua `pytest` (44 test PASS), đối chiếu số trong báo cáo với `results.json` và `results/*.csv`, và chạy `python verify.py --rerun`. Tôi chịu trách nhiệm và giải thích được toàn bộ mã cùng số liệu đã nộp.
