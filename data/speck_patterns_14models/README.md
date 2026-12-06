# Benchmark14-specks theo đặc tính patch

Phân tích 495.460 mask dự đoán đã lưu từ 14 mô hình seed 420 trên 35.390 lượt crop. Có 8.506 mục tiêu riêng biệt. CSAW‑S có 1.785 component từ 5 tập validation. INbreast293 có 2.678 nhãn contour và 4.043 nhãn chấm, mỗi nhãn được chấm với 5 checkpoint theo fold rồi lấy trung bình ở cấp tổn thương. Loại nhãn INbreast lấy từ danh mục nhãn gốc. Nhãn contour raster hóa thành một pixel vẫn thuộc nhóm contour.

## Cách quan sát

1. Mở heatmap cho loại nhãn cần xem. Cột `all` cho thứ hạng chung và từng cột sau đó cho thứ hạng trong một nhóm. Khung đỏ đánh dấu model dẫn đầu cột. Số dưới cột là số mục tiêu riêng biệt.
2. Với contour, xem diện tích trước, rồi so những lát có DoG thấp và cao trong cùng nhóm diện tích. Khi xem atlas, phân biệt ba lỗi bằng phần màu xanh dương nhạt và nhãn vàng. Model có thể bỏ qua cả tổn thương, chỉ lấy phần lõi sáng hoặc nối vùng mục tiêu vào cấu trúc cạnh bên.
3. Với chấm, đọc chạm 1×1, 3×3 và 5×5 cùng nhau. Chênh lệch lớn giữa 1×1 và 5×5 gợi ý model có tín hiệu gần vị trí gán nhãn. Cả ba điểm cùng thấp cho thấy nới cửa sổ chưa giải quyết phần lớn ca khó. So tiếp nhóm nền trơn, nền nhiều chi tiết và nền có cấu trúc theo một hướng.
4. Mỗi atlas đặt ảnh gốc cạnh hai dự đoán để xem ca điển hình và ca hai model bất đồng. Bảng `atlas-index.csv` cho đường dẫn patch tương đối trong kho remote và fold hiển thị. Mỗi trực quan được chọn từ nhóm nhất định, vì thế dùng bảng tổng hợp để đọc tần suất và độ lớn của hiệu ứng.

## Đặc tính đầu vào

Đặc tính lấy từ ảnh 16 bit ở độ phân giải gốc. Vành nền cách nhãn 4–14 px, mở đến 25 px nếu thiếu mẫu. Bỏ các pixel có cường độ chuẩn hóa ≤0,015 khi lấy thống kê nền. Patch còn dưới 24 pixel nền có nhãn `missing` cho các đặc tính cần thống kê nền.

| Đặc tính | Cách đo |
|---|---|
| Diện tích, độ dài theo trục, độ đầy | Số pixel contour, tỉ số cạnh hộp bao và phần diện tích hộp bao được lấp. Áp dụng cho contour và component CSAW‑S. |
| CNR | Cường độ phân vị 90 của mục tiêu trừ median nền, chia cho độ phân tán nền ước tính bằng MAD. Với chấm, vùng đo là 3×3 quanh tọa độ gán nhãn. |
| DoG | Hiệu của Gaussian ở các cặp sigma 0,7/1,4 và 1,4/2,8 px. Lấy đỉnh tín hiệu theo từng thang, chuẩn hóa theo median và MAD tại vành nền, rồi lấy điểm lớn hơn. |
| Texture và hướng của nền | Độ phân tán DoG thang nhỏ và độ đồng hướng của gradient nền. |
| Cấu trúc sáng cạnh mục tiêu | Đáp ứng DoG phân vị 95 của vành nền so với đỉnh DoG thang nhỏ tại mục tiêu. |

Ngưỡng thấp, trung bình và cao là các phân vị 1/3 và 2/3 riêng cho từng tập và loại nhãn. `feature-cutoffs.csv` lưu giá trị ngưỡng. Các nhóm này phục vụ khám phá dữ liệu và có thể tương quan với nhau.

## Cách chấm và đọc bảng

- **Contour và component CSAW‑S.** `best_component_iou` và `best_component_dice` lấy điểm lớn nhất giữa contour đích và một thành phần dự đoán liên thông 8 phía trong crop. Ca bỏ sót bằng 0. `coverage25/50/75` yêu cầu một thành phần dự đoán phủ ít nhất tỷ lệ tương ứng của nhãn. `patch_target_iou` dùng toàn bộ mask trong crop với riêng nhãn đích.
- **Chấm INbreast.** `touch1/3/5` là có pixel dự đoán trong cửa sổ vuông tương ứng quanh chấm. `mask_within5` dùng khoảng cách Euclid từ tọa độ chấm đến pixel mask gần nhất. IoU và Dice cho chấm để trống vì không có kích thước nhãn.
- **Vùng quanh mục tiêu.** `outer_mask_fraction` đo tỷ lệ pixel dự đoán trong vành 4–16 px quanh nhãn đích. Vành và crop có thể chứa tổn thương khác, nên phép đo này mô tả vùng dự đoán quanh mục tiêu. FROC và FP/ảnh cần nhãn của toàn ảnh.
- **Chênh lệch theo nhóm.** Điểm của model trong nhóm được so ghép cặp trên cùng các mục tiêu với model dẫn đầu chung theo metric đó. Bảng `paired-niche-comparisons.csv` có khoảng bootstrap 95% theo nhóm bệnh nhân và số fold mà chênh lệch dương. Các nhóm được chọn sau khi nhìn dữ liệu, vì thế khoảng này có tính mô tả và chưa hiệu chỉnh cho nhiều so sánh.

## Tệp kết quả

| Tệp | Nội dung |
|---|---|
| `performance-by-patch-type.csv` | Toàn bộ 14 model theo nhóm một đặc tính, DoG × texture và diện tích × DoG. |
| `overall-by-label-type.csv` và `by-fold-*.csv` | Kết quả chung và điểm từng fold. |
| `patch-profiles.csv.gz` | 8.506 dòng đặc tính mục tiêu và nhóm. |
| `patch-model-scores.csv.gz` | 495.460 dòng điểm từng mask theo mục tiêu, model và fold. |
| `common-misses.csv` | Số mục tiêu mà mọi model ở mọi fold đều miss, và tỷ lệ tất cả model cùng miss tính theo lượt fold. |
| `heatmap-*.png` và `atlas-*.png` | Ba heatmap hiệu năng và 24 patch ví dụ. |
| `full-image-fp-fn-summary.csv` và `full-image-fp-fn-by-fold.csv` | FP và FN theo ảnh của đúng 14 model ở ngưỡng khóa, số pixel FP và FN, cùng FN riêng cho contour và chấm. |
| `correlation-heatmap.png`, `correlation-overall.csv` và `correlation-by-model.csv` | Tương quan Spearman giữa đặc tính patch và tỷ lệ bắt trúng hoặc IoU, gộp 14 model và riêng từng model. |
| `correlation-between-descriptors.csv` và `correlation-target-outcomes.csv.gz` | Tương quan giữa các đặc tính và số lượt chạm, trượt, IoU của từng mục tiêu. |

Các mẫu đều được lấy quanh vị trí gán nhãn và chấm ở ngưỡng checkpoint đã khóa. Hiệu năng theo nhóm cho biết loại mục tiêu nào được chấm tốt hơn trong kho này. Khi đưa đặc tính vào một hệ thống phát hiện tự động, cần kiểm định lại trên ứng viên tạo từ ảnh toàn cảnh, vì lúc suy luận chưa có tọa độ nhãn.

### FP và FN toàn ảnh

FP là số component dự đoán còn dư sau ghép một-một với nhãn. FN tổng là số nhãn còn thiếu trong cùng phép ghép. CSAW‑S dùng điều kiện chạm ≥1 pixel. INbreast293 dùng quy tắc benchmark kết hợp khoảng cách tâm ≤5 px và, với contour, IoU ≥0,30 như một điều kiện khớp bổ sung. Các cột FN contour 1 px và 75% dùng hai lần ghép chỉ với contour, ở hai điều kiện tương ứng. Các cột FN chấm 1×1, 3×3, 5×5 lấy số chấm trượt cửa sổ tương ứng. Những phép chấm riêng có điều kiện khác FN tổng.

Các cột `/ảnh` tổng hợp bằng tổng số đếm chia tổng số lượt ảnh qua 5 fold. Bảng còn lưu trung bình đơn giản của năm điểm fold. `pareto_fp_fn` đánh dấu những model có cặp FP/FN ở ngưỡng khóa mà không có model khác trong bảng đạt cả hai số thấp hơn hoặc bằng và ít nhất một số thấp hơn.

### Tương quan giữa đặc tính và điểm

Mỗi mục tiêu đóng góp một dòng vào tương quan của từng nhóm nhãn. Một mục tiêu INbreast có 70 lượt dự đoán từ 14 model × 5 fold. Một mục tiêu CSAW‑S có 14 lượt từ fold validation tương ứng. Trong mỗi nhóm, tương quan với số lượt trượt bằng tương quan với số lượt trúng đổi dấu. Các tương quan theo từng model áp dụng cùng cách tính với các lượt của model đó.

`iou_all` lấy trung bình IoU qua các lượt, gán 0 cho lượt trượt. `iou_hit` lấy trung bình qua các lượt có overlap và dùng các mục tiêu đã được ít nhất một lượt chạm. Nhóm IoU có chạm gồm 1.639 component CSAW‑S và 2.553 contour INbreast293.

`partial_area` hồi quy hạng của đặc tính và hạng của điểm theo hạng diện tích rồi tính tương quan hai phần dư. `within_image_partial_area` trừ trung bình hạng theo ảnh trước khi điều chỉnh diện tích. Với nhãn chấm, phép tính trong từng ảnh dùng phần dư theo ảnh. `partial_other_signal_and_area` điều chỉnh thêm các biến trong cột `other_signal_controls`. Khoảng 95% mô tả lấy từ 1.500 lần lấy mẫu lại theo nhóm bệnh nhân, với hạng của mẫu quan sát được giữ cố định.
