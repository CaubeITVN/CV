---
name: so-sanh
description: Tổng hợp kết quả phương pháp truyền thống và các phương pháp hiện đại của đồ án phát hiện và nhận diện chữ (Du_an/results/*/*/metrics_summary.json) thành bảng, biểu đồ và nhận xét cho báo cáo. Dùng khi người dùng nói "so sánh kết quả", "tổng hợp kết quả", "làm phần so sánh trong báo cáo".
argument-hint: "[tên mô hình cần so sánh, để trống = tất cả]"
---

# So sánh các phương pháp cho báo cáo

Đối số: `$ARGUMENTS` (tùy chọn, ví dụ `MSER_HOG_SVM/v1 DBNet_VietOCR/v2 YOLO_VietOCR/v2`).

1. **Thu thập**: đọc `Du_an/results/*/*/metrics_summary.json` (lọc theo đối số nếu có). Các thư mục: `MSER_HOG_SVM/v1` (truyền thống), `DBNet_VietOCR/v1|v2`, `YOLO_VietOCR/v1` (YOLOv8n hộp ngang), `YOLO_VietOCR/v2` (YOLOv8s-OBB + VietOCR tinh chỉnh, là "Hiện đại 2" chính thức). `DBNet_VietOCR/v1` là baseline, cố ý không lưu metrics — bỏ qua, dùng `DBNet_VietOCR/v2` (bản cải tiến) làm kết quả chính; thư mục khác thiếu `metrics_summary.json` thì bỏ qua và nói rõ.
   - Schema thực tế do notebook ghi: khối `detection`, `recognition_gt`, `end_to_end` (trường `precision`, `recall`, `f1_score`, `cer`, `wer`, `fps`, `latency_per_image_ms`...). Giá trị tính theo **phần trăm** (vd. 6.71 = 6,71%) — kiểm tra từng file trước khi ghi vào bảng, không trộn lẫn thang 0–1 và 0–100.
   - Chưa có file nào → báo người dùng và dừng.
   - Chỉ có một nhánh → vẫn tổng hợp, nhưng nói rõ là thiếu nhánh còn lại.

2. **Kiểm tra tính công bằng** trước khi so sánh, cảnh báo nếu có điểm không khớp:
   - Cùng `dataset` (VinText test, 500 ảnh; ít hơn thì ghi rõ là chạy thử).
   - Độ trễ (`latency_per_image_ms`, `fps`) có thể đo trên thiết bị khác nhau (MSER chạy CPU, mạng DL chạy GPU Colab/Kaggle); nếu khác, tách thành cột riêng, không so trực tiếp.
   - Có đủ khối `detection`, `recognition_gt`, `end_to_end`; thiếu thì để trống và báo người dùng.

3. **Tạo kết quả** bằng script tạm trong thư mục scratchpad (chạy bằng `.venv/Scripts/python.exe`), ghi vào `Du_an/report/output/so_sanh/`:
   - `bang_so_sanh.csv` và `bang_so_sanh.md`: mỗi dòng một hệ thống; cột P/R/F1 phát hiện, độ chính xác từ, CER, WER, F1 đầu-cuối, ms/ảnh (ghi thiết bị), nếu có thì cả kích thước MB và thời gian train. In đậm giá trị tốt nhất của từng cột (CER/WER/ms/MB: nhỏ nhất là tốt nhất).
   - `bieu_do_do_chinh_xac.png`: cột nhóm H-mean phát hiện / độ chính xác từ / H-mean đầu-cuối theo hệ thống, tô màu theo nhánh truyền thống/hiện đại.
   - `bieu_do_toc_do.png`: trục X là ms/ảnh, trục Y là H-mean đầu-cuối, mỗi điểm một hệ thống (thấy đánh đổi tốc độ và độ chính xác).
   - Nếu có `predictions.json` / `recognition_results.csv` của nhiều hệ thống: `ky_tu_hay_nham.md` liệt kê 10 cặp nhầm nhiều nhất của mỗi hệ thống, kèm những mẫu hệ thống này đúng còn hệ thống kia sai.

4. **Viết nhận xét** `Du_an/report/output/so_sanh/nhan_xet.md` bằng tiếng Việt, theo các mục: độ chính xác, tốc độ và tài nguyên, nhu cầu dữ liệu, độ bền với nhiễu (nếu có số liệu), lỗi đặc trưng của từng phương pháp, kết luận nên dùng phương pháp nào trong hoàn cảnh nào.
   Chỉ nêu những gì số liệu chứng minh được. Chênh lệch nhỏ (dưới khoảng 1%) hoặc tập test nhỏ thì nói rõ là chưa đủ để kết luận.

5. **Báo lại** ngắn gọn: bảng tóm tắt, phương pháp nào tốt hơn ở tiêu chí nào, các cảnh báo về tính công bằng, danh sách file đã tạo.
