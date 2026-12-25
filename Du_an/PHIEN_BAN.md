# Lịch sử phiên bản notebook và kết quả (cập nhật 2026-11-13)

Số liệu trên test VinText 500 ảnh, đơn vị %. Nguồn: `results/<Hệ thống>/vN/metrics_summary.json`.

| Hệ thống | Notebook | Kết quả | Det F1 | Rec acc (crop GT) | E2E F1 | Ghi chú |
|---|---|---|---|---|---|---|
| MSER+HOG+SVM v1 | `notebooks/01_MSER_HOG_SVM.ipynb` | `results/MSER_HOG_SVM/v1/` | 1.41 (v0) / **15.20 (v5)** | 6.71 / 7.65 | 0.04 / 0.49 | **LỖI:** metrics_summary.json là bản v0 baseline; bản tốt nhất v5 chỉ có trong `ablation_results.csv`. Báo cáo + /so-sanh đang dùng số v0 → cần quyết định |
| DBNet+VietOCR v1 | (không còn) | `results/DBNet_VietOCR/v1/` | — | — | — | baseline, cố ý không lưu metrics |
| DBNet+VietOCR v2 | `notebooks/02_DBNet_VietOCR.ipynb` | `results/DBNet_VietOCR/v2/` | 72.81 | 81.13 | 60.24 | Hiện đại 1 chính thức hiện tại. Chạy trên L4 |
| YOLOv8n+VietOCR v1 | `notebooks/03a_YOLOv8_VietOCR.ipynb` | `results/YOLO_VietOCR/v1/` | 75.92 | 60.15 | 51.52 | hộp ngang, VietOCR pretrained |
| YOLOv8s-OBB+VietOCR v2 | `notebooks/03b_YOLOv8OBB_VietOCR_FT.ipynb` | `results/YOLO_VietOCR/v2/` | 84.69 | 79.25 | 69.53 | Hiện đại 2 chính thức hiện tại. Chạy trên L4 |
| MSER+HOG+SVM **v2** | `notebooks/01_MSER_HOG_SVM_v2.ipynb` | Drive `CV/results/MSER_HOG_SVM_v2` | chưa chạy | | | đã viết xong + đã rà lỗi (55 cell, JSON/AST hợp lệ) |
| DBNet+VietOCR **v3** | `notebooks/02_DBNet_VietOCR_v3.ipynb` | Drive `CV/results/DBNet_VietOCR_v3` | chưa chạy | | | đã viết + đã rà lỗi (sửa: head chạy FP32 dưới AMP, thứ tự init_info khi resume, _Stub unpickle) |
| YOLOv8s-OBB+VietOCR **v3** | `notebooks/03c_YOLOv8OBB_VietOCR_v3.ipynb` | Drive `CV/results/YOLO_VietOCR_v3` | chưa chạy | | | đã viết + đã rà lỗi |

Mọi notebook đọc `/content/drive/MyDrive/CV/data/VinText_xuly.zip` (bản đã sửa EXIF bởi `xuly_data.ipynb`; 16 ảnh EXIF chỉ nằm ở train/val, test không bị ảnh hưởng) và lưu kết quả vào `/content/drive/MyDrive/CV/results/`.

## Phân tích chính (từ v1/v2)

- **YOLO v2:** lỗi E2E chủ yếu do detector bỏ sót chữ nhỏ (<15 px sót 33%); CER E2E 25.35 = 18.5 do GT bị sót + 6.8 do nhận sai. mAP bão hoà từ ep ~30 ở imgsz 960. OCR FT chững ~77% val; 27% lỗi chỉ sai dấu.
- **DBNet v2:** underfit (2250 iter, không pretrain chữ); recall <15 px chỉ 49%; 1046 FN do gộp nhiều từ; hậu xử lý chậm (mask toàn ảnh/contour), BOX_THRESH ≤ PROB_THRESH nên vô tác dụng; dò ngưỡng chỉ trên val[:120].
- **MSER v1:** MSER chỉ phủ ~49% GT; gom từ single-linkage tạo hộp khổng lồ; tách ký tự VPP cực tính cố định → chỉ 21.5% từ tách đúng.
- **Rò rỉ dữ liệu:** `vintext/vintext/vn_dictionary.txt` chứa 100% từ của val/test → KHÔNG dùng cho lexicon. Chỉ dùng từ nhãn train + `general_dict.txt`.
- **SOTA VinText E2E (bài báo):** MTSv3+Dict 68.5/70.3, SwinTextSpotter 71.1, ESTextSpotter 73.6, SwinTextSpotter v2 73.1 (74.9 có thêm TextOCR). Giao thức đánh giá có thể khác (hoa/thường, OBB vs đa giác) — ghi rõ khi so.

## Cải tiến trong bản mới

- **YOLO v3:** imgsz 1280, 100 ep, cos_lr, degrees 5, fliplr 0, resume; quét conf×iou trên val theo E2E F1; order_quad theo góc; VietOCR FT thêm crop từ detector + augment mạnh (jitter đỉnh, JPEG, blur), lr 2e-4 cosine 20 ep; beam/lexicon chỉ bật nếu tăng trên val.
- **DBNet v3:** khởi tạo từ checkpoint MMOCR `dbnet_resnet50_1200e_icdar2015` (356/356 khoá khớp, đảo thứ tự kênh concat FPN ở head); 60 ep, multi-scale 1024–1600, poly lr, AMP, Dice loss, resume mỗi epoch; hậu xử lý box_score_fast; dò INFER {1280,1600}×PROB×BOX×UNCLIP trên đủ 300 val; VietOCR FT như YOLO v3. Kiến trúc giữ nguyên → web vẫn nạp được.
- **MSER v2:** nắn crop + tự xác định cực tính + tách ký tự bằng connected components; SVM thêm mẫu render font; lexicon từ nhãn train; MSER đa kênh + RF lọc ký tự + gom từ láng giềng gần nhất, xuất tứ giác. metrics_summary.json ghi số bản cuối.

## Việc còn dở (cập nhật)

1. ~~Kiểm tra `01_MSER_HOG_SVM_v2.ipynb`~~ → **ĐÃ XONG** (55 cell, JSON hợp lệ, `ast.parse` sạch trừ cell 4 Colab `!unzip`/`!ls`, đã rà lỗi logic/RF/OMP/checkpoint). Chờ chạy trên Colab.
2. ~~Sắp xếp thư mục~~ → **ĐÃ XONG**: `notebooks/<He_thong>/vN/` và `results/<He_thong>/vN/` song song; `xuly_data.ipynb` ở gốc `notebooks/`; đã cập nhật đường dẫn trong `Du_an/CLAUDE.md`, `.claude/skills/so-sanh/SKILL.md`, `PHIEN_BAN.md`.
3. **Chờ người dùng quyết định:** metrics MSER trong báo cáo dùng bản v0 (`1.41%` / `0.04%`) hay bản v5 (`15.20%` / `0.49%`) — hoặc đợi chạy xong MSER v2?
4. `web/pipelines/` lệch notebook (YOLO vẫn v1 hộp ngang; DBNet resize 640 + tham số cũ; VietOCR chưa nạp bản fine-tune). Cập nhật sau khi có kết quả v3.
5. ~~`Du_an/CLAUDE.md` mô tả cắt ảnh YOLO "cắt hộp + 2 px"~~ → **ĐÃ SỬA** thành `YOLOv8-OBB → nắn tứ giác → VietOCR`.
