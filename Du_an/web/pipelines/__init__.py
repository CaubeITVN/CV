import os

from . import dbnet_vietocr, mser_hog_svm, yolo_vietocr

# Thứ tự hiển thị trên giao diện: truyền thống trước, hai cấu hình hiện đại sau.
PIPELINES = {m.KEY: m for m in (mser_hog_svm, dbnet_vietocr, yolo_vietocr)}

# Thư mục kết quả mới nhất của từng notebook trong Du_an/results/ để trang "Kết quả đánh giá" đọc.
METRICS_DIRS = {
    mser_hog_svm.KEY: os.path.join('MSER_HOG_SVM', 'v2'),
    dbnet_vietocr.KEY: os.path.join('DBNet_VietOCR', 'v3'),
    yolo_vietocr.KEY: os.path.join('YOLO_VietOCR', 'v3'),
}
