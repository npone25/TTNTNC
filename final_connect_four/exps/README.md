# Quản lý kết quả thí nghiệm

Mỗi lần chạy thí nghiệm là một thư mục riêng, theo mẫu quản lý của thầy. Danh sách đầy đủ các lần chạy, mục tiêu, kết quả chính và quyết định rút ra nằm trong `nhat_ky_thi_nghiem.csv` (bản trên Google Sheets: xem README chính).

## Tên thư mục

`exps-<notebook>-<nội dung>-<phiên bản>-<số thứ tự>`, ví dụ `exps-nb5-cap7_rq3-v2-02` là lần chạy thứ 2 của notebook nb5 (cấp 7, RQ3) ở phiên bản 2. Phiên bản `v1` là kết quả ở tag git `v1-ket-qua`; `v2` là phiên bản hiện tại. Lần chạy dùng chung cho cả hai phiên bản không ghi phiên bản.

## Trong mỗi thư mục

- `params_cfg.json`: toàn bộ tham số của lần chạy (phần tương ứng trong `config.yaml` lúc chạy, siêu tham số huấn luyện, thông tin dữ liệu), notebook, commit, người viết code, người chạy.
- `train.log.txt`: nội dung notebook in ra màn hình khi chạy.
- `train_logs.csv`: đường cong học từng epoch (mạng Keras) hoặc từng lô (REINFORCE), nếu lần chạy có huấn luyện.
- `metrics_mean.json`: các số kết quả chính. `metrics/`: các bảng CSV đầy đủ.
- `model/`: mô hình lưu được, kèm file `.json` báo cáo huấn luyện và cấu hình máy. `checkpoints/`: checkpoint trung gian (không đẩy lên git).
- `figures/`: hình do lần chạy tạo ra.
- `logs/`: log thô từng ván (chỉ với các lần chạy cũ đã lưu trữ). Log thô của lần chạy hiện tại nằm ở `results/logs/`, đường dẫn ghi trong `params_cfg.json`.
- Bản notebook đã chạy (`nb*.ipynb`) hoặc script tạo ra kết quả.

`app_cfg.json` ở thư mục này ghi cấu hình chung: môi trường chạy, đường dẫn dữ liệu, cấu hình bảy tác tử.

## Quan hệ với `files/` và `results/`

Code và notebook vẫn đọc ghi ở `files/` (dữ liệu và 3 mô hình cuối) và `results/` (bảng, hình, log của phiên bản hiện tại), nên chạy lại không cần sửa đường dẫn. Các thư mục `exps-...-v2-...` chứa bản sao kết quả của phiên bản hiện tại; kết quả và mô hình cũ (phiên bản 1, lần 1 của cấp 7 phiên bản 2, checkpoint cấp 6) chỉ còn nằm trong `exps/`.

## Thêm một lần chạy mới

1. Tạo thư mục `exps-<notebook>-<nội dung>-<phiên bản>-<số tiếp theo>`.
2. Chép vào đủ các file ở trên (ít nhất `params_cfg.json`, `train.log.txt`, `metrics_mean.json`, notebook đã chạy).
3. Thêm một dòng vào nhật ký thí nghiệm (Google Sheets và `nhat_ky_thi_nghiem.csv`).
