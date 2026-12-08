# MusicRetrieval – Hệ thống tìm kiếm âm nhạc theo nội dung

Hệ thống trích xuất vector đặc trưng âm thanh 75 chiều, chuẩn hóa Z-score và sử dụng Cosine Similarity để tìm kiếm Top 5 bản nhạc tương đồng.

## 1. Cài đặt môi trường

Yêu cầu: Python 3.12 (khuyến nghị), VS Code và dữ liệu âm thanh gốc nếu cần nghe kết quả hoặc kiểm nghiệm.

Giải nén dự án, mở thư mục `MusicRetrieval` bằng VS Code, mở Terminal (PowerShell) và chạy:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Chạy giao diện demo

```powershell
.\.venv\Scripts\python.exe -m streamlit run 3_app_demo.py
```

Truy cập `http://localhost:8501` trên trình duyệt.

- Nhập đường dẫn thư mục dữ liệu gốc tại mục **Thư mục dataset** ở thanh bên.
- Tải lên file WAV/MP3 hoặc chọn file mẫu, chọn đoạn âm thanh cần tìm kiếm.
- Xem Top 5 kết quả, độ tương đồng, biểu đồ đặc trưng và phần kiểm nghiệm.

Dự án đã có sẵn `music_features.db`, nên không cần xây dựng lại CSDL để chạy demo.

## 3. Chạy tìm kiếm và đánh giá bằng Terminal (tùy chọn)

Đặt thư mục dữ liệu gốc vào `MusicRetrieval/dataset` hoặc thay `dataset` trong lệnh bằng đường dẫn thực tế.

Tìm kiếm bằng file mẫu:

```powershell
.\.venv\Scripts\python.exe 2_search_and_evaluate.py --dataset "dataset" --query "queries/guitar_124.wav" --mode search
```

Đánh giá hệ thống trên dữ liệu gốc:

```powershell
.\.venv\Scripts\python.exe 2_search_and_evaluate.py --dataset "dataset" --mode evaluate --eval-mode both
```

Kết quả được lưu trong thư mục `search_results/`.

## 4. Xây dựng lại cơ sở dữ liệu (chỉ khi cần)

Thư mục dataset chứa các file WAV được phân theo 6 nhóm: Piano, Guitar, Violin, Jazz, EDM và Giao hưởng - Hoà Tấu.

```powershell
.\.venv\Scripts\python.exe 1_build_database.py --dataset "dataset" --replace
```

Lệnh trên ghi đè CSDL hiện có. Nên sao lưu `music_features.db` trước khi thực hiện.

## Lưu ý

- File ZIP mã nguồn không chứa dataset gốc; thư mục `queries/` chỉ chứa các file truy vấn mẫu, không phải dataset.
- Nếu thiếu dataset gốc, vẫn có thể truy vấn file tải lên với CSDL có sẵn để xem kết quả xếp hạng, nhưng không thể nghe các bản nhạc kết quả bị thiếu hoặc thực hiện kiểm nghiệm cần dữ liệu gốc.
- Dừng ứng dụng bằng `Ctrl + C` trong Terminal.
