# ChromaLab · Nén ảnh màu bằng K-means

Bài tập lớn môn Học máy: nén ảnh màu bằng K-means Clustering.

ChromaLab dùng Python và scikit-learn để học bảng màu K-means từ ảnh RGB. Giao diện Streamlit cho phép thử K từ 2 đến 256, xem ảnh trước và sau bằng hai chế độ so sánh, tải PNG và xuất kết quả thực nghiệm.

## Cài đặt và chạy

Sử dụng Python 3.12 (khuyến nghị để tương thích với các thư viện đã ghim phiên bản). Tạo môi trường ảo rồi cài thư viện theo các lệnh sau.

```bash
python -m venv .venv
```

Kích hoạt bằng `source .venv/bin/activate` trên macOS hoặc Linux, hay `.venv\Scripts\Activate.ps1` trên Windows PowerShell.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Mở [http://localhost:8501](http://localhost:8501). Chọn ảnh mẫu hoặc tải một tệp PNG, JPEG, WebP, BMP hay AVIF. Giới hạn tệp là 25 MiB, 8.847.360 pixel và 4.096 pixel mỗi cạnh (hỗ trợ 4K UHD 3840 × 2160 và DCI 4K 4096 × 2160). Ảnh tải lên được xử lý trong phiên Streamlit trên máy chạy ứng dụng.

## Chạy lại thực nghiệm

Bấm **Chạy thực nghiệm** trong ứng dụng để đo K = 8, 16, 32, 64 cho ảnh đang mở. Dùng **Xem ảnh từ bảng thực nghiệm** để xem từng kết quả hoặc **Xuất CSV** để lưu các chỉ số.

Dòng lệnh sau chạy cả ba tệp mẫu. Thời gian của mỗi tổ hợp là trung vị của ba lần chạy và các PNG được lưu trong thư mục đã chọn.

```bash
python benchmark.py --repeats 3 --output outputs/benchmark.csv --save-png outputs/png
```

Có thể truyền đường dẫn của một hay nhiều ảnh sau `benchmark.py` để thử dữ liệu khác. [Bảng số liệu của báo cáo](results/thuc-nghiem.csv) có 12 tổ hợp từ ảnh hồ mùa thu PNG, ảnh mảng màu PNG và bản JPEG chất lượng 75 của ảnh hồ mùa thu. Ảnh hồ mùa thu là ảnh tạo sinh dùng để minh họa. Ảnh mảng màu được dựng bằng Pillow.

Trên ảnh hồ mùa thu PNG, tăng K từ 8 lên 64 làm PSNR tăng từ **22,96 lên 31,54 dB** và tăng dung lượng tệp đầu ra từ **71,42 lên 166,30 KiB**. Trên bản JPEG, PNG đầu ra lớn hơn tệp gốc ở K = 32 và 64.

## Thuật toán và mã nguồn

- [color_quantization.py](color_quantization.py) đọc ảnh RGB với nền trắng cho vùng trong suốt, lấy mẫu tối đa 24.000 pixel và học K-means++ với trọng số theo tần suất màu. Sau khi làm tròn tâm RGB, mã gán lại toàn bộ pixel vào tâm gần nhất rồi xuất PNG dạng bảng màu 1, 2, 4 hoặc 8 bit mỗi pixel.
- [app.py](app.py) triển khai giao diện và sử dụng trực tiếp hàm nén Python.
- [benchmark.py](benchmark.py) chạy cùng hàm nén từ dòng lệnh và lưu CSV.

MSE là trung bình sai khác bình phương trên cả ba kênh màu. PSNR bằng 10 × log₁₀(255² / MSE). Tỷ lệ nén là số byte tệp gốc chia cho số byte tệp PNG thực tế. Thời gian gồm học tâm, gán pixel và mã hóa PNG. Giá trị thời gian thay đổi theo phần cứng và tải hệ thống.

Tài liệu tham khảo chính là bài *Improving the Performance of K-Means for Color Quantization* của M. Emre Celebi (2011). [DOI](https://doi.org/10.1016/j.imavis.2010.10.002)

## Cấu trúc thư mục

```text
chromalab-kmeans/
├── app.py                  # Giao diện web Streamlit
├── color_quantization.py          # Thuật toán lượng tử hóa màu và mã hóa PNG
├── benchmark.py            # Chạy thực nghiệm từ dòng lệnh
├── assets/                 # Ba ảnh mẫu minh họa
├── results/                # Số liệu thực nghiệm đã lưu
├── tests/                  # Kiểm thử thuật toán và chỉ số
├── .streamlit/config.toml  # Cấu hình giao diện
└── requirements.txt        # Thư viện cần cài
```

## Kiểm thử

```bash
python -m unittest discover -s tests -v
```

Chương trình không bảo đảm tệp PNG đầu ra luôn nhỏ hơn ảnh nguồn, đặc biệt với JPEG đã nén. Kết quả phụ thuộc nội dung, định dạng đầu vào và số cụm K. Thời gian thực thi là thông tin bổ sung; báo cáo tập trung vào MSE, PSNR, dung lượng tệp và tỷ lệ nén.


