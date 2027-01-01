"""Streamlit interface for the ChromaLab machine learning project."""

import csv
from hashlib import sha256
from io import BytesIO, StringIO
from math import isinf
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from color_quantization import (
    EXPERIMENT_K, MEASUREMENT_COLUMNS, CompressionResult, SourceImage,
    compress_image, load_image, measurement,
)


ASSETS = Path(__file__).resolve().parent / "assets"
SAMPLES = {
    "Hồ mùa thu (PNG)": "ho-mua-thu.png",
    "Mảng màu (PNG)": "mang-mau.png",
    "Hồ mùa thu (JPEG Q75)": "ho-mua-thu-q75.jpg",
}
METRIC_NAMES = {
    "PSNR (dB)": "psnr_db",
    "MSE": "mse",
    "PNG (KiB)": "png_kib",
    "Tỷ lệ nén": "compression_ratio",
    "Thời gian (ms)": "processing_ms",
}


def size_label(value: int) -> str:
    return f"{value / 1024:.2f} KiB"


def score_label(value: float) -> str:
    return "∞" if isinf(value) else f"{value:.2f}"


def show_comparison(source: SourceImage, result: CompressionResult, filename: str) -> None:
    with st.container(border=True):
        left, right = st.columns([2, 1], vertical_alignment="center")
        left.subheader("So sánh hình ảnh")
        with right:
            mode = st.radio(
                "Kiểu so sánh", ["Song song", "Thanh trượt"], horizontal=True,
                label_visibility="collapsed",
            )
        if mode == "Song song":
            left, right = st.columns(2)
            left.image(source.rgb, caption=f"Ảnh gốc · {source.width} × {source.height}", width="stretch")
            right.image(result.png, caption=f"Ảnh nén · K = {result.k}", width="stretch")
        else:
            position = st.slider("Phần ảnh gốc hiển thị (%)", 0, 100, 50)
            split_at = source.width * position // 100
            with Image.open(BytesIO(result.png)) as image:
                split = np.array(image.convert("RGB"))
            split[:, :split_at] = source.rgb[:, :split_at]
            st.image(split, caption="Ảnh gốc bên trái · Ảnh nén bên phải", width=min(source.width, 760))

        palette, download = st.columns([3, 1], vertical_alignment="bottom")
        palette.caption(f"Bảng màu · {len(result.palette)} màu thực tế")
        visible = result.palette[:24]
        swatches = []
        for red, green, blue in visible:
            color = f"#{red:02x}{green:02x}{blue:02x}"
            swatches.append(f'<span class="swatch" title="{color}" style="background:{color}"></span>')
        if len(result.palette) > len(visible):
            swatches.append(f'<span class="more-swatches">+{len(result.palette) - len(visible)}</span>')
        palette.html('<div class="palette">' + "".join(swatches) + "</div>")
        download.download_button(
            "Tải ảnh nén", result.png, f"{Path(filename).stem}-k{result.k}.png",
            mime="image/png", on_click="ignore", icon=":material/download:", width="stretch",
        )

    st.subheader("Chỉ số đánh giá")
    mse, psnr, ratio, time = st.columns(4)
    mse.metric("MSE", f"{result.mse:.2f}", border=True)
    psnr.metric("PSNR", f"{score_label(result.psnr_db)} dB", border=True)
    ratio.metric("Tỷ lệ nén", f"{result.compression_ratio:.2f}×", border=True)
    time.metric("Thời gian", f"{result.processing_ms:.1f} ms", border=True)
    st.caption(f"Dung lượng tệp gốc {size_label(source.original_bytes)} → PNG {size_label(len(result.png))}.")


def benchmark_csv(rows: list[dict]) -> str:
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=MEASUREMENT_COLUMNS)
    writer.writeheader()
    # Prevent a user-provided filename from being evaluated as a spreadsheet formula.
    for row in rows:
        name = row["filename"]
        safe = "'" + name if name.lstrip().startswith(("=", "+", "-", "@")) else name
        writer.writerow({**row, "filename": safe})
    return buffer.getvalue()


def show_experiment(source: SourceImage, filename: str) -> None:
    results = st.session_state.benchmark
    st.subheader("Thực nghiệm theo giá trị K")
    st.caption("So sánh K = 8, 16, 32, 64 trên cùng ảnh. Giao diện đo thời gian một lần cho mỗi K.")
    if not results:
        st.info("Chọn Chạy thực nghiệm để tạo bảng so sánh và tệp CSV.", icon=":material/analytics:")
        return

    rows = [measurement(filename, source, results[k]) for k in EXPERIMENT_K]
    display = [
        {
            "K": row["k"], "Màu thực tế": row["effective_colors"], "MSE": f"{row['mse']:.2f}",
            "PSNR (dB)": score_label(row["psnr_db"]), "PNG (KiB)": f"{row['png_bytes'] / 1024:.2f}",
            "Tỷ lệ nén": f"{row['compression_ratio']:.2f}×", "Thời gian (ms)": f"{row['processing_ms']:.1f}",
        }
        for row in rows
    ]
    st.dataframe(display, hide_index=True, width="stretch")
    chart, action = st.columns([3, 1])
    with chart:
        metric = st.selectbox("Chỉ số biểu đồ", METRIC_NAMES)
        key = METRIC_NAMES[metric]
        points = []
        for row in rows:
            value = row["png_bytes"] / 1024 if key == "png_kib" else row[key]
            if not isinf(value):
                points.append({"K": row["k"], metric: value})
        if len(points) != len(rows):
            st.caption("PSNR vô hạn được hiển thị trong bảng.")
        if points:
            st.line_chart(points, x="K", y=metric, color="#634ee8", height=205)
    with action:
        st.download_button(
            "Xuất CSV", benchmark_csv(rows), "chromalab-thuc-nghiem.csv",
            mime="text/csv", on_click="ignore", icon=":material/download:", width="stretch",
        )


def main() -> None:
    st.set_page_config(page_title="ChromaLab · K-means RGB", layout="wide")
    st.html("""
    <style>
    .block-container {padding-top: 3.4rem; padding-bottom: 3rem; max-width: 1320px}
    [data-testid="stSidebar"] {border-right: 1px solid #dfe3f2}
    [data-testid="stVerticalBlockBorderWrapper"] {background-color: #ffffff; border-radius: 16px}
    [data-testid="stMetric"] {background: white; border-radius: 12px}
    [data-testid="stImage"] img {border-radius: 9px}
    .lab-tag {display: inline-block; color: #4e3ac8; background: #ebe8ff; border-radius: 6px;
              padding: .28rem .54rem; font-size: .74rem; font-weight: 700; letter-spacing: .09em}
    .palette {display: flex; flex-wrap: wrap; align-items: center; gap: 4px; min-height: 1.5rem}
    .swatch {height: 18px; width: 20px; border: 1px solid #191d3426; border-radius: 4px}
    .more-swatches {font-size: .8rem; color: #5d6481}
    @media (max-width: 600px) {.block-container {padding-top: 3.4rem}}
    </style>
    <span class="lab-tag">ĐỒ ÁN MACHINE LEARNING</span>
    """)
    st.title("ChromaLab · Nén ảnh màu K-means")
    st.write("Lượng tử hóa màu RGB bằng Python và đo sự đánh đổi giữa chất lượng ảnh và dung lượng.")

    with st.sidebar:
        st.header("Cấu hình nén")
        origin = st.radio("Nguồn ảnh", ["Ảnh mẫu", "Tải ảnh lên"], horizontal=True)
        if origin == "Ảnh mẫu":
            sample = st.selectbox("Chọn ảnh mẫu", SAMPLES)
            filename = SAMPLES[sample]
            payload = (ASSETS / filename).read_bytes()
        else:
            upload = st.file_uploader("Tệp ảnh", type=["png", "jpg", "jpeg", "webp", "bmp", "avif"])
            st.caption("Tối đa 25 MiB, 8.847.360 pixel và 4.096 pixel mỗi cạnh.")
            if upload is None:
                st.info("Chọn một ảnh để bắt đầu.", icon=":material/upload:")
                return
            filename, payload = upload.name, upload.getvalue()

        selected_k = st.selectbox("Số cụm màu (K)", (*EXPERIMENT_K, "Tùy chỉnh"), index=1)
        if selected_k == "Tùy chỉnh":
            selected_k = st.number_input("Nhập giá trị K", min_value=2, max_value=256, value=16, step=1)
        compress_clicked = st.button("Nén ảnh", type="primary", width="stretch", icon=":material/bolt:")
        benchmark_clicked = st.button("Chạy thực nghiệm", width="stretch", icon=":material/science:")
        st.caption("Python · scikit-learn · Pillow")


    token = (filename, sha256(payload).digest())
    changed = token != st.session_state.get("source_token")
    if changed:
        try:
            source = load_image(payload)
        except ValueError as error:
            st.error(str(error))
            return
        with st.spinner("Đang phân cụm màu…"):
            result = compress_image(source, selected_k)
        st.session_state.update(
            source_token=token, source_image=source, result=result, benchmark={},
        )

    source = st.session_state.source_image
    if benchmark_clicked:
        progress = st.progress(0, text="Đang chạy thực nghiệm...")
        results = {}
        for index, k in enumerate(EXPERIMENT_K, start=1):
            results[k] = compress_image(source, k)
            progress.progress(index / len(EXPERIMENT_K), text=f"Đã xong K = {k}")
        progress.empty()
        st.session_state.benchmark = results
        if selected_k in results:
            st.session_state.result = results[selected_k]
        else:
            st.session_state.result = compress_image(source, selected_k)
    elif compress_clicked and not changed:
        with st.spinner(f"Đang chạy K-means với K = {selected_k}…"):
            st.session_state.result = compress_image(source, selected_k)

    if changed or compress_clicked or benchmark_clicked:
        st.session_state.benchmark_view = "Kết quả nén hiện tại"
    if st.session_state.benchmark:
        with st.sidebar:
            view = st.selectbox(
                "Xem ảnh từ bảng thực nghiệm", ("Kết quả nén hiện tại", *EXPERIMENT_K),
                key="benchmark_view",
            )
    else:
        view = "Kết quả nén hiện tại"
    result = st.session_state.benchmark.get(view, st.session_state.result)
    show_comparison(source, result, filename)
    show_experiment(source, filename)
    with st.expander("Cách tính chỉ số"):
        st.markdown(
            "MSE là sai số bình phương trung bình của cả ba kênh RGB. "
            "PSNR = 10 × log₁₀(255² / MSE). "
            "Tỷ lệ nén = byte tệp gốc / byte PNG đầu ra. Thời gian gồm học tâm cụm, gán pixel "
            "và mã hóa PNG, đo trên tiến trình Python."
        )
        st.markdown("[Tài liệu của M. Emre Celebi](https://doi.org/10.1016/j.imavis.2010.10.002)")
    st.caption("Ảnh tải lên được xử lý trong phiên Streamlit trên máy đang chạy ứng dụng.")


if __name__ == "__main__":
    main()


