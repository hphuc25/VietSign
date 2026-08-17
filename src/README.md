# SignLang Web — Dịch ngôn ngữ ký hiệu

Web app đọc ký hiệu qua webcam và dịch ra text. Backend xử lý bằng Mediapipe Holistic + LSTM.

## Cấu trúc

```
webapp/
├── models/
│   ├── LSTM-Mediapipe.keras   # model đã train (200 train / 50 val)
│   └── classes.npy            # 5 nhãn: Do, Hong, Vang, Xanh duong, Xanh la
├── backend/
│   ├── main.py                # FastAPI + WebSocket
│   └── requirements.txt
├── frontend/
│   └── index.html
└── run.sh
```

## Cách chạy

```bash
cd webapp
./run.sh
```

Mở trình duyệt tại `http://localhost:8000`, bật camera và ký hiệu.

## Luồng hoạt động

1. Frontend mở webcam, gửi frame JPEG qua WebSocket `/ws` (10fps)
2. Backend resize 30% → Mediapipe Holistic → 201 features/frame
3. Gom đủ 10 frame → LSTM predict → gửi `{word, confidence}` về
4. Frontend hiển thị chữ dịch

## Lưu ý

- Model chỉ học 5 ký hiệu: **Do, Hong, Vang, Xanh duong, Xanh la**
- Feature extraction phải khớp 100% với lúc train (resize 30%, chuẩn hóa theo mũi + bề rộng vai)
- Cần Python 3.11 (TensorFlow chưa hỗ trợ 3.14) — đã cài qua `uv`
