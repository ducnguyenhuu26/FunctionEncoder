# Cách dùng

1. Clone repo nền và các repo baseline:

```bash
git clone https://github.com/tyler-ingebrand/FEtransfer RDT-main
cd RDT-main
git checkout -b rdt
mkdir external
git clone https://github.com/MB-29/CAMEL external/CAMEL
git clone https://github.com/yixinw-lab/TaskExtrapolation external/TaskExtrapolation
```

2. Giải nén gói này, đổi tên thư mục thành `rdt_spec` và đặt trong `RDT-main`.
3. Chép `rdt_spec/CLAUDE.md` ra gốc `RDT-main` để Claude Code tự đọc.
4. Mở Claude Code tại `RDT-main` và dán:

> Đọc CLAUDE.md rồi đọc các file trong rdt_spec theo đúng thứ tự ghi ở đó. Đường dẫn spec/, starter/, checks/ nằm trong rdt_spec/. Chạy các checks trước. Sau đó đưa kế hoạch ngắn cho bước 2 (data adapter, ba head, E1, E2, test) và chờ tôi duyệt. Chưa chạy huấn luyện dài.

Muốn tự kiểm tra trước: `python checks/protocol.py`, `check_math.py`, `check_gn.py`, `smoke.py`.
