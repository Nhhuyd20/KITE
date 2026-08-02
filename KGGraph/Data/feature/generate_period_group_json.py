import json
from mendeleev import get_all_elements # Dùng hàm này để lấy tất cả nguyên tố

# --- Tạo từ điển chứa dữ liệu ---
period_group_dict = {}

print("Bắt đầu lấy dữ liệu từ mendeleev...")

all_elements = get_all_elements()

for el in all_elements:
    symbol = el.symbol
    period = el.period
    group_id = el.group_id # group_id có thể là None

    # Xử lý giá trị None cho group_id trước khi lưu vào JSON
    # JSON chuẩn không có None, nhưng có null. json.dump sẽ tự chuyển None thành null.
    # Chúng ta vẫn giữ None ở đây, json.dump lo phần chuyển đổi.
    if period is not None: # Chỉ lấy các nguyên tố có chu kỳ xác định
        period_group_dict[symbol] = [period, group_id]
    else:
        print(f"Cảnh báo: Bỏ qua nguyên tố {symbol} vì không có thông tin chu kỳ.")

print(f"Đã lấy dữ liệu cho {len(period_group_dict)} nguyên tố.")

# --- Lưu từ điển vào file JSON ---
output_filename = "period_group_data.json"
try:
    with open(output_filename, 'w', encoding='utf-8') as f:
        # indent=2 để file dễ đọc hơn
        json.dump(period_group_dict, f, ensure_ascii=False, indent=2)
    print(f"Đã lưu dữ liệu thành công vào file: {output_filename}")
except Exception as e:
    print(f"Lỗi khi lưu file JSON: {e}")

# (Tùy chọn) In ra một phần dữ liệu để kiểm tra
# print("\nVí dụ dữ liệu:")
# count = 0
# for symbol, data in period_group_dict.items():
#     print(f"  '{symbol}': {data}")
#     count += 1
#     if count >= 10:
#         break