import argparse
import os
import random
from collections import defaultdict
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from tqdm import tqdm # Thư viện để hiển thị thanh tiến trình

def generate_scaffold(smiles, include_chirality=True):
    """
    Tạo scaffold Bemis-Murcko từ chuỗi SMILES.
    Trả về chuỗi rỗng nếu SMILES không hợp lệ hoặc không tạo được scaffold.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        # print(f"Cảnh báo: Không thể phân tích SMILES: {smiles}") # Bỏ comment nếu muốn xem cảnh báo
        return ''
    try:
        # Tạo scaffold, xem xét tính đối xứng quang học nếu được yêu cầu
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(
            mol=mol, includeChirality=include_chirality
        )
        return scaffold
    except Exception as e:
        # print(f"Cảnh báo: Lỗi khi tạo scaffold cho SMILES {smiles}: {e}") # Bỏ comment nếu muốn xem cảnh báo
        return ''

def load_and_group_smiles(filepath, include_chirality=True):
    """
    Đọc file SMILES, tạo scaffold và nhóm SMILES theo scaffold.
    Sử dụng tqdm để hiển thị tiến trình.
    """
    scaffold_groups = defaultdict(list)
    invalid_smiles_count = 0
    processed_count = 0

    print(f"Bắt đầu đọc và nhóm SMILES từ file: {filepath}")
    try:
        # Đếm số dòng để tqdm có thể hiển thị tổng số
        total_lines = sum(1 for line in open(filepath, 'r'))
        print(f"Tổng số dòng (SMILES dự kiến): {total_lines}")

        with open(filepath, 'r') as f:
            # Sử dụng tqdm để theo dõi tiến trình đọc file
            for line in tqdm(f, total=total_lines, desc="Đang xử lý SMILES"):
                parts = line.strip().split()
                if not parts:
                    continue # Bỏ qua dòng trống

                smiles = parts[0] # Giả sử SMILES là phần tử đầu tiên
                if not smiles:
                    continue # Bỏ qua nếu SMILES rỗng

                processed_count += 1
                scaffold = generate_scaffold(smiles, include_chirality)

                if scaffold: # Chỉ thêm vào nhóm nếu scaffold hợp lệ
                    scaffold_groups[scaffold].append(smiles)
                else:
                    invalid_smiles_count += 1

    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy file {filepath}")
        return None, 0, 0
    except Exception as e:
        print(f"Lỗi khi đọc file {filepath}: {e}")
        return None, 0, 0

    print(f"Hoàn thành nhóm SMILES.")
    print(f"Tổng số SMILES đã xử lý: {processed_count}")
    print(f"Số lượng scaffold (nhóm) duy nhất: {len(scaffold_groups)}")
    print(f"Số lượng SMILES không hợp lệ hoặc không tạo được scaffold: {invalid_smiles_count}")
    return scaffold_groups, processed_count, invalid_smiles_count

# --- ĐÃ CHỈNH SỬA HÀM NÀY ---
def sample_and_save_groups(scaffold_groups, output_dir, output_filename="sampled_smiles.smi", max_samples_per_group=10):
    """
    Lấy mẫu SMILES từ mỗi nhóm scaffold và lưu vào file SMILES.
    Mỗi dòng trong file output sẽ là một SMILES đã được lấy mẫu.
    """
    # Tạo thư mục output nếu chưa tồn tại
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, output_filename)

    print(f"Bắt đầu lấy mẫu và lưu kết quả (chỉ SMILES) vào: {output_path}")
    sampled_count = 0
    groups_sampled_count = 0

    try:
        with open(output_path, 'w') as f:
            # --- KHÔNG GHI HEADER NỮA ---

            # Sử dụng tqdm để theo dõi tiến trình lấy mẫu và ghi file
            for scaffold, smiles_in_group in tqdm(scaffold_groups.items(), desc="Đang lấy mẫu và lưu"):
                if not smiles_in_group:
                    continue # Bỏ qua nhóm rỗng

                # Xác định số lượng mẫu cần lấy
                sample_size = min(len(smiles_in_group), max_samples_per_group)

                # Lấy mẫu ngẫu nhiên không lặp lại
                sampled_smiles = random.sample(smiles_in_group, sample_size)

                # --- CHỈ GHI SMILES, MỖI SMILES MỘT DÒNG ---
                for s_smiles in sampled_smiles:
                    f.write(f"{s_smiles}\n") # Ghi SMILES và ký tự xuống dòng
                    sampled_count += 1
                groups_sampled_count += 1

    except Exception as e:
        print(f"Lỗi khi ghi file output {output_path}: {e}")
        return

    print(f"Hoàn thành việc lấy mẫu và lưu.")
    print(f"Đã lấy mẫu từ {groups_sampled_count} nhóm scaffold.")
    print(f"Tổng số SMILES đã được lấy mẫu và lưu: {sampled_count}")

def main():
    # Thiết lập trình phân tích cú pháp đối số dòng lệnh
    parser = argparse.ArgumentParser(description="Nhóm SMILES theo scaffold và lấy mẫu từ mỗi nhóm.")
    parser.add_argument("--input_smi", help="Đường dẫn đến file .smi đầu vào chứa danh sách SMILES.")
    parser.add_argument("--output_dir", help="Thư mục để lưu file kết quả chứa SMILES đã lấy mẫu.")
    # --- THAY ĐỔI TÊN FILE OUTPUT MẶC ĐỊNH ---
    parser.add_argument("--output_filename", default="sampled_smiles.smi", help="Tên file output (mặc định: sampled_smiles.smi).")
    parser.add_argument("--max_samples", type=int, default=10, help="Số lượng SMILES tối đa lấy mẫu từ mỗi nhóm scaffold (mặc định: 10).")
    parser.add_argument("--no_chirality", action="store_true", help="Không xem xét tính đối xứng quang học khi tạo scaffold.")

    args = parser.parse_args()

    # Xác định có xem xét chirality hay không
    include_chirality = not args.no_chirality

    # Bước 1: Đọc file, tạo scaffold và nhóm SMILES
    scaffold_groups, _, _ = load_and_group_smiles(args.input_smi, include_chirality)

    if scaffold_groups is None:
        print("Không thể xử lý file đầu vào. Kết thúc chương trình.")
        return

    if not scaffold_groups:
        print("Không tìm thấy scaffold hợp lệ nào. Kết thúc chương trình.")
        return

    # Bước 2: Lấy mẫu từ các nhóm và lưu kết quả
    sample_and_save_groups(scaffold_groups, args.output_dir, args.output_filename, args.max_samples)

    print("Chương trình hoàn tất.")

if __name__ == "__main__":
    # Thiết lập seed cho random để có thể tái tạo kết quả nếu cần
    random.seed(42)
    main()