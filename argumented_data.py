import pandas as pd
from PIL import Image
import os
from tqdm import tqdm # 用于显示进度条，可选
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF # For specific functional transforms like hflip

# --- 配置参数 ---
base_data_csv = 'train_split_gt.csv' # 原始数据CSV，第一列：图片绝对路径，第二列：标签
output_dir = './data/argumented_data' # 增广图片保存目录
output_csv_filename = 'argumented_train_gt.csv' # 输出的包含增广数据的新CSV文件名

# 新增：增广相关参数
num_additional_augmentations = 2 # 除了固定的水平翻转外，额外生成多少张随机增广图片
rotation_degrees = 15          # 随机旋转的最大角度 (+/- degrees)
brightness_factor = 0.3        # 随机亮度调整因子 (e.g., 0.3 means 0.7 to 1.3 of original)
contrast_factor = 0.3          # 随机对比度调整因子

# --- GPU 配置 ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"将使用设备: {device}")

# --- 定义随机增广的转换 ---
# Note: T.ToTensor() normalizes to [0,1] and changes HWC to CHW
# T.ToPILImage() converts back from CHW Tensor to HWC PIL Image
# We apply ToTensor and ToPILImage outside the main augmentation chain for flexibility
# if we want to save tensors directly or do other tensor operations.

# These transforms expect a Tensor as input
additional_augment_transforms = T.Compose([
    T.RandomRotation(degrees=(-rotation_degrees, rotation_degrees)),
    T.ColorJitter(brightness=brightness_factor, contrast=contrast_factor),
    # T.RandomHorizontalFlip(p=0.5), # Can also add random flip here if desired for *some* of the additional ones
])

# --- 确保输出目录存在 ---
os.makedirs(output_dir, exist_ok=True)
print(f"输出目录 '{output_dir}' 已确保存在。")

# --- 读取原始CSV数据 ---
try:
    df_base = pd.read_csv(base_data_csv, header=None, names=['image_path', 'label'])
except FileNotFoundError:
    print(f"错误: 原始CSV文件 '{base_data_csv}' 未找到。请确保文件路径正确。")
    exit()
except pd.errors.EmptyDataError:
    print(f"错误: 原始CSV文件 '{base_data_csv}' 为空。")
    exit()

print(f"成功读取 {len(df_base)} 条记录从 '{base_data_csv}'。")

# --- 准备存储新数据的列表 ---
augmented_data_list = []

# --- 遍历原始数据，进行增广并记录 ---
print(f"开始进行数据增广 (固定翻转 + {num_additional_augmentations} 种随机增广)...")
for index, row in tqdm(df_base.iterrows(), total=df_base.shape[0], desc="处理图片"):
    original_image_path = row['image_path']
    label = row['label']

    # 1. 将原始图片信息添加到新列表
    # 确保原始路径是绝对路径
    augmented_data_list.append([os.path.abspath(original_image_path), label])

    try:
        # 使用Pillow加载图片
        img_pil = Image.open(original_image_path).convert('RGB') # Ensure RGB for transforms

        # ---- 2. 进行固定的图片增广：水平翻转 ----
        # Option A: Pillow flip (CPU only)
        # flipped_img_pil = img_pil.transpose(Image.FLIP_LEFT_RIGHT)

        # Option B: Torchvision flip (can be on GPU, more consistent with other transforms)
        # Convert PIL to Tensor, move to device, transform, move back to CPU, convert to PIL
        img_tensor = T.ToTensor()(img_pil).to(device) # ToTensor converts to [0,1] float CHW
        flipped_tensor = TF.hflip(img_tensor)
        flipped_img_pil = T.ToPILImage()(flipped_tensor.cpu()) # ToPILImage expects CHW tensor

        original_filename = os.path.basename(original_image_path)
        flipped_filename = f"flipped_{original_filename}"
        flipped_image_path = os.path.join(output_dir, flipped_filename)
        flipped_image_path_abs = os.path.abspath(flipped_image_path)

        flipped_img_pil.save(flipped_image_path_abs)
        augmented_data_list.append([flipped_image_path_abs, label])

        # ---- 3. 进行额外的随机增广 ----
        # We re-use the original image tensor (img_tensor) for these
        # or could re-load img_pil and convert for each if memory is a concern for many tensors
        # For simplicity, let's re-use the original PIL image and convert each time for augmentation
        # to ensure transforms get a fresh CHW tensor normalized to [0,1]
        
        for i in range(num_additional_augmentations):
            # Convert original PIL image to tensor and move to device
            current_tensor_gpu = T.ToTensor()(img_pil).to(device)

            # Apply the sequence of random augmentations
            augmented_tensor_gpu = additional_augment_transforms(current_tensor_gpu)

            # Convert back to PIL image (after moving tensor to CPU)
            augmented_img_pil = T.ToPILImage()(augmented_tensor_gpu.cpu())

            augmented_filename = f"aug_{i}_{original_filename}"
            augmented_image_path = os.path.join(output_dir, augmented_filename)
            augmented_image_path_abs = os.path.abspath(augmented_image_path)

            augmented_img_pil.save(augmented_image_path_abs)
            augmented_data_list.append([augmented_image_path_abs, label])

    except FileNotFoundError:
        print(f"\n警告: 图片文件未找到 '{original_image_path}'。跳过此图片。")
    except RuntimeError as e:
        if "CUDA out of memory" in str(e):
            print(f"\n警告: CUDA显存不足处理图片 '{original_image_path}'。尝试在CPU上处理。错误: {e}")
            # Fallback to CPU for this image or skip - for simplicity, skipping here.
            # You could implement a CPU fallback path if necessary.
            print(f"跳过图片 '{original_image_path}' 由于显存问题。")
        else:
            print(f"\n警告: 处理图片 '{original_image_path}' 时发生运行时错误: {e}。跳过此图片。")
    except Exception as e:
        print(f"\n警告: 处理图片 '{original_image_path}' 时发生错误: {e}。跳过此图片。")

# --- 将增广后的数据保存到新的CSV文件 ---
df_augmented = pd.DataFrame(augmented_data_list, columns=['image_path', 'label'])
output_csv_path = os.path.join(os.getcwd(), output_csv_filename)

df_augmented.to_csv(output_csv_path, header=False, index=False)

num_generated_augmentations = len(df_augmented) - len(df_base)
print(f"\n数据增广完成！")
print(f"共生成 {num_generated_augmentations} 张增广图片。")
print(f"所有 {len(df_augmented)} 条记录（原始+增广）已保存到 '{output_csv_path}'。")
print(f"增广图片保存在目录: '{os.path.abspath(output_dir)}'。")

# --- 验证输出 (可选) ---
print("\n新CSV文件的前5行内容：")
try:
    df_check = pd.read_csv(output_csv_path, header=None, names=['image_path', 'label'])
    print(df_check.head())
except Exception as e:
    print(f"无法读取新生成的CSV文件进行验证: {e}")
# -- version 1 --
# import pandas as pd
# from PIL import Image
# import os
# from tqdm import tqdm # 用于显示进度条，可选

# # --- 配置参数 ---
# base_data_csv = 'train_split_gt.csv' # 原始数据CSV，第一列：图片绝对路径，第二列：标签
# output_dir = './data/argumented_data' # 增广图片保存目录
# output_csv_filename = 'argumented_train_gt.csv' # 输出的包含增广数据的新CSV文件名

# # --- 确保输出目录存在 ---
# os.makedirs(output_dir, exist_ok=True)
# print(f"输出目录 '{output_dir}' 已确保存在。")





# # --- 读取原始CSV数据 ---
# try:
#     df_base = pd.read_csv(base_data_csv, header=None, names=['image_path', 'label'])
# except FileNotFoundError:
#     print(f"错误: 原始CSV文件 '{base_data_csv}' 未找到。请确保文件路径正确。")
#     exit()
# except pd.errors.EmptyDataError:
#     print(f"错误: 原始CSV文件 '{base_data_csv}' 为空。")
#     exit()

# print(f"成功读取 {len(df_base)} 条记录从 '{base_data_csv}'。")

# # --- 准备存储新数据的列表 ---
# augmented_data_list = []

# # --- 遍历原始数据，进行增广并记录 ---
# print("开始进行数据增广（镜像翻转）...")
# for index, row in tqdm(df_base.iterrows(), total=df_base.shape[0], desc="处理图片"):
#     original_image_path = row['image_path']
#     label = row['label']

#     # 1. 将原始图片信息添加到新列表
#     # 确保原始路径是绝对路径 (虽然输入说明是绝对路径，这里再次确认)
#     augmented_data_list.append([os.path.abspath(original_image_path), label])

#     # 2. 进行图片增广：水平翻转
#     try:
#         img = Image.open(original_image_path)
        
#         # 执行水平翻转
#         flipped_img = img.transpose(Image.FLIP_LEFT_RIGHT)
        
#         # 构建增广图片的输出路径
#         original_filename = os.path.basename(original_image_path)
#         # 为了避免潜在的文件名冲突和更清晰的标识，可以添加前缀
#         augmented_filename = f"flipped_{original_filename}"
#         augmented_image_path = os.path.join(output_dir, augmented_filename)
#         augmented_image_path_abs = os.path.abspath(augmented_image_path) # 获取绝对路径
        
#         # 保存增广后的图片
#         flipped_img.save(augmented_image_path_abs)
        
#         # 将增广图片信息添加到新列表
#         augmented_data_list.append([augmented_image_path_abs, label]) # 标签不变

#     except FileNotFoundError:
#         print(f"\n警告: 图片文件未找到 '{original_image_path}'。跳过此图片。")
#     except Exception as e:
#         print(f"\n警告: 处理图片 '{original_image_path}' 时发生错误: {e}。跳过此图片。")

# # --- 将增广后的数据保存到新的CSV文件 ---
# df_augmented = pd.DataFrame(augmented_data_list, columns=['image_path', 'label'])
# output_csv_path = os.path.join(os.getcwd(), output_csv_filename) # 保存到当前工作目录

# # 按照要求，输出的CSV不包含header
# df_augmented.to_csv(output_csv_path, header=False, index=False)

# print(f"\n数据增广完成！")
# print(f"共生成 {len(df_augmented) - len(df_base)} 张增广图片。")
# print(f"所有 {len(df_augmented)} 条记录（原始+增广）已保存到 '{output_csv_path}'。")
# print(f"增广图片保存在目录: '{os.path.abspath(output_dir)}'。")

# # --- 验证输出 (可选) ---
# print("\n新CSV文件的前5行内容：")
# try:
#     df_check = pd.read_csv(output_csv_path, header=None, names=['image_path', 'label'])
#     print(df_check.head())
# except Exception as e:
#     print(f"无法读取新生成的CSV文件进行验证: {e}")