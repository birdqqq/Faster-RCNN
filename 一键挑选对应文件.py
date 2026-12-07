import os
import shutil

# 文件夹路径
folder_A = r'C:\Users\qihao\Desktop\好图'  # 替换为A文件夹路径(好图文件夹)
folder_B = r'E:\Deeplearning\resnet_rpn_roi\Faster_RCNN\VOCdevkit_yuce\VOC2007_test\Annotations'  # 替换为B文件夹路径（原文件夹）
destination_folder = r'E:\Deeplearning\resnet_rpn_roi\Faster_RCNN\VOCdevkit_yuce\VOC2007_with_CFAR\Annotations'  # 替换为目标文件夹路径（好的 存放位置）

# 遍历A文件夹中的所有文件
for file_name_A in os.listdir(folder_A):
    # 获取文件名（不含后缀）
    name_without_ext = os.path.splitext(file_name_A)[0]

    # 在B文件夹中寻找同名文件（不含后缀）
    for file_name_B in os.listdir(folder_B):
        if os.path.splitext(file_name_B)[0] == name_without_ext:
            # 找到同名文件，执行复制操作
            source_path = os.path.join(folder_B, file_name_B)
            destination_path = os.path.join(destination_folder, file_name_B)
            shutil.copy2(source_path, destination_path)
            print(f"已复制文件: {file_name_B} 到目标文件夹")
            break  # 跳出内层循环，避免重复查找

print("文件复制完成！")
