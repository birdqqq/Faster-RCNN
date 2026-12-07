#新数据在计算坐标时需要交换横纵坐标！！！！
import os

# 设置文件夹路径
folder_path = r"C:\Users\qihao\Desktop\好图"  # 替换为你的文件夹路径

# 获取文件夹中所有的 .mat.jpg 文件
mat_jpg_files = [f for f in os.listdir(folder_path) if f.endswith('.mat.png')]

# 遍历文件并重命名
for file_name in mat_jpg_files:
    # 设置新的文件名，将 .mat.jpg 替换为 .jpg
    new_name = file_name.replace(".mat.png", ".jpg")
    # 获取文件的完整路径
    old_path = os.path.join(folder_path, file_name)
    new_path = os.path.join(folder_path, new_name)
    # 重命名文件
    os.rename(old_path, new_path)

print("文件重命名完成！")
# #
# import os
# import pandas as pd
#
# # 设置文件夹路径
# folder_path = r'C:\Users\qihao\Desktop\坐标'  # 替换为你的文件夹路径
#
# # 遍历文件夹中的所有CSV文件
# for file_name in os.listdir(folder_path):
#     # 只处理CSV文件
#     if file_name.endswith('.csv'):
#         file_path = os.path.join(folder_path, file_name)
#
#         # 读取CSV文件
#         data = pd.read_csv(file_path)
#
#         # 交换第一列和第二列的位置
#         cols = data.columns.tolist()
#         cols[0], cols[1] = cols[1], cols[0]
#         data = data[cols]
#
#         # 保存修改后的CSV文件
#         data.to_csv(file_path, index=False)
#         print(f"{file_name} 列交换完成！")
#
# print("所有CSV文件处理完成！")
