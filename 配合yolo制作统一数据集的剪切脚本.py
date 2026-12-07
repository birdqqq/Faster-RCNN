import os
import shutil
from argparse import ArgumentParser


def process_files(source_dir, target_dir, file_list_path, mode='copy', file_extension=None):
    """
    根据文件列表将指定文件从源目录复制或剪切到目标目录。

    :param source_dir: 源目录路径
    :param target_dir: 目标目录路径
    :param file_list_path: 包含文件名的 .txt 文件路径
    :param mode: 操作模式，'copy' 或 'move'
    :param file_extension: 如果指定，所有文件将使用这个后缀；如果不指定，则自动查找后缀
    """
    # 确保目标目录存在
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
        print(f"创建目标目录: {target_dir}")

    # 读取文件列表
    with open(file_list_path, 'r', encoding='utf-8') as f:
        file_names = [line.strip() for line in f.readlines()]

    # 遍历文件名并执行操作
    for base_name in file_names:
        # 如果指定了文件后缀，则直接使用
        if file_extension:
            source_path = os.path.join(source_dir, f"{base_name}.{file_extension}")
        else:
            # 如果未指定文件后缀，则在源目录中查找对应的文件
            found = False
            for file in os.listdir(source_dir):
                if file.startswith(base_name):
                    source_path = os.path.join(source_dir, file)
                    found = True
                    break
            if not found:
                print(f"未找到匹配的文件：{base_name}，跳过")
                continue

        target_path = os.path.join(target_dir, os.path.basename(source_path))

        if os.path.exists(source_path):
            if mode == 'copy':
                shutil.copy(source_path, target_path)
                print(f"复制文件: {source_path} -> {target_path}")
            elif mode == 'move':
                shutil.move(source_path, target_path)
                print(f"剪切文件: {source_path} -> {target_path}")
            else:
                raise ValueError("无效的模式！请使用 'copy' 或 'move'。")
        else:
            print(f"文件不存在，跳过: {source_path}")

    print("操作完成！")


if __name__ == "__main__":
    parser = ArgumentParser(description="根据文件列表复制或剪切文件")
    parser.add_argument("--source_dir", default=r'E:\Deeplearning\resnet_rpn_roi\Faster_RCNN\VOCdevkit\VOC2007\Annotations', type=str, help="源目录路径")
    parser.add_argument("--target_dir", default=r'E:\Deeplearning\resnet_rpn_roi\Faster_RCNN\VOCdevkit\VOC2007\test\label', type=str, help="目标目录路径")
    parser.add_argument("--file_list", default=r'C:\Users\qihao\Desktop\yolo\output\test.txt', type=str, help="包含文件名的 .txt 文件路径")
    parser.add_argument("--mode", type=str, default="move", choices=["copy", "move"], help="操作模式：复制或剪切")
    parser.add_argument("--extension",default='xml', type=str, help="指定文件后缀（可选）")
    args = parser.parse_args()

    process_files(args.source_dir, args.target_dir, args.file_list, args.mode, args.extension)