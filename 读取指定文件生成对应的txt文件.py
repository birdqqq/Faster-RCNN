import os
#在VOCdevkit\VOC2007\ImageSets\Main中生成train.txt
# 从下一步到voc_annotation.py中调整mode=0 运行 -->mode=2 运行
# 设置你想要读取文件名的文件夹路径
folder_path = r'E:\Deeplearning\resnet_rpn_roi\Faster_RCNN\VOCdevkit_yuce\VOC2007_vs_yolov8\JPEGImages'

# 设置新文本文件的路径
output_file_path = r'E:\Deeplearning\resnet_rpn_roi\Faster_RCNN\VOCdevkit_yuce\VOC2007_vs_yolov8\ImageSets\Main\test.txt'

# 获取文件夹中所有文件和文件夹的名字
entries = os.listdir(folder_path)

# 打开新文本文件进行写入
with open(output_file_path, 'w', encoding='utf-8') as output_file:
    # 遍历所有条目
    for entry in entries:
        if os.path.isfile(os.path.join(folder_path, entry)):
            # 获取不包含扩展名的文件名
            filename_without_extension = os.path.splitext(entry)[0]
            # 写入文件名到文本文件，每个文件名占一行
            output_file.write(filename_without_extension + '\n')

    print(f"不含扩展名的文件名已写入到 {output_file_path}")