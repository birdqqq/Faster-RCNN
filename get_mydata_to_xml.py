import csv
import os
import xml.etree.ElementTree as ET


# 指定文件夹路径 （数据库内容 ：-20dB到20dB所有 有目标的训练图以及对应的坐标文件）
# folder_path1 = 'E:\\Deeplearning\\resnet_rpn_roi\\faster-rcnn-pytorch-master\\VOCdevkit\\my_dataset\\图库'  # 图库路径
folder_path2 = r'E:\Deeplearning\resnet_rpn_roi\Faster_RCNN\VOCdevkit_yuce\VOC2007_vs_yolov8\coordinate'  # 坐标路径


# 获取文件夹中所有文件的列表
#获取图库文件列表
# files1 = [os.path.join(folder_path1, file) for file in os.listdir(folder_path1) if os.path.isfile(os.path.join(folder_path1, file))]

#获取坐标文件列表
files2 = [os.path.join(folder_path2, file) for file in os.listdir(folder_path2) if os.path.isfile(os.path.join(folder_path2, file))]
#指定xml文件保存路径
files3 = r'E:\Deeplearning\resnet_rpn_roi\Faster_RCNN\VOCdevkit_yuce\VOC2007_vs_yolov8\Annotations'

#创建读取csv文件行数的函数
def count_rows(csv_file_path):
    reader = csv.reader(csv_file_path)
    return sum(1 for row in reader)

# 确保目录存在
if not os.path.exists(os.path.dirname(files3)):
    os.makedirs(os.path.dirname(files3))

# 遍历图片文件列表
for file_path in files2: # 遍历坐标文件件的所有文件编写xml文件

    #获取每个图文件名(文件名+扩展名)  // 因为图库与坐标文件的名字相同，从坐标文件夹中中读取即可
    file_name, extension_co = os.path.splitext(os.path.basename(file_path))

    #-----------------------
    #开始编辑xml文件内容
    #-----------------------
    # 创建根元素
    annotation = ET.Element("annotation")
    # 添加folder元素
    folder = ET.SubElement(annotation, "folder")
    folder.text = "VOC2007"
    # 添加filename元素
    filename = ET.SubElement(annotation, "filename")
    extension_img = ".jpg"  #因为图的是坐标文件夹，所以扩展名要更改为.jpg
    filename.text = file_name + extension_img
    # 创建source元素并添加子元素
    source = ET.SubElement(annotation, "source")
    database = ET.SubElement(source, "database")
    database.text = "The VOC2007 Database"
    annotation_source = ET.SubElement(source, "annotation")
    annotation_source.text = "PASCAL VOC2007"
    image = ET.SubElement(source, "image")
    image.text = "flickr"
    flickrid = ET.SubElement(source, "flickrid")
    flickrid.text = "341012865"
    # 创建owner元素并添加子元素
    owner = ET.SubElement(annotation, "owner")
    flickrid_owner = ET.SubElement(owner, "flickrid")
    flickrid_owner.text = "Fried Camels"
    name = ET.SubElement(owner, "name")
    name.text = "Jinky the Fruit Bat"
    # 创建size元素并添加子元素
    size = ET.SubElement(annotation, "size")
    width = ET.SubElement(size, "width")
    width.text = "500"
    height = ET.SubElement(size, "height")
    height.text = "512"
    depth = ET.SubElement(size, "depth")
    depth.text = "3"
    # 添加segmented元素
    segmented = ET.SubElement(annotation, "segmented")
    segmented.text = "0"

    #----
    #根据坐标文件的行数（目标个数）创建<ogject>目录的个数
    #----
     # 初始化两个列表来存储x和y的值
    co_list = [[], []]
    with open(file_path, 'r', newline='', encoding='utf-8') as csvfile:
        reader = csv.reader(csvfile)
        #
        # 计算CSV文件的行数
        row_count = count_rows(csvfile)
        # 循环遍历CSV文件中的每一行
        # print(row_count)
    with open(file_path, 'r', newline='', encoding='utf-8') as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            co_list.append(row);
        co_list = co_list[2:]
#             print(co_list)
        # a,b = co_list[0]
        # print(1)

    for i in range(0, row_count): # 创建对应数量的<object>
        # 创建第i个object元素并添加子元素
        object = ET.SubElement(annotation, "object")
        name = ET.SubElement(object, "name")
        name.text = "target"
        pose_dog = ET.SubElement(object, "pose")
        pose_dog.text = "Left"  #姿势（承自原数据集特点）
        truncated = ET.SubElement(object, "truncated")
        truncated.text = "1"   #截断与否 1--截断
        difficult = ET.SubElement(object, "difficult")
        difficult.text = "0"   #难易程度 0--易
        #---
        #读取第i行数据(第i个目标位置)并计算对应的 xmin ymin（标签框左上角坐标） xmax ymax（标签框右下角坐标）
        x_target, y_target = co_list[i] # 目标大小6*10 框大小预设为15*15 // 中心占1格，左右各7格
        x_target = int(x_target)
        y_target = int(y_target)
        xmin1 = x_target - 7
        ymin1 = y_target - 7
        xmax1 = x_target + 7
        ymax1 = y_target + 7
        #---
        bndbox = ET.SubElement(object, "bndbox")
        xmin = ET.SubElement(bndbox, "xmin")
        xmin.text = str(xmin1)
        ymin = ET.SubElement(bndbox, "ymin")
        ymin.text = str(ymin1)
        xmax = ET.SubElement(bndbox, "xmax")
        xmax.text = str(xmax1)
        ymax = ET.SubElement(bndbox, "ymax")
        ymax.text = str(ymax1)
    # 创建ElementTree对象
    tree = ET.ElementTree(annotation)

    # 完整的XML文件名和路径
    extension_xml = ".xml"
    final_name = file_name + extension_xml
    final_path = os.path.join(files3, final_name)

    # 写入文件
    tree.write(final_path, encoding='utf-8', xml_declaration=True)

    print(f"XML file has been written to {final_path}")