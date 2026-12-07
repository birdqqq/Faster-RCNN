# #根据单张图片的xml文件，在图片上标注出目标
# import xml.etree.ElementTree as ET
# import os, cv2
#
# xml_file = 'E:\\Deeplearning\\resnet_rpn_roi\\faster-rcnn-pytorch-master\\VOCdevkit_1\\VOC2007\\Annotations\\SC_image_1_1.xml'
# tree = ET.parse(xml_file)
# root = tree.getroot()
# imgfile = 'E:\\Deeplearning\\resnet_rpn_roi\\faster-rcnn-pytorch-master\\VOCdevkit_1\\VOC2007\\JPEGImages\\SC_image_1_1.jpg'
# im = cv2.imread(imgfile)
# for object in root.findall('object'):
#     object_name = object.find('name').text
#     Xmin = int(object.find('bndbox').find('xmin').text)
#     Ymin = int(object.find('bndbox').find('ymin').text)
#     Xmax = int(object.find('bndbox').find('xmax').text)
#     Ymax = int(object.find('bndbox').find('ymax').text)
#     color = (4, 250, 7)
#     cv2.rectangle(im, (Xmin, Ymin), (Xmax, Ymax), color, 2)
#     font = cv2.FONT_HERSHEY_SIMPLEX
#     cv2.putText(im, object_name, (Xmin, Ymin - 7), font, 0.5, (6, 230, 230), 2)
#     cv2.imshow('01', im)
# cv2.imwrite('E:\\Deeplearning\\resnet_rpn_roi\\faster-rcnn-pytorch-master\\VOCdevkit_1\\VOC2007\\SC_image_1_1.jpg', im)

# 根据文件夹中所有图片的xml文件，在图片上标注出目标，并保存到新文件夹
import xml.etree.ElementTree as ET
import os
import cv2

# 指定XML文件夹、图片文件夹和输出文件夹的路径
xml_folder = r'E:\Deeplearning\resnet_rpn_roi\Faster_RCNN\VOCdevkit_yuce\VOC2007\Annotations(good)'
img_folder = r'E:\Deeplearning\resnet_rpn_roi\Faster_RCNN\VOCdevkit_yuce\VOC2007\JPEGImages(good)'
output_folder = r'E:\Deeplearning\resnet_rpn_roi\Faster_RCNN\VOCdevkit_yuce\VOC2007\yanzheng'

# 如果输出文件夹不存在，则创建它
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# 获取文件夹中所有xml文件的列表
xml_files = [os.path.join(xml_folder, f) for f in os.listdir(xml_folder) if f.endswith('.xml')]

for xml_file in xml_files:
    tree = ET.parse(xml_file)
    root = tree.getroot()
    # 构建对应的图片文件路径
    img_file = os.path.join(img_folder, os.path.basename(xml_file).replace('.xml', '.jpg'))
    im = cv2.imread(img_file)
    # 检查图像是否成功加载
    if im is None:
        print(f'Error: Unable to load image at {img_file}. Skipping...')
        continue

    for object in root.findall('object'):
        # 获取边界框坐标
        Ymin = int(object.find('bndbox').find('xmin').text)
        Xmin = int(object.find('bndbox').find('ymin').text)
        Ymax = int(object.find('bndbox').find('xmax').text)
        Xmax = int(object.find('bndbox').find('ymax').text)
        # 绘制边界框
        color = (4, 250, 7)  # 边界框颜色
        cv2.rectangle(im, (Ymin, Xmin), (Ymax, Xmax), color, 2)

    # 构建输出图片的文件路径
    output_img_file = os.path.join(output_folder, os.path.basename(img_file))
    # 保存标注后的图片到输出文件夹
    cv2.imwrite(output_img_file, im)