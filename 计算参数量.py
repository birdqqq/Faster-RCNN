import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

def load_model_from_checkpoint(checkpoint_path, num_classes):
    """
    加载 Faster R-CNN 模型并从检查点文件中恢复权重。
    """
    # 加载预训练的 Faster R-CNN 模型
    model = fasterrcnn_resnet50_fpn(weights=None)

    # 替换分类器以匹配目标类别数量
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    # 加载检查点文件中的权重
    checkpoint = torch.load(checkpoint_path)
    # model.load_state_dict(checkpoint['state_dict'])
    return model

def count_parameters(model):
    """
    计算模型的总参数量和可训练参数量。
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

# 示例：加载模型并计算参数量
checkpoint_path = r"E:\Deeplearning\resnet_rpn_roi\Faster_RCNN\logs\12非对称+2通道（杂噪背景）\best_epoch_weights.pth"
num_classes = 1  # 示例类别数量

# 加载模型
model = load_model_from_checkpoint(checkpoint_path, num_classes)


checkpoint = torch.load(checkpoint_path)
print("Checkpoint keys:", checkpoint.keys())

# 计算参数量
total_params, trainable_params = count_parameters(model)
print(f"Total parameters: {total_params}")
print(f"Trainable parameters: {trainable_params}")