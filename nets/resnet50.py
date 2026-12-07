# 主干特征提取网路（backbone）

import math

import torch
import torch.nn as nn
from torch.hub import load_state_dict_from_url
from torch.nn import init
#-----------------------------------------------------------------------------------------------------------------------
#常规瓶颈模块
class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)

        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out
# -----------------------------------------------------------------------------------------------------------------------

#-----------------------------------------------------------------------------------------------------------------------
#膨胀瓶颈
class Bottleneck_Dilated (nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck_Dilated, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)

        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False, dilation=2)
        self.bn2 = nn.BatchNorm2d(planes)

        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        # print("after bn1 out.shape")
        # print(out.shape)
        out = self.relu(out)
        out1 = out

        out = self.conv2(out)
        # 调整输出的形状
        out = nn.functional.adaptive_avg_pool2d(out, (out1.shape[2], out1.shape[3]))
        out = self.bn2(out)
        # print("after bn2 out.shape")
        # print(out.shape)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out
#-----------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------
# 非对称瓶颈结构
class Bottleneck_Asymmetric(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck_Asymmetric, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)

        self.conv21 = nn.Conv2d(planes, planes, kernel_size=(3,1), stride=1, padding=1, bias=False)
        self.bn21 = nn.BatchNorm2d(planes)
        self.conv22 = nn.Conv2d(planes, planes, kernel_size=(1,3), stride=1, padding=1, bias=False)
        self.bn22 = nn.BatchNorm2d(planes)

        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        # print("after bn1 out.shape")
        # print(out.shape)
        out = self.relu(out)
        out1 = out

        out = self.conv21(out)
        # 调整输出的形状
        out = nn.functional.adaptive_avg_pool2d(out, (out1.shape[2], out1.shape[3]))
        out = self.bn21(out)

        out = self.conv22(out)
        # 调整输出的形状
        out = nn.functional.adaptive_avg_pool2d(out, (out1.shape[2], out1.shape[3]))
        out = self.bn22(out)
        # print("after bn2 out.shape")
        # print(out.shape)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out
#-----------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------------------------------------------------------
#***********************************************************************************************************************
#   注意力机制
#-----------------------------------------------------------------------------------------------------------------------
#三合一注意力机制（加权法）
class ParallelAttentionModule(nn.Module):
    def __init__(self):
        super(ParallelAttentionModule, self).__init__()

        # 各种注意力模块
        self.spatial_attention = SpatialAttention()  # 空间注意力模块
        self.eca_attention = ECAAttention()  # ECA通道注意力模块
        self.se_attention = SELazyAttention()  # SE通道注意力模块，延迟获取通道数
        self.channel_attention = ChannelLazyAttentionModule()  # 通道注意力模块，延迟获取通道数

        # 可学习权重参数
        self.alpha = nn.Parameter(torch.ones(1))  # 控制空间注意力
        self.beta = nn.Parameter(torch.ones(1))  # 控制ECA注意力
        self.gamma = nn.Parameter(torch.ones(1))  # 控制SE注意力

    def forward(self, x):
        # 各个注意力模块的输出
        out_spatial = self.spatial_attention(x)
        out_eca = self.eca_attention(x)
        out_se = self.se_attention(x)

        # 权重归一化，避免各分支权重的无限增大或缩小
        weights_sum = self.alpha + self.beta + self.gamma
        alpha = self.alpha / weights_sum
        beta = self.beta / weights_sum
        gamma = self.gamma / weights_sum

        # 加权融合
        out = alpha * out_spatial + beta * out_eca + gamma * out_se

        # 通道注意力模块
        out = self.channel_attention(out)

        return out


class SELazyAttention(nn.Module):
    def __init__(self, reduction=16):
        super(SELazyAttention, self).__init__()
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.LazyLinear(out_features=None, bias=False)  # 延迟初始化
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.LazyLinear(out_features=None, bias=False)  # 延迟初始化
        self.sigmoid = nn.Sigmoid()
        self.reduction = reduction

    def forward(self, x):
        in_channels = x.size(1)
        # 初始化通道压缩和扩展的全连接层
        if self.fc1.weight is None:
            self.fc1 = nn.Linear(in_channels, in_channels // self.reduction, bias=False)
            self.fc2 = nn.Linear(in_channels // self.reduction, in_channels, bias=False)

        y = self.global_avg_pool(x).view(x.size(0), -1)
        y = self.fc1(y)
        y = self.relu(y)
        y = self.fc2(y)
        y = self.sigmoid(y).view(x.size(0), x.size(1), 1, 1)
        return x * y.expand_as(x)


class ChannelLazyAttentionModule(nn.Module):
    def __init__(self):
        super(ChannelLazyAttentionModule, self).__init__()
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.LazyLinear(out_features=None, bias=False)  # 延迟初始化
        self.fc2 = nn.LazyLinear(out_features=None, bias=False)  # 延迟初始化
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        in_channels = x.size(1)

        # 初始化通道压缩和扩展的全连接层
        if self.fc1.weight is None:
            self.fc1 = nn.Linear(in_channels, in_channels // 16, bias=False)
            self.fc2 = nn.Linear(in_channels // 16, in_channels, bias=False)

        y = self.global_avg_pool(x).view(x.size(0), -1)
        y = self.fc1(y)
        y = nn.ReLU(inplace=True)(y)
        y = self.fc2(y)
        y = self.sigmoid(y).view(x.size(0), x.size(1), 1, 1)
        return x * y.expand_as(x)

# 空间注意力机制（可优化）
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size % 2 == 1, "Kernel size must be odd."
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 计算最大值和平均值特征图
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        # 通过卷积层
        x = torch.cat([max_out, avg_out], dim=1)
        x = self.conv1(x)
        # 通过 Sigmoid 激活函数
        attention = self.sigmoid(x)
        # 将注意力图应用于输入特征图
        return x * attention.expand_as(x)

#通道注意力机制（可优化）
class ECAAttention(nn.Module):

    def __init__(self, kernel_size=3):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2)
        self.sigmoid = nn.Sigmoid()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, x):
        y = self.gap(x)  # 在空间方向执行全局平均池化: (B,C,H,W)-->(B,C,1,1)
        y = y.squeeze(-1).permute(0, 2, 1)  # 将通道描述符去掉一维,便于在通道上执行卷积操作:(B,C,1,1)-->(B,C,1)-->(B,1,C)
        y = self.conv(y)  # 在通道维度上执行1D卷积操作,建模局部通道之间的相关性: (B,1,C)-->(B,1,C)
        y = self.sigmoid(y)  # 生成权重表示: (B,1,C)
        y = y.permute(0, 2, 1).unsqueeze(-1)  # 重塑shape: (B,1,C)-->(B,C,1)-->(B,C,1,1)
        return x * y.expand_as(x)  # 权重对输入的通道进行重新加权: (B,C,H,W) * (B,C,1,1) = (B,C,H,W)
#通道注意力机制（优化后）
class AdaptiveChannelAttention(nn.Module):
    def __init__(self, reduction=16, multi_scale=True):
        """
        自适应通道注意力模块
        Args:
            reduction (int): 通道压缩比例，默认为16
            multi_scale (bool): 是否启用多尺度特征聚合，默认为True
        """
        super(AdaptiveChannelAttention, self).__init__()

        self.reduction = reduction
        self.multi_scale = multi_scale

        # 全局平均池化和最大池化，用于多尺度特征提取
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.global_max_pool = nn.AdaptiveMaxPool2d(1)

        # 激活函数
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

        # 由于通道数是动态获取的，因此先将卷积层定义为 None，后面再赋值
        self.fc1 = None
        self.fc2 = None
        self.conv3x3 = None
        self.conv5x5 = None

    def forward(self, x):
        in_channels = x.size(1)  # 获取输入特征图的通道数

        # 如果卷积层未初始化，则按通道数动态初始化
        if self.fc1 is None:
            # 定义全连接层，动态调整通道数
            self.fc1 = nn.Conv2d(in_channels, in_channels // self.reduction, kernel_size=1, bias=True)
            self.fc2 = nn.Conv2d(in_channels // self.reduction, in_channels, kernel_size=1, bias=True)

            # 如果多尺度特征提取被启用，定义3x3和5x5卷积
            if self.multi_scale:
                self.conv3x3 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels,
                                         bias=False)
                self.conv5x5 = nn.Conv2d(in_channels, in_channels, kernel_size=5, padding=2, groups=in_channels,
                                         bias=False)

        # 使用全局平均池化和最大池化来提取不同特征
        avg_out = self.global_avg_pool(x)
        max_out = self.global_max_pool(x)

        # 融合池化特征并通过全连接层实现通道压缩和扩展
        out = self.fc1(avg_out + max_out)
        out = self.relu(out)
        out = self.fc2(out)

        # 多尺度特征处理：3x3 和 5x5卷积（可选）
        if self.multi_scale:
            conv3_out = self.conv3x3(x)
            conv5_out = self.conv5x5(x)
            multi_scale_features = conv3_out + conv5_out
            out += multi_scale_features  # 多尺度特征与通道注意力融合

        # 生成注意力权重并与原特征图逐通道相乘
        attention = self.sigmoid(out)
        return x * attention

class SEAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(SEAttention, self).__init__()
        # Squeeze: 全局平均池化
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # Excitation: 使用全连接层来实现通道间的注意力
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 全局平均池化（batch_size, in_channels, 1, 1）
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        # 通道注意力权重计算
        y = self.fc(y).view(b, c, 1, 1)
        # 对输入特征加权
        return x * y.expand_as(x)

#   CBMA   （通道注意力+空间注意力）
class ChannelAttentionModule(nn.Module):#通道注意力
    def __init__(self, channel, ratio=16):
        super(ChannelAttentionModule, self).__init__()
        # 使用自适应池化缩减map的大小，保持通道不变
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.shared_MLP = nn.Sequential(
            nn.Conv2d(channel, channel // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channel // ratio, channel, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avgout = self.shared_MLP(self.avg_pool(x))
        maxout = self.shared_MLP(self.max_pool(x))
        return self.sigmoid(avgout + maxout)


class SpatialAttentionModule(nn.Module):#空间注意力
    def __init__(self):
        super(SpatialAttentionModule, self).__init__()
        self.conv2d = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=7, stride=1, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # map尺寸不变，缩减通道
        avgout = torch.mean(x, dim=1, keepdim=True)
        maxout, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avgout, maxout], dim=1)
        out = self.sigmoid(self.conv2d(out))
        return out


class CBAM(nn.Module):
    def __init__(self, channel):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttentionModule(channel)
        self.spatial_attention = SpatialAttentionModule()

    def forward(self, x):
        out = self.channel_attention(x) * x
        out = self.spatial_attention(out) * out
        return out
#----------------------------------------------------------------------------------------------------------------------
#**********************************************************************************************************************
#----------------------------------------------------------------------------------------------------------------------

class ResNet(nn.Module):
    def __init__(self, block,
                 layers,SpatialAttention_mode,
                 ECAAttention_mode,
                 ParallelAttentionModule_mode,
                 num_classes=2):# 原num_classes=1000
        #-----------------------------------#
        #   假设输入进来的图片是600,600,3
        #-----------------------------------#
        self.inplanes = 64
        #调整空间注意力
        self.SpatialAttention_mode = SpatialAttention_mode
        self.ECAAttention_mode = ECAAttention_mode
        self.ParallelAttentionModule_mode = ParallelAttentionModule_mode
        super(ResNet, self).__init__()

        # 600,600,3 -> 300,300,64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        #加入注意力机制
        self.SpatialAttention = SpatialAttention()#空间注意力
        self.ECAAttention = ECAAttention()#通道注意力
        self.ParallelAttentionModule = ParallelAttentionModule() #加在layer2之后 通道数为128
        self.AdaptiveChannelAttention = AdaptiveChannelAttention()
        # self.SEAttention = SEAttention()#
        self.CBAM = CBAM(64)#通道数取决于CBAM加的位置，等于上一层输出的通道数   （当CBAM加在conv1后面 通道数为64）

        # 300,300,64 -> 150,150,64
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=0, ceil_mode=True)

        # 150,150,64 -> 150,150,256
        self.layer1 = self._make_layer(block[2], 64, layers[0])
        # 150,150,256 -> 75,75,512
        self.layer2 = self._make_layer(block[2], 128, layers[1], stride=2)
        # 75,75,512 -> 38,38,1024 到这里可以获得一个38,38,1024的共享特征层
        self.layer3 = self._make_layer(block[0], 256, layers[2], stride=2)
        # self.layer4被用在classifier模型中
        self.layer4 = self._make_layer(block[0], 512, layers[3], stride=2)
        
        self.avgpool = nn.AvgPool2d(7)
        self.fc = nn.Linear(512 * block[0].expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        #-------------------------------------------------------------------#
        #   当模型需要进行高和宽的压缩的时候，就需要用到残差边的downsample
        #-------------------------------------------------------------------#
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)

        #加入空间注意力
        if self.SpatialAttention_mode ==1:
            x = self.SpatialAttention(x)

        x = self.bn1(x)
        x = self.AdaptiveChannelAttention(x)

        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.AdaptiveChannelAttention(x)

        x = self.layer2(x)
        x = self.AdaptiveChannelAttention(x)


        #加入通道注意力
        if self.ECAAttention_mode == 1:
            x = self.ECAAttention(x)

        #加三合一注意力
        if self.ParallelAttentionModule_mode == 1:
            x = self.ParallelAttentionModule(x)



        x = self.layer3(x)
        # layer3之后输出特征图
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

def resnet50(pretrained = False):
    #SpatialAttention_mode, ECAAttention_mode: 代表注意力机制的开关
    model = ResNet([Bottleneck,Bottleneck_Dilated,Bottleneck_Asymmetric], [3, 4, 6, 3],
                   SpatialAttention_mode=1, ECAAttention_mode=1, ParallelAttentionModule_mode=1)
    if pretrained:
        state_dict = load_state_dict_from_url("https://download.pytorch.org/models/resnet50-19c8e357.pth", model_dir="./model_data")
        model.load_state_dict(state_dict)
    #----------------------------------------------------------------------------#
    #   获取特征提取部分，从conv1到model.layer3，最终获得一个38,38,1024的特征层
    #----------------------------------------------------------------------------#
    features    = list([model.conv1, model.bn1, model.relu, model.maxpool, model.layer1, model.layer2, model.layer3])
    #----------------------------------------------------------------------------#
    #   获取分类部分，从model.layer4到model.avgpool
    #----------------------------------------------------------------------------#
    classifier  = list([model.layer4, model.avgpool])
    
    features    = nn.Sequential(*features)
    classifier  = nn.Sequential(*classifier)
    return features, classifier

#验证网络是否搭建正确
def main():
    # 创建模型实例
    model = resnet50(pretrained=False)  # 如果你想使用预训练的权重，可以设置为True
    print(model)
    # 创建一个随机数据作为输入
    dummy_input = torch.randn(1, 3, 600, 600)

    # 将模型和数据传递到GPU，如果可用
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model[0].to(device)  # 特征提取部分
    model[1].to(device)  # 分类部分
    dummy_input = dummy_input.to(device)

    # 前向传播
    with torch.no_grad():
        features = model[0](dummy_input)
        outputs = model[1](features)

    # 打印输出

    print("Features Shape: ", features.shape)
    print("Outputs Shape: ", outputs.shape)

if __name__ == "__main__":
    main()

