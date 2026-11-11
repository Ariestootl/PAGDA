import torch
import torch.nn as nn


class Block(nn.Module):

    expansion: int = 2

    def __init__(self, 
                 input, 
                 output, 
                 identity_downsample=None,
                 stride=(1,1), 
                 dropout: float = 0.1):
        super(Block, self).__init__()
        self.conv1 = nn.Conv2d(input, output, kernel_size=(3,3), stride=(1,1), padding=(1,1))
        self.bn1 = nn.BatchNorm2d(output)
        self.conv2 = nn.Conv2d(output,output*self.expansion, kernel_size=(3,3), stride=stride, padding=(1,1))
        self.bn2 = nn.BatchNorm2d(output*self.expansion)
        self.act = torch.nn.ReLU()
        self.identity_downsample = identity_downsample
        self.dropout = torch.nn.Dropout(p=dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.dropout(x)
        
        if self.identity_downsample is not None:
            identity = self.identity_downsample(identity)
            
        x = x + identity
        x = self.act(x)
        return x
    
class ResNet(nn.Module):
    def __init__(self, block: Block, layers, input_shape, output_shape):
        super(ResNet, self).__init__()
        self.input = 16
        self.conv1 = nn.Conv2d(input_shape, 16, kernel_size=(3,3), stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.act = torch.nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=(2,2), stride=1, padding=1)

        self.layer1 = self.create_layers(block, layers[0], output=16, stride=1)
        self.layer2 = self.create_layers(block, layers[1], output=32, stride=2)
        self.layer3 = self.create_layers(block, layers[2], output=64, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential( 
            nn.Flatten(start_dim=1),
            nn.Linear(64 * block.expansion, output_shape)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = self.fc(x)
        return x

    def create_layers(self, block, num_residual_blocks, output, stride):
        identity_downsample = None
        layers = []

        if stride != 1 or self.input != output * block.expansion:
            identity_downsample = nn.Sequential(
                nn.Conv2d(self.input, output * block.expansion, kernel_size=(1,1), stride=stride),
                nn.BatchNorm2d(output * block.expansion)
            )

        layers.append(block(self.input, output, identity_downsample, stride))
        self.input = output * block.expansion

        for _ in range(num_residual_blocks - 1):
            layers.append(block(self.input, output))
        
        return nn.Sequential(*layers)