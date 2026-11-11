import torch
import torch.nn as nn
from typing import Iterable, Callable, Optional, Union, List, Tuple


class VGG(torch.nn.Module):
    def __init__(self,
                 input_shape: int,
                 output_shape: int,
                 #### The following parameters has been chosen to be tailored for the datasets
                 chosen_model_params: List = [16, 16, 'MaxPool', 32, 32, 'MaxPool', 64, 64, 'MaxPool']
                 ):
        super(VGG, self).__init__()
        self.input_shape = input_shape
        self.conv_layers = self.convo_layers(chosen_model_params)

        self.classifier = nn.Sequential(
            torch.nn.Linear(in_features=64*3*3,
                            out_features=256),
            torch.nn.ReLU(),
            nn.Linear(in_features=256,
                      out_features=256),
            torch.nn.ReLU(),
            nn.Linear(in_features=256,
                      out_features=output_shape)
        )
    
    def forward(self, x):
        x = self.conv_layers(x)
        x = x.reshape(x.shape[0], -1)
        x = self.classifier(x)
        return x
    
    def convo_layers(self, arch):
        Mylayers = []

        for k in arch:
            if type(k) == int:
                output_channels = k

                Mylayers += [nn.Conv2d(self.input_shape, output_channels, 
                                     kernel_size=(3,3), stride=(1,1), padding=(1,1)),
                                     torch.nn.ReLU(inplace=True)]
                self.input_shape = k
            elif k == "MaxPool":
                Mylayers += [nn.MaxPool2d(kernel_size=(2,2))]
        return nn.Sequential(*Mylayers)
    