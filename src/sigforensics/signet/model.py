"""SigNet feature extractor, compatible with the official sigver weights.

The module names match ``luizgh/sigver`` so ``load_state_dict`` accepts the
published SigNet and SigNet-F checkpoints. SigNet-F uses this same network;
only the training loss differs (a forgery term with lambda 0.95 in the
released checkpoint). Both return a 2048-d vector from the second fully
connected block, which is FC7 in Hafemann, Sabourin, and Oliveira (2017).

The architecture description is a derivative of the BSD-3-Clause implementation
by Luiz G. Hafemann (https://github.com/luizgh/sigver). The licence text below
is retained for that reason. This file is the feature extractor only. It does
not train a forgery model and it does not synthesize strokes.

BSD 3-Clause License

Copyright (c) 2019, Luiz Gustavo Hafemann
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

from __future__ import annotations

from collections import OrderedDict

from torch import nn

from sigforensics.signet.constants import FEATURE_DIM, INPUT_HEIGHT, INPUT_WIDTH


def _conv_bn_relu(in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, pad: int = 0) -> nn.Sequential:
    return nn.Sequential(OrderedDict([
        ("conv", nn.Conv2d(in_channels, out_channels, kernel_size, stride, pad, bias=False)),
        ("bn", nn.BatchNorm2d(out_channels)),
        ("relu", nn.ReLU()),
    ]))


def _linear_bn_relu(in_features: int, out_features: int) -> nn.Sequential:
    # Bias is applied by the following batch-norm layer.
    return nn.Sequential(OrderedDict([
        ("fc", nn.Linear(in_features, out_features, bias=False)),
        ("bn", nn.BatchNorm1d(out_features)),
        ("relu", nn.ReLU()),
    ]))


class SigNet(nn.Module):
    """Writer-independent signature CNN. Forward returns the 2048-d feature."""

    def __init__(self) -> None:
        super().__init__()
        self.feature_space_size = FEATURE_DIM
        self.conv_layers = nn.Sequential(OrderedDict([
            ("conv1", _conv_bn_relu(1, 96, 11, stride=4)),
            ("maxpool1", nn.MaxPool2d(3, 2)),
            ("conv2", _conv_bn_relu(96, 256, 5, pad=2)),
            ("maxpool2", nn.MaxPool2d(3, 2)),
            ("conv3", _conv_bn_relu(256, 384, 3, pad=1)),
            ("conv4", _conv_bn_relu(384, 384, 3, pad=1)),
            ("conv5", _conv_bn_relu(384, 256, 3, pad=1)),
            ("maxpool3", nn.MaxPool2d(3, 2)),
        ]))
        self.fc_layers = nn.Sequential(OrderedDict([
            ("fc1", _linear_bn_relu(256 * 3 * 5, self.feature_space_size)),
            ("fc2", _linear_bn_relu(self.feature_space_size, self.feature_space_size)),
        ]))

    def forward(self, inputs):
        if inputs.ndim != 4 or inputs.shape[1] != 1 or inputs.shape[2] != INPUT_HEIGHT or inputs.shape[3] != INPUT_WIDTH:
            raise ValueError(
                f"SigNet expects N x 1 x {INPUT_HEIGHT} x {INPUT_WIDTH} in the range 0..1, got {tuple(inputs.shape)}."
            )
        x = self.conv_layers(inputs)
        x = x.view(x.shape[0], 256 * 3 * 5)
        return self.fc_layers(x)
