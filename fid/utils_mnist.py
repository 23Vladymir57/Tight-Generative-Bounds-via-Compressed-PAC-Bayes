"""
DDPM architecture.
Code taken from https://github.com/Jackson-Kang/Pytorch-Conditional-Flow-Matching-Tutorial/blob/main/01_conditional-flow-matching.ipynb
"""

import torch
import torch.nn as nn

import numpy as np
# import matplotlib.pyplot as plt
# from torchvision.utils import save_image, make_grid

# from tqdm import tqdm
# from torch.optim import Adam


class ConvBlock(nn.Conv2d):
    """
        Conv2D Block
            Args:
                x: (N, C_in, H, W)
            Returns:
                y: (N, C_out, H, W)
    """

    def __init__(self, in_channels, out_channels, kernel_size, activation_fn=None, drop_rate=0.,
                    stride=1, padding='same', dilation=1, groups=1, bias=True, gn=False, gn_groups=8):

        if padding == 'same':
            padding = kernel_size // 2 * dilation

        super(ConvBlock, self).__init__(in_channels, out_channels, kernel_size,
                                            stride=stride, padding=padding, dilation=dilation,
                                            groups=groups, bias=bias)

        self.activation_fn = nn.SiLU() if activation_fn else None
        self.group_norm = nn.GroupNorm(gn_groups, out_channels) if gn else None

    def forward(self, x, time_embedding=None, residual=False):

        if residual:
            # timestep embedding was only applied to residual blocks of U-Net
            x = x + time_embedding
            y = x
            x = super(ConvBlock, self).forward(x)
            y = y + x
        else:
            y = super(ConvBlock, self).forward(x)
        y = self.group_norm(y) if self.group_norm is not None else y
        y = self.activation_fn(y) if self.activation_fn is not None else y

        return y


class DDPMModel(nn.Module):

    def __init__(self, image_resolution, hidden_dims=[256, 256], sigma_min=0.):
        super(DDPMModel, self).__init__()

        _, _, img_C = image_resolution

        self.in_project = ConvBlock(img_C, hidden_dims[0], kernel_size=7)

        self.time_project = nn.Sequential(
                                 ConvBlock(1, hidden_dims[0], kernel_size=1, activation_fn=True),
                                 ConvBlock(hidden_dims[0], hidden_dims[1], kernel_size=1))

        self.convs = nn.ModuleList([ConvBlock(in_channels=hidden_dims[0], out_channels=hidden_dims[0], kernel_size=3)])

        for idx in range(1, len(hidden_dims)):
            self.convs.append(ConvBlock(hidden_dims[idx-1], hidden_dims[idx], kernel_size=3, dilation=3**((idx-1)//2),
                                                    activation_fn=True, gn=True, gn_groups=8))

        self.out_project = ConvBlock(hidden_dims[-1], out_channels=img_C, kernel_size=3)
        self.sigma_min = sigma_min

    def get_velocity(self, x_0, x_1):
        """
            Target velocity (or vector field).
                This vector field generates conditional probabilistic path
                    that maps a sampled noise from Gaussian normal to target data distribution
        """
        return (x_1 - (1-self.sigma_min) * x_0)

    def interpolate(self, x_0, x_1, t):
        """
            Conditional flow, psai_t(x_0) that corresponds to u_t(x | x_1).
                Since we use Optimal Transport conditional VFs,
                    we simply use linear interpolation between noise(x_0) and target sample(x_1).
        """
        return (1 - (1-self.sigma_min) * t) *  x_0 + t * x_1

    def forward(self, t, x):
        """
            Estimate vector field given x_t and time embedding.
        """
        t = t.reshape(t.shape[0], 1, 1, 1)
        time_embedding = self.time_project(t)
        y = self.in_project(x)

        for i in range(len(self.convs)):
            y = self.convs[i](y, time_embedding, residual=True)

        v_t = self.out_project(y)
        return v_t

    @torch.no_grad()
    def sample(self, t_steps, shape, DEVICE):

        """
            move x_0 (located in noise distribution) to x_1 (located in target data distribution)
        """

        B, C, W, H = shape

        x_0 = torch.randn(size=shape, device=DEVICE)
        t_vals = torch.linspace(0, 1, t_steps, device=DEVICE)
        delta = 1.0 / (t_steps - 1)

        x_1_hat = x_0
        for i in range(t_steps - 1):
            t_cur = t_vals[i].view(-1, 1, 1, 1)
            velocity_pred = self(x_1_hat, t_cur)
            x_1_hat = x_1_hat + velocity_pred * delta

        return x_1_hat


if __name__ == "__main__":
    # dataset_path = '~/datasets'

    dataset = "MNIST"
    gpu_id = 0
    cuda = True

    hidden_dim = 256
    n_layers = 8

    lr = 5e-5
    sigma_min = 0

    n_epochs = 200
    train_batch_size = 128

    inference_batch_size = 64

    seed = 1234

    DEVICE = torch.device("cuda:{}".format(gpu_id) if cuda else "cpu")
    img_size = (32, 32, 3)   if dataset == "CIFAR10" else (28, 28, 1) # (width, height, channels)


    hidden_dims = [hidden_dim for _ in range(n_layers)]

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = DDPMModel(
        image_resolution=img_size,
        hidden_dims=hidden_dims, sigma_min=sigma_min).to(DEVICE)
