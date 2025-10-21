import hydra
import copy
import torch
from omegaconf import OmegaConf
from torchvision import datasets, transforms

from tqdm import tqdm
from utils_metrics import getall, flatten
from utils_mean_cfm import get_full_velocity_field

from torchcfm.conditional_flow_matching import pad_t_like_x
from torchcfm.conditional_flow_matching import *
from torchcfm.conditional_flow_matching import ConditionalFlowMatcher
from torchcfm.models.unet import UNetModel

from utils_cifar10 import ema, infiniteloop, model_mul
from utils_mnist import DDPMModel

import mlflow
from mlflow.models import infer_signature
print("Training about to start")
mlflow.set_experiment("mnist")
mlflow.start_run()
run = mlflow.active_run()
run_id = run.info.run_id
print("Training started")
num_workers = 2


@hydra.main(
    version_base=None, config_path="conf", config_name="config_mnist")
def train(cfg):
    num_channels, num_res_blocks = getall(
        cfg.net, 'num_channels, num_res_blocks')
    batch_size, lr, warmup, ema_decay, ema_start, grad_clip = getall(
        cfg.optimizer, 'batch_size, lr, warmup, ema_decay, ema_start, grad_clip')
    expected_ucond, n_samples_mean, batch_size_mean, sigmamin, model_name, rescaled, tmin, tmax = getall(
        cfg.loss,
        'expected_ucond, n_samples_mean, batch_size_mean, sigmamin, model_name, rescaled, tmin, tmax')
    n_epochs, dump_models = getall(cfg.trainer, 'n_epochs, dump_models')

    _, _, dataset = getall(
        cfg.data, "n_subsample, random_horizontal_flip, dataset")
    OmegaConf.set_struct(cfg, False)
    cfg["run_id"] = run_id
    OmegaConf.set_struct(cfg, True)
    mlflow.log_params(flatten(cfg, separator='__'))

    torch.manual_seed(0)  # TODO better seeding
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])

    if dataset == 'mnist':
        train_data = datasets.MNIST(
            './data', train=True, download=True, transform=transform)
    elif dataset == 'fmnist':
        train_data = datasets.FashionMNIST(
            './data', train=True, download=True, transform=transform)

    # train_data = datasets.MNIST(
    #     "./data",
    #     train=True,
    #     download=True,
    #     transform=,
    # )

    train_loader = torch.utils.data.DataLoader(
        train_data, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=2,
    )

    if expected_ucond:
        dataloader_prime = torch.utils.data.DataLoader(
            train_data,
            batch_size=n_samples_mean,
            sampler=None,
            # shuffle=False,
            shuffle=True,
            num_workers=2,
            drop_last=True,
        )

        datalooper_prime = infiniteloop(dataloader_prime)

    model = UNetModel(
            dim=(1, 28, 28), num_channels=num_channels,
            num_res_blocks=1).to(device)
    ema_model = copy.deepcopy(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    global_step = 0
    # FM = ConditionalFlowMatcher(sigma=0.)
    for epoch in range(n_epochs + 1):
        for i, data in tqdm(enumerate(train_loader)):
            optimizer.zero_grad()
            x1 = data[0].to(device)
            x0 = torch.randn_like(x1)
            # t, xt, ut = FM.sample_location_and_conditional_flow(x0, x1)
            t = torch.rand(x0.shape[0]).type_as(x0)[:, None]
            t_ = pad_t_like_x(t, x0)
            xt = (1 - t_) * x0 + t_ * x1

            if expected_ucond and model_name == "icfm":
                # TODO larger batchsize for x1_prime
                x1prime = next(datalooper_prime).to(device)
                x1prime = torch.cat([x1, x1prime])
                ut = get_full_velocity_field(
                    t, xt, x1prime, sigmamin=sigmamin,
                    batch_size_mean=batch_size_mean, flatten=True)
            elif (not expected_ucond) and model_name == "icfm":
                ut = x1 - x0
            else:
                raise ValueError(f"The combination expected ucond {expected_ucond} and model name {model_name} is not implemented")
            # ut = x1 - x0

            vt = model(t, xt)
            loss = torch.mean((vt - ut) ** 2)
            loss.backward()
            optimizer.step()
            global_step += 1
            ema(model, ema_model, ema_decay)

            if global_step % 100 == 0:
                mlflow.log_metric("Training Loss", loss, step=global_step)
                with torch.no_grad():
                    utot = get_full_velocity_field(t, xt, x1, flatten=True)
                    vmloss = torch.mean((vt - utot) ** 2)
                mlflow.log_metric(
                    "Velocity Matching Loss", vmloss, step=global_step)

        print(f"Loss:{loss}")

        # if (epoch != 0) and epoch % 100 == 0:
        if (epoch <= 10) or ((epoch % 10 == 0) and epoch <= 100) or (epoch % 100 == 0):
            signature = infer_signature(
                x0.cpu().numpy(), model(t, x0).detach().cpu().numpy())
            mlflow.pytorch.log_model(
                ema_model, artifact_path=f'model_ema_{epoch}',
                signature=signature)

            mlflow.pytorch.log_model(
                model, artifact_path=f'model_{epoch}',
                signature=signature)


if __name__ == "__main__":
    train()


# # The results seem very different between dopri5 and Euler
# node = NeuralODE(
#         model, solver="dopri5", sensitivity="adjoint", atol=1e-4, rtol=1e-4)
# with torch.no_grad():
#     traj = node.trajectory(
#         torch.randn(100, 1, 28, 28, device=device),
#         t_span=torch.linspace(0, 1, 2, device=device),
#     )
# grid = make_grid(
#     traj[-1, :100].view([-1, 1, 28, 28]).clip(-1, 1), value_range=(-1, 1),
#     padding=0, nrow=10
# )
# img = ToPILImage()(grid)
# img.save(f"results_mnist/mnist_{n_epochs}_epochs.pdf")
