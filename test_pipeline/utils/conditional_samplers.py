import torch
from src.models.conditional_wgan_gp import Generator
from src.models.conditional_diffusion import UNet

@torch.no_grad()
def sample_conditional_diffusion(target_labels, model, schedule, real_x0, real_y, class_mapping=None, device="cuda"):
    model.eval()
    if class_mapping is not None and isinstance(target_labels[0], str):
        try:
            numeric_labels = [class_mapping[name] for name in target_labels]
        except KeyError as e:
            raise ValueError(f"Label {e} not found in the provided class_mapping!")
    else:
        numeric_labels = target_labels

    num_samples = len(numeric_labels)
    y = torch.tensor(numeric_labels, dtype=torch.long, device=device)
    real_y = real_y.to(device)
    x0_list = []
    for current_target_label in y:
        valid_indices = (real_y == current_target_label).nonzero(as_tuple=True)[0]
        if len(valid_indices) == 0:
            raise ValueError(f"No real samples found for label {current_target_label}")
        random_idx = valid_indices[torch.randint(0, len(valid_indices), (1,))]
        x0_list.append(real_x0[random_idx])

    x0 = torch.cat(x0_list,dim=0)
    if x0.dim() == 2:
        x0 = x0.unsqueeze(1)

    T_half = schedule.T // 2

    t_half = torch.full((num_samples,), T_half - 1, device=device, dtype=torch.long)
    x, _ = schedule.q_sample(x0, t_half)

    for t in reversed(range(T_half)):
        t_tensor = torch.full((num_samples,), t, device=device, dtype=torch.long)
        
        eps = model(x, t_tensor, y)  

        alpha_t = schedule.alphas[t]
        alpha_bar_t = schedule.alpha_bars[t]
        beta_t = schedule.betas[t]

        z = torch.randn_like(x) if t > 0 else 0.0

        x = (1.0 / alpha_t.sqrt()) * (
            x - ((1.0 - alpha_t) / (1.0 - alpha_bar_t).sqrt()) * eps
        ) + beta_t.sqrt() * z 

    return x.squeeze(1)

def sample_conditional_wgan_gp(target_labels, G, z_dim, class_mapping=None, device="cuda"):
    if class_mapping is not None and isinstance(target_labels[0], str):
        try:
            numeric_labels = [class_mapping[name] for name in target_labels]
        except KeyError as e:
            raise ValueError(f"Label {e} not found in the provided class_mapping!")
    else:
        numeric_labels = target_labels

    G.eval()


    num_samples = len(numeric_labels)
    noise = torch.randn(num_samples, z_dim, device=device)

    fake_labels = torch.tensor(numeric_labels, dtype=torch.long, device=device)

    with torch.no_grad():
        fake_embeddings = G(noise, fake_labels).cpu().numpy()

    return fake_embeddings
