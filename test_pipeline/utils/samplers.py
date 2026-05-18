import torch
import numpy as np

@torch.no_grad()
def sample_diffusion(model, schedule, real_x0, num_samples, device="cuda"):
    model.eval()

    idx = torch.randint(0, real_x0.size(0), (num_samples,), device=device)
    x0 = real_x0[idx].to(device)
    if x0.dim() == 2:
        x0 = x0.unsqueeze(1)

    T_half = schedule.T // 2

    t_half = torch.full((num_samples,), T_half - 1, device=device, dtype=torch.long)
    x, _ = schedule.q_sample(x0, t_half)

    for t in reversed(range(T_half)):
        t_tensor = torch.full((num_samples,), t, device=device, dtype=torch.long)
        eps = model(x, t_tensor)

        alpha_t = schedule.alphas[t]
        alpha_bar_t = schedule.alpha_bars[t]
        beta_t = schedule.betas[t]

        z = torch.randn_like(x) if t > 0 else 0.0

        x = (1.0 / alpha_t.sqrt()) * (
            x - ((1.0 - alpha_t) / (1.0 - alpha_bar_t).sqrt()) * eps
        ) + beta_t.sqrt() * z   # sigma_t not fully specified in paper

    return x.squeeze(1)

def sample_wgan_gp(G, z_dim, num_samples=1, device="cuda"):
    G.eval()

    noise = torch.randn(num_samples, z_dim, device=device)

    with torch.no_grad():
        fake_embeddings = G(noise).detach().cpu().numpy()

    return fake_embeddings
