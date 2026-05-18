import torch
import torch.nn as nn
import torch.nn.functional as F 
import torch.optim as optim
import math

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device).float() / (half - 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb  

class LinearNoiseSchedule:
    def __init__(self, T=1000, beta_start=1e-4, beta_end=2e-2, device="cuda"):
        self.T = T
        self.device = device

        betas = torch.linspace(beta_start, beta_end, T, device=device)

        alphas = 1.0 - betas

        alpha_bars = torch.cumprod(alphas, dim=0)

        self.betas = betas
        self.alphas = alphas
        self.alpha_bars = alpha_bars

    def q_sample(self, x0, t, noise=None):
       
        if noise is None:
            noise = torch.randn_like(x0)

        a_bar = self.alpha_bars[t].view(-1, 1, 1)

        x_t = torch.sqrt(a_bar) * x0 + torch.sqrt(1.0 - a_bar) * noise
        return x_t, noise

class ResidualBlock(nn.Module):
    def __init__(self,in_ch,out_ch,time_emb_dim,dropout=0.01):
        super().__init__()
        self.norm1 = nn.GroupNorm(8,in_ch)
        self.conv1 = nn.Conv1d(in_ch,out_ch,kernel_size=3,padding=1)

        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim,out_ch*2),
        )


        self.norm2 = nn.GroupNorm(8,out_ch)
        self.dropout = nn.Dropout1d(dropout)
        self.conv2 = nn.Conv1d(out_ch,out_ch,kernel_size=3,padding=1)


        self.skip = (
            nn.Conv1d(in_ch,out_ch,kernel_size=1)
            if in_ch != out_ch else nn.Identity()
        )

    def forward(self,x,t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        t_out = self.time_mlp(t_emb)
        scale, shift = t_out.chunk(2,dim=1)
        scale = scale.unsqueeze(-1)
        shift = shift.unsqueeze(-1)

        h = self.norm2(h)
        h = h*(1+scale)+shift
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)

        return h + self.skip(x)

class Attention1d(nn.Module):
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
       
        self.mha = nn.MultiheadAttention(embed_dim=channels, num_heads=num_heads, batch_first=True)

    def forward(self, x):
        B, C, L = x.shape
        h = self.norm(x)

       
        h = h.permute(0, 2, 1)

        attn_out, _ = self.mha(h, h, h, need_weights=False)

        attn_out = attn_out.permute(0, 2, 1)

        return x + attn_out


class DownBlock(nn.Module):
    def __init__(self,in_ch,out_ch,time_emb_dim, num_res_blocks=2,dropout=0.01, use_attention=False,last=False):
        super().__init__()
        self.res_blocks = nn.ModuleList([
            ResidualBlock(
                in_ch if i == 0 else out_ch,
                out_ch,
                time_emb_dim,
                dropout
            )for i in range(num_res_blocks)
        ])
        self.attn = Attention1d(out_ch) if use_attention else nn.Identity()
        if last:
            self.downsample = nn.Conv1d(out_ch, out_ch, kernel_size=3, stride=2, padding=1)
        else:
            self.downsample = nn.Conv1d(out_ch, out_ch, kernel_size=4, stride=2, padding=1)
    def forward(self,x,t_emb,skips):
        for block in self.res_blocks:
            x = block(x,t_emb)
            skips.append(x)

        x = self.attn(x)
        x = self.downsample(x)
        return x,skips

class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, skip_ch, time_emb_dim, num_res_blocks=2, dropout=0.01, use_attention=False):
        super().__init__()

        self.upsample = nn.ConvTranspose1d(in_ch, in_ch, kernel_size=4, stride=2, padding=1)

        self.res_blocks = nn.ModuleList()
        self.res_blocks.append(
            ResidualBlock(in_ch + skip_ch, out_ch, time_emb_dim, dropout)
        )
        for _ in range(num_res_blocks - 1):
            self.res_blocks.append(
                ResidualBlock(out_ch + skip_ch, out_ch, time_emb_dim, dropout)
            )

        self.attn = Attention1d(out_ch) if use_attention else nn.Identity()

    def forward(self, x, t_emb, skips):
        x = self.upsample(x)
        skip = skips.pop()

        if x.shape[-1] != skip.shape[-1]:
            L = min(x.shape[-1], skip.shape[-1])
            x = x[..., :L]
            skip = skip[..., :L]

        x = torch.cat([x, skip], dim=1)
        x = self.res_blocks[0](x, t_emb)

        for rb in self.res_blocks[1:]:
            skip = skips.pop()
            if x.shape[-1] != skip.shape[-1]:
                L = min(x.shape[-1], skip.shape[-1])
                x = x[..., :L]
                skip = skip[..., :L]

            x = torch.cat([x, skip], dim=1)
            x = rb(x, t_emb)

        return self.attn(x), skips

class UNet(nn.Module):
    def __init__(
        self,
        in_channels,
        num_classes=None,  
        base_channels=32,
        channel_mults=(1, 2, 4),
        dropout=0.01,
        time_emb_dim=64,
        use_attention=True
    ):
        super().__init__()
        self.num_classes = num_classes

        
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim),
        )

        
        if self.num_classes is not None:
            self.class_embed = nn.Embedding(num_classes, time_emb_dim)

        self.in_conv = nn.Conv1d(in_channels, base_channels, 3, padding=1)

        self.down_blocks = nn.ModuleList()
        in_ch = base_channels
        skips_channels = []

        for i,mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            last = (i==len(channel_mults)-1)
            self.down_blocks.append(
                DownBlock(
                    in_ch,
                    out_ch,
                    time_emb_dim,
                    num_res_blocks=2,
                    dropout=dropout,
                    use_attention=(use_attention and mult >= 4),
                    last=last
                )
            )
            skips_channels.append(out_ch)
            in_ch = out_ch

        self.mid1 = ResidualBlock(in_ch, in_ch, time_emb_dim, dropout)
        self.mid_attn = Attention1d(in_ch) if use_attention else nn.Identity()
        self.mid2 = ResidualBlock(in_ch, in_ch, time_emb_dim, dropout)

        self.up_blocks = nn.ModuleList()

        for mult in reversed(channel_mults):
            out_ch = base_channels * mult
            skip_ch = skips_channels.pop()
            self.up_blocks.append(
                UpBlock(
                    in_ch,
                    out_ch,
                    skip_ch=skip_ch,
                    time_emb_dim=time_emb_dim,
                    num_res_blocks=2,
                    dropout=dropout,
                    use_attention=(use_attention and mult >= 4)
                )
            )
            in_ch = out_ch

        self.out_norm = nn.GroupNorm(8, in_ch)
        self.out_conv = nn.Conv1d(in_ch, in_channels, 3, padding=1)

    def forward(self, x, t, y=None):
        t_emb = self.time_embed(t)

        if self.num_classes is not None and y is not None:
            t_emb = t_emb + self.class_embed(y)

        skips = []

        x = self.in_conv(x)

        for block in self.down_blocks:
            x, skips = block(x, t_emb, skips)

        x = self.mid1(x, t_emb)
        x = self.mid_attn(x)
        x = self.mid2(x, t_emb)

        for block in self.up_blocks:
            x, skips = block(x, t_emb, skips)

        x = F.silu(self.out_norm(x))
        x = self.out_conv(x)
        return x

#TODO change name
@torch.no_grad()
def sample_conditional_diffusion(model, schedule, real_x0, num_samples, y=None, device="cuda"):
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
        eps = model(x, t_tensor, y)  # Pass labels to model

        alpha_t = schedule.alphas[t]
        alpha_bar_t = schedule.alpha_bars[t]
        beta_t = schedule.betas[t]

        z = torch.randn_like(x) if t > 0 else 0.0

        x = (1.0 / alpha_t.sqrt()) * (
            x - ((1.0 - alpha_t) / (1.0 - alpha_bar_t).sqrt()) * eps
        ) + beta_t.sqrt() * z  

    return x.squeeze(1)
