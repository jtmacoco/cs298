import torch
import torch.nn as nn
import torch.nn.functional as F

EMB_SIZE      = 104
BATCH_SIZE    = 64
Z_DIM         = 128
EPOCHS        = 100
CRITIC_STEPS  = 5
GP_WEIGHT     = 10
LR            = 1e-4
BETAS         = (0.5,0.9)
class Generator(nn.Module):
    def __init__(self, z_dim=Z_DIM, output_dim=EMB_SIZE, num_classes=None, label_dim=32):
        super(Generator, self).__init__()

        self.label_emb = nn.Embedding(num_classes, label_dim)
        input_dim = z_dim + label_dim

        self.net = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64, momentum=0.8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv1d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32, momentum=0.8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv1d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16, momentum=0.8),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.fc = nn.Sequential(
            nn.Linear(16, output_dim),
            nn.Tanh(),
        )

    def forward(self, noise, labels):
        label_vec = self.label_emb(labels)              
        x = torch.cat([noise, label_vec], dim=1)        
        x = x.unsqueeze(-1)                             
        x = self.net(x)
        x = x.squeeze(-1)                               
        return self.fc(x)

class Critic(nn.Module):
    def __init__(self, op_embedding=EMB_SIZE, num_classes=None, label_dim=32):

        super(Critic, self).__init__()
        self.label_emb = nn.Embedding(num_classes, label_dim)
        input_dim = op_embedding + label_dim

        self.net = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.fc = nn.Linear(256, 1)

    def forward(self, x, labels):
        label_vec = self.label_emb(labels)             
        x = torch.cat([x, label_vec], dim=1)            
        x = x.unsqueeze(-1)                            
        x = self.net(x)
        x = x.squeeze(-1)                              
        return self.fc(x)

def gradient_penalty(critic, real, fake, labels):
    batch_size = real.size(0)
    alpha = torch.rand(batch_size, 1, device=real.device)

    interpolated = real + alpha * (fake - real)
    interpolated.requires_grad_(True)

    pred = critic(interpolated, labels)

    grads = torch.autograd.grad(
        outputs=pred,
        inputs=interpolated,
        grad_outputs=torch.ones_like(pred),
        create_graph=True,
        only_inputs=True,
    )[0]

    grads = grads.view(batch_size, -1)
    gp = ((grads.norm(2, dim=1) - 1.0) ** 2).mean()
    return gp

def sample_conditional_wgan(generator, num_samples, fake_labels, z_dim):
    num_samples = len(combined_embeddings)
    noise = torch.randn(num_samples, z_dim, device=device)

    fake_labels = torch.tensor(combined_labels, dtype=torch.long, device=device)

    with torch.no_grad():
        fake_embeddings = G(noise, fake_labels).cpu().numpy()

    return fake_embeddings

