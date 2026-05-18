import torch
import torch.nn as nn

EMB_SIZE      = 104
BATCH_SIZE    = 64
Z_DIM         = 128
EPOCHS        = 200
CRITIC_STEPS  = 5
GP_WEIGHT     = 10
LR            = 1e-4
BETAS         = (0.5,0.9)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Generator(nn.Module):
    def __init__(self,z_dim=Z_DIM, output_dim=EMB_SIZE):
        super(Generator,self).__init__()
        self.net = nn.Sequential(
            nn.Conv1d(z_dim, 64,kernel_size=3,padding=1),
            nn.BatchNorm1d(64,momentum=0.8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv1d(64, 32,kernel_size=3,padding=1),
            nn.BatchNorm1d(32,momentum=0.8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv1d(32, 16,kernel_size=3,padding=1),
            nn.BatchNorm1d(16,momentum=0.8),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc = nn.Sequential(
            nn.Linear(16,output_dim),
            nn.Tanh(),
        )
    def forward(self,noise):
        z = noise.unsqueeze(-1)
        x = self.net(z)
        x = x.squeeze(-1)
        return self.fc(x)


class Critic(nn.Module):
    def __init__(self,op_embedding=EMB_SIZE):
        super(Critic,self).__init__()
        self.net = nn.Sequential(
            nn.Conv1d(op_embedding,64,kernel_size=3,padding=1),
            nn.LeakyReLU(0.2,inplace=True),

            nn.Conv1d(64,128,kernel_size=3,padding=1),
            nn.LeakyReLU(0.2,inplace=True),

            nn.Conv1d(128,256,kernel_size=3,padding=1),
            nn.LeakyReLU(0.2,inplace=True),
        )
        self.fc = nn.Linear(256,1)
    def forward(self,x):
        x = x.unsqueeze(-1)
        x = self.net(x)
        x = x.squeeze(-1)
        return self.fc(x)


def gradient_penalty(Critic,batch_size,real,fake):
    alpha = torch.rand(batch_size, 1, device=device)
    diff = fake-real
    interpolated = real + alpha*diff #create a set of interpolated embeddings
    interpolated.requires_grad_(True)#saying we need to compute the gradients(weights) during the back propagation
    pred = Critic(interpolated)#critic tries to predict interpolaoted data real or fake
    grad_outputs = torch.ones_like(pred)#tensor of 1's with the same shape as the predicted tensor
    grads = torch.autograd.grad(#computes gradient with respect to model parameters don't forget bro it's basically delta_x (D(x))
        outputs=pred,#What critic basically though it was true or false predictions basically
        inputs=interpolated,#the interpolated data is the inputs
        grad_outputs=grad_outputs,#tells autograd to compute delta_x i.e. the sum of the cirtic outputs
        retain_graph=True,
        create_graph=True,
    )[0]
    norm = torch.linalg.vector_norm(grads,dim=(1))
    gp = torch.mean((norm-1.0)**2)
    return gp


def sample_wgan(generator, num_samples, z_dim):
    num_samples = len(combined_embeddings)
    noise = torch.randn(num_samples, z_dim, device=device)

    with torch.no_grad():
        fake_embeddings = G(noise).cpu().numpy()

    return fake_embeddings

