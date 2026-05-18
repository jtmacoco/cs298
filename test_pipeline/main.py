import argparse
import yaml
from utils.conditional_samplers import sample_conditional_diffusion, sample_conditional_wgan_gp
from utils.samplers import sample_diffusion, sample_wgan_gp
from utils.loaders import retrieve_real_dataset, retrieve_embeddings

from src.models.conditional_diffusion import UNet, LinearNoiseSchedule 
from src.models.conditional_wgan_gp import Generator
#from src.models.wgan_gp import Generator
#from src.models.diffusion  import UNet, LinearNoiseSchedule

from plots.tsne import  plot_tsne_comparison, plot_tsne
from pathlib import Path
import os
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


family_map = {
    "Hotbar": 0, "Obfuscator": 1, "Lamechi.B": 2, "Injector": 3, 
    "Systex.A": 4, "Ramnit.V": 5, "Ramnit.X": 6, "FakeRean": 7, 
    "CeeInject": 8, "Nagram!rfn": 9, "Renos": 10, "Startpage": 11, 
    "Beebone": 12, "Vobfus": 13, "Rimod!gmb": 14, "VBInject": 15, "Zbot": 16
}

def conditional_diffusion_fake_embeddings(config):
    embedding_root   = Path(config['paths']['embedding_root']).expanduser()
    absolute_path    = embedding_root.resolve()
    model = UNet(in_channels=1,num_classes=len(family_map)).to(device)
    model.eval()

    #model_path = "training/runners/trained_models/conditional_diffusion/graph2vec/diffusion_frequency.pt"
    #model_path = "training/runners/trained_models/conditional_diffusion/graphsage/diffusion_frequency.pt"
    model_path = "training/runners/trained_models/conditional_diffusion/word2vec/diffusion_global.pt"
    #model_path = "../cs298/models/trained_models/conditional-diffusion/diffusion.pt"
    model.load_state_dict(torch.load(model_path,map_location=device))

    real_x0_tensor, real_y_tensor = retrieve_real_dataset(absolute_path,family_map)
    families_to_generate = ["Zbot", "Obfuscator"]
    expanded_target_labels = []
    for family_name in families_to_generate:
        label_idx = family_map[family_name]
        real_count = (real_y_tensor == label_idx).sum().item()

        if real_count == 0:
            print(f"Warning: No real samples found for {family_name}! Skipping.")
            continue
        expanded_target_labels.extend([family_name] * real_count)

    schedule = LinearNoiseSchedule(T=1000, device=device)

    print("Working")
    fake_embeddings_tensor = sample_conditional_diffusion(
                target_labels=expanded_target_labels,
                model=model,
                schedule=schedule,
                real_x0=real_x0_tensor.to(device), 
                real_y=real_y_tensor.to(device),
                class_mapping=family_map,
                device="cuda")

    print(fake_embeddings_tensor.shape)
    fake_y_numeric = [family_map[name] for name in expanded_target_labels]
    fake_y_tensor = torch.tensor(fake_y_numeric)

    print(f"Real Embeddings shape: {real_x0_tensor.shape}")
    print(f"Real Labels shape: {real_y_tensor.shape}")
    plot_tsne_comparison(
    real_embeddings=real_x0_tensor,
    fake_embeddings=fake_embeddings_tensor,
    real_labels=real_y_tensor,
    fake_labels=fake_y_tensor,
    class_mapping=family_map,
    title="Diffusion Generated vs Real Malware Embeddings",
    save_images=True,
    images_dir="./results/tsne_images")


def conditional_wgan_gp_fake_embeddings(config):
    embedding_root   = Path(config['paths']['embedding_root']).expanduser()
    absolute_path    = embedding_root.resolve()
    G = Generator(num_classes=len(family_map)).to(device)
    gen_path = "training/runners/trained_models/conditional_wgan_gp/graph2vec/generator_frequency.pt"
    #gen_path = "training/runners/trained_models/conditional_wgan_gp/graphsage/generator_frequency.pt"
    #gen_path = "training/runners/trained_models/conditional_wgan_gp/gcn/generator_frequency.pt"
    G.load_state_dict(torch.load(gen_path, map_location=device))

    z_dim = 128
    real_x0_tensor, real_y_tensor = retrieve_real_dataset(absolute_path,family_map)
    families_to_generate = ["Obfuscator"]

    expanded_target_labels = []
    for family_name in families_to_generate:
        label_idx = family_map[family_name]
        real_count = (real_y_tensor == label_idx).sum().item()

        if real_count == 0:
            print(f"Warning: No real samples found for {family_name}! Skipping.")
            continue
        expanded_target_labels.extend([family_name] * real_count)
    fake_embeddings = sample_conditional_wgan_gp(target_labels= expanded_target_labels,
                                                         G=G,
                                                         z_dim=z_dim,
                                                         class_mapping=family_map)
    fake_embeddings_tensor = torch.from_numpy(fake_embeddings)#TODO kind of dumb lol fix

    fake_y_numeric = [family_map[name] for name in expanded_target_labels]
    fake_y_tensor = torch.tensor(fake_y_numeric)

    plot_tsne_comparison(
    real_embeddings=real_x0_tensor,
    fake_embeddings=fake_embeddings_tensor,
    real_labels=real_y_tensor,
    fake_labels=fake_y_tensor,
    class_mapping=family_map,
    title="Diffusion Generated vs Real Malware Embeddings",
    save_images=True,
    images_dir="./results/tsne_images",
    png_name="wgan_gp_multi_class_embeddings_tSNE",
    )

def wgan_gp_fake_embeddings(config):
    embedding_root   = Path(config['paths']['embedding_root']).expanduser()
    absolute_path    = embedding_root.resolve()
    family = "Obfuscator"#TODO Change

    gen_path = f"training/runners/trained_models/wgan_gp/graph2vec/frequency/generator_{family}.pt"
    G = Generator().to(device)

    G.load_state_dict(torch.load(gen_path, map_location=device))
    all_embeddings = retrieve_embeddings(absolute_path)
    family_embedding = family+'_embeddings'
    real_embedding = all_embeddings[family_embedding]
    embeddings_tensors = torch.tensor(real_embedding,dtype=torch.float32)
    z_dim=128                                
    fake_embeddings = sample_wgan_gp(G,z_dim, num_samples=len(real_embedding))
    plot_tsne(real_embedding, fake_embeddings, family, emb_type="g2v", images_dir=Path("results/tsne_iamges/wgan_gp"),save_images=False)



def diffusion_fake_embeddings(config):
    embedding_root   = Path(config['paths']['embedding_root']).expanduser()
    absolute_path    = embedding_root.resolve()
    family = "Obfuscator"#TODO Change

    model = UNet(in_channels=1).to(device)
    schedule = LinearNoiseSchedule(T=1000, device=device)
    model_path = f"training/runners/trained_models/diffusion/graph2vec/frequency/diffusion_{family}.pt"
    model.load_state_dict(torch.load(model_path,map_location=device))

    all_embeddings = retrieve_embeddings(absolute_path)
    family_embedding = family+'_embeddings'
    real_embedding = all_embeddings[family_embedding]

    real_x0 = real_embedding
    real_x0 = torch.tensor(real_x0, dtype=torch.float32).to(device)
    fake_embeddings = sample_diffusion(model, schedule, real_x0, len(real_embedding))

    real_embedding=real_x0.squeeze(1).detach().cpu().numpy()
    fake_embedding=fake_embeddings.squeeze(1).detach().cpu().numpy()

    plot_tsne(real_embedding, fake_embedding, family, emb_type="g2v", images_dir=Path("results/tsne_iamges/diffusion"),save_images=False)




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Config Runner")
    parser.add_argument("--configs", 
                        nargs='+', 
                        required=True, 
                        help="Space-separated list of config paths")
    args = parser.parse_args()
    for config_path in args.configs:
        print(f"Launching Experiment: {config_path}")
        try:
            with open(config_path, "r") as f:
                config = yaml.safe_load(f)
            conditional_diffusion_fake_embeddings(config)
            #conditional_wgan_gp_fake_embeddings(config)
            #wgan_gp_fake_embeddings(config)
            #diffusion_fake_embeddings(config)
        except Exception as e:
            print(f"Failed for {config_path}: {e}")

