"""
CNN-VAE Course Project: Unsupervised Learning on MNIST
========================================================

A simple CNN-based Variational Autoencoder implementation for MNIST digit generation.
Compares stochastic VAE vs deterministic autoencoder for course project requirements.

Features:
- Simple CNN encoder/decoder architecture
- MNIST dataset (28x28 grayscale)
- Stochastic VAE with reparameterization trick
- Deterministic autoencoder baseline
- Uncertainty quantification
- Fast training (20 epochs)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
from tqdm import tqdm
from datetime import datetime

# Try importing DirectML for AMD GPU support
try:
    import torch_directml
    DIRECTML_AVAILABLE = True
except ImportError:
    DIRECTML_AVAILABLE = False


def detect_device():
    """Detect and configure the best available device (NVIDIA GPU, AMD GPU, or CPU)."""
    device_info = {
        'device': 'cpu',
        'device_name': 'CPU',
        'type': 'cpu'
    }
    
    # Check for NVIDIA GPU (CUDA)
    if torch.cuda.is_available():
        device_info['device'] = 'cuda'
        device_info['device_name'] = torch.cuda.get_device_name(0)
        device_info['type'] = 'nvidia_gpu'
        print(f"✅ NVIDIA GPU detected: {device_info['device_name']}")
        
    # Check for AMD GPU (DirectML)
    elif DIRECTML_AVAILABLE and torch_directml.is_available():
        device_info['device'] = torch_directml.device()
        device_info['device_name'] = 'AMD GPU (DirectML)'
        device_info['type'] = 'amd_gpu'
        print(f"✅ AMD GPU detected: DirectML enabled")
        
    # Fallback to CPU
    else:
        print("⚠️  No GPU detected, using CPU")
        if not DIRECTML_AVAILABLE:
            print("💡 For AMD GPU support, install: pip install torch-directml")
    
    print(f"🔧 Using device: {device_info['device_name']}")
    return torch.device(device_info['device']), device_info


def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    np.random.seed(seed)


class SimpleCNNVAE(nn.Module):
    """Simple CNN-based Variational Autoencoder for MNIST."""
    
    def __init__(self, latent_dim=16, stochastic=True):
        super(SimpleCNNVAE, self).__init__()
        
        self.latent_dim = latent_dim
        self.stochastic = stochastic
        
        # Encoder: 1x28x28 -> latent_dim
        self.encoder = nn.Sequential(
            # 1x28x28 -> 32x14x14
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            # 32x14x14 -> 64x7x7
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten()  # 64*7*7 = 3136
        )
        
        # Latent space projections
        self.fc_mu = nn.Linear(64 * 7 * 7, latent_dim)
        self.fc_log_var = nn.Linear(64 * 7 * 7, latent_dim)
        
        # Decoder: latent_dim -> 1x28x28
        self.fc_decode = nn.Linear(latent_dim, 64 * 7 * 7)
        
        self.decoder = nn.Sequential(
            # 64x7x7 -> 32x14x14
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            # 32x14x14 -> 1x28x28
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()  # Output in [0, 1] range
        )
    
    def encode(self, x):
        """Encode input to latent parameters."""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        log_var = self.fc_log_var(h)
        return mu, log_var
    
    def reparameterize(self, mu, log_var):
        """Reparameterization trick for VAE."""
        if self.stochastic:
            std = torch.exp(0.5 * log_var)
            eps = torch.randn_like(std)
            return mu + std * eps
        else:
            return mu
    
    def decode(self, z):
        """Decode latent representation to image."""
        h = self.fc_decode(z)
        h = h.view(-1, 64, 7, 7)  # Reshape to feature maps
        return self.decoder(h)
    
    def forward(self, x):
        """Forward pass through the VAE."""
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        recon = self.decode(z)
        return recon, mu, log_var
    
    def sample(self, num_samples, device):
        """Generate samples from the model."""
        with torch.no_grad():
            z = torch.randn(num_samples, self.latent_dim).to(device)
            samples = self.decode(z)
            return samples


def load_mnist_dataset(batch_size=128, dataset_type='MNIST'):
    """Load MNIST or Fashion-MNIST dataset."""
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        # Already normalized to [0, 1] by ToTensor()
    ])
    
    if dataset_type == 'MNIST':
        train_dataset = datasets.MNIST(
            root='./data', train=True, download=True, transform=transform
        )
        test_dataset = datasets.MNIST(
            root='./data', train=False, download=True, transform=transform
        )
    else:  # Fashion-MNIST
        train_dataset = datasets.FashionMNIST(
            root='./data', train=True, download=True, transform=transform
        )
        test_dataset = datasets.FashionMNIST(
            root='./data', train=False, download=True, transform=transform
        )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader


def vae_loss(recon_x, x, mu, log_var):
    """VAE loss function: reconstruction + KL divergence."""
    # Reconstruction loss (MSE)
    recon_loss = F.mse_loss(recon_x, x, reduction='mean')
    
    # KL divergence loss
    kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
    
    return recon_loss + kl_loss, recon_loss, kl_loss


def train_model(model, train_loader, test_loader, epochs=20, lr=0.001, device='cpu', device_info=None):
    """Train the CNN-VAE model."""
    
    # Adjust optimizer settings based on device type
    if device_info and device_info['type'] == 'amd_gpu':
        # Use SGD for better DirectML compatibility
        optimizer = optim.SGD(model.parameters(), lr=lr*0.3, momentum=0.9)
        print("🔧 Using SGD optimizer for AMD GPU compatibility")
    else:
        optimizer = optim.Adam(model.parameters(), lr=lr)
        print("🔧 Using Adam optimizer")
    
    train_losses = []
    test_losses = []
    recon_losses = []
    kl_losses = []
    
    print(f"Training {model.__class__.__name__} for {epochs} epochs...")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        train_recon = 0
        train_kl = 0
        
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for batch_idx, (data, _) in enumerate(progress_bar):
            data = data.to(device)
            optimizer.zero_grad()
            
            recon_batch, mu, log_var = model(data)
            
            if model.stochastic:
                loss, recon_loss, kl_loss = vae_loss(recon_batch, data, mu, log_var)
                train_kl += kl_loss.item()
            else:
                # Deterministic autoencoder - only reconstruction loss
                loss = F.mse_loss(recon_batch, data, reduction='mean')
                recon_loss = loss
                kl_loss = torch.tensor(0.0)
            
            loss.backward()
            
            # Add gradient clipping for stability (especially important for DirectML)
            if device_info and device_info['type'] == 'amd_gpu':
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            train_recon += recon_loss.item()
            
            progress_bar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Recon': f'{recon_loss.item():.4f}',
                'KL': f'{kl_loss.item():.4f}' if model.stochastic else 'N/A'
            })
        
        # Testing
        model.eval()
        test_loss = 0
        with torch.no_grad():
            for data, _ in test_loader:
                data = data.to(device)
                recon_batch, mu, log_var = model(data)
                
                if model.stochastic:
                    loss, _, _ = vae_loss(recon_batch, data, mu, log_var)
                else:
                    loss = F.mse_loss(recon_batch, data, reduction='mean')
                
                test_loss += loss.item()
        
        # Record losses
        avg_train_loss = train_loss / len(train_loader)
        avg_test_loss = test_loss / len(test_loader)
        avg_recon_loss = train_recon / len(train_loader)
        avg_kl_loss = train_kl / len(train_loader) if model.stochastic else 0
        
        train_losses.append(avg_train_loss)
        test_losses.append(avg_test_loss)
        recon_losses.append(avg_recon_loss)
        kl_losses.append(avg_kl_loss)
        
        print(f'Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Test Loss: {avg_test_loss:.4f}')
    
    return {
        'train_loss': train_losses,
        'test_loss': test_losses,
        'recon_loss': recon_losses,
        'kl_loss': kl_losses
    }


def evaluate_model(model, test_loader, device='cpu'):
    """Evaluate model with reconstruction error."""
    model.eval()
    total_recon_error = 0
    num_samples = 0
    
    with torch.no_grad():
        for data, _ in test_loader:
            data = data.to(device)
            recon, _, _ = model(data)
            
            # MSE reconstruction error
            recon_error = F.mse_loss(recon, data, reduction='sum')
            total_recon_error += recon_error.item()
            num_samples += data.size(0)
    
    avg_recon_error = total_recon_error / num_samples
    return avg_recon_error


def simple_fid_metric(model, test_loader, device='cpu'):
    """Simple FID-like metric using basic statistics."""
    model.eval()
    
    real_features = []
    fake_features = []
    
    with torch.no_grad():
        for i, (data, _) in enumerate(test_loader):
            if i >= 10:  # Use subset for speed
                break
                
            data = data.to(device)
            recon, _, _ = model(data)
            
            # Use flattened pixel values as "features"
            real_feat = data.view(data.size(0), -1)
            fake_feat = recon.view(recon.size(0), -1)
            
            real_features.append(real_feat.cpu())
            fake_features.append(fake_feat.cpu())
    
    real_features = torch.cat(real_features, dim=0)
    fake_features = torch.cat(fake_features, dim=0)
    
    # Compute means and covariances
    mu_real = torch.mean(real_features, dim=0)
    mu_fake = torch.mean(fake_features, dim=0)
    
    # Simple distance metric (not true FID, but similar concept)
    fid_like = torch.norm(mu_real - mu_fake).item()
    
    return fid_like


def uncertainty_quantification(model, test_loader, num_samples=10, device='cpu'):
    """Quantify uncertainty by running multiple forward passes."""
    if not model.stochastic:
        print("Skipping uncertainty analysis for deterministic model")
        return 0.0, 0.0
    
    model.eval()
    
    # Get a batch of test images
    data_iter = iter(test_loader)
    test_batch, _ = next(data_iter)
    test_batch = test_batch[:8].to(device)  # Use first 8 images
    
    # Multiple forward passes
    reconstructions = []
    
    with torch.no_grad():
        for _ in range(num_samples):
            recon, _, _ = model(test_batch)
            reconstructions.append(recon)
    
    # Stack reconstructions and compute variance
    reconstructions = torch.stack(reconstructions, dim=0)  # [num_samples, batch_size, C, H, W]
    mean_recon = torch.mean(reconstructions, dim=0)
    variance = torch.var(reconstructions, dim=0)
    
    # Calculate statistics
    avg_uncertainty = torch.mean(variance).item()
    max_uncertainty = torch.max(variance).item()
    
    # Save uncertainty visualization
    save_uncertainty_visualization(test_batch, mean_recon, variance, 'outputs/uncertainty.png')
    
    return avg_uncertainty, max_uncertainty


def save_uncertainty_visualization(original, mean_recon, variance, save_path):
    """Save uncertainty visualization."""
    fig, axes = plt.subplots(3, 8, figsize=(16, 6))
    
    for i in range(8):
        # Original image
        orig_img = original[i, 0].cpu().numpy()
        axes[0, i].imshow(orig_img, cmap='gray')
        axes[0, i].set_title(f'Original {i+1}', fontsize=8)
        axes[0, i].axis('off')
        
        # Mean reconstruction
        mean_img = mean_recon[i, 0].cpu().numpy()
        axes[1, i].imshow(mean_img, cmap='gray')
        axes[1, i].set_title(f'Mean Recon {i+1}', fontsize=8)
        axes[1, i].axis('off')
        
        # Uncertainty heatmap
        uncertainty_map = variance[i, 0].cpu().numpy()
        im = axes[2, i].imshow(uncertainty_map, cmap='hot', interpolation='nearest')
        axes[2, i].set_title(f'Uncertainty {i+1}', fontsize=8)
        axes[2, i].axis('off')
    
    plt.suptitle('Uncertainty Analysis: Original, Mean Reconstruction, Uncertainty Heatmap', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Uncertainty analysis saved to {save_path}")


def plot_training_curves(stoch_losses, det_losses, save_path='outputs/training_curves.png'):
    """Plot training curves comparison."""
    epochs = range(1, len(stoch_losses['train_loss']) + 1)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Training loss
    axes[0, 0].plot(epochs, stoch_losses['train_loss'], 'b-', label='Stochastic VAE')
    axes[0, 0].plot(epochs, det_losses['train_loss'], 'r-', label='Deterministic AE')
    axes[0, 0].set_title('Training Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Test loss
    axes[0, 1].plot(epochs, stoch_losses['test_loss'], 'b-', label='Stochastic VAE')
    axes[0, 1].plot(epochs, det_losses['test_loss'], 'r-', label='Deterministic AE')
    axes[0, 1].set_title('Test Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Reconstruction loss
    axes[1, 0].plot(epochs, stoch_losses['recon_loss'], 'b-', label='Stochastic VAE')
    axes[1, 0].plot(epochs, det_losses['recon_loss'], 'r-', label='Deterministic AE')
    axes[1, 0].set_title('Reconstruction Loss')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('MSE Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # KL loss (only for stochastic)
    axes[1, 1].plot(epochs, stoch_losses['kl_loss'], 'b-', label='Stochastic VAE KL')
    axes[1, 1].set_title('KL Divergence Loss')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('KL Loss')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.suptitle('Training Curves: Stochastic VAE vs Deterministic Autoencoder', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Training curves saved to {save_path}")


def save_reconstructions(model, test_loader, save_path='outputs/reconstructions.png', device='cpu'):
    """Save reconstruction examples."""
    model.eval()
    
    # Get test batch
    data_iter = iter(test_loader)
    test_batch, _ = next(data_iter)
    test_batch = test_batch[:8].to(device)
    
    with torch.no_grad():
        recon_batch, _, _ = model(test_batch)
    
    # Create visualization
    fig, axes = plt.subplots(2, 8, figsize=(16, 4))
    
    for i in range(8):
        # Original
        orig_img = test_batch[i, 0].cpu().numpy()
        axes[0, i].imshow(orig_img, cmap='gray')
        axes[0, i].set_title(f'Original {i+1}', fontsize=8)
        axes[0, i].axis('off')
        
        # Reconstruction
        recon_img = recon_batch[i, 0].cpu().numpy()
        axes[1, i].imshow(recon_img, cmap='gray')
        axes[1, i].set_title(f'Recon {i+1}', fontsize=8)
        axes[1, i].axis('off')
    
    model_type = "Stochastic VAE" if model.stochastic else "Deterministic AE"
    plt.suptitle(f'{model_type} Reconstructions', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Reconstructions saved to {save_path}")


def save_generations(model, save_path='outputs/generations.png', device='cpu'):
    """Save generated samples."""
    if not model.stochastic:
        print("Skipping generation for deterministic model")
        return
    
    model.eval()
    samples = model.sample(16, device)
    
    # Create visualization
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    
    for i in range(16):
        row, col = i // 4, i % 4
        img = samples[i, 0].cpu().numpy()
        axes[row, col].imshow(img, cmap='gray')
        axes[row, col].set_title(f'Sample {i+1}', fontsize=8)
        axes[row, col].axis('off')
    
    plt.suptitle('Generated Samples from Stochastic VAE', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Generated samples saved to {save_path}")


def save_results_to_csv(results, filename='outputs/results.csv'):
    """Save experiment results to CSV."""
    df = pd.DataFrame([results])
    df['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    df.to_csv(filename, index=False)
    print(f"Results saved to {filename}")


def main():
    """Main function to run the MNIST CNN-VAE experiment."""
    print("="*60)
    print("MNIST CNN-VAE COURSE PROJECT")
    print("="*60)
    
    # Detect and configure device
    device, device_info = detect_device()
    
    # Configuration
    config = {
        'dataset': 'MNIST',  # or 'FashionMNIST'
        'batch_size': 128,
        'latent_dim': 16,
        'epochs': 20,
        'learning_rate': 0.001,
        'device': device,
        'device_info': device_info
    }
    
    print(f"\nConfiguration:")
    print(f"  Dataset: {config['dataset']}")
    print(f"  Batch size: {config['batch_size']}")
    print(f"  Latent dimension: {config['latent_dim']}")
    print(f"  Epochs: {config['epochs']}")
    print(f"  Learning rate: {config['learning_rate']}")
    print(f"  Device: {device_info['device_name']}")
    
    # Set seed for reproducibility
    set_seed(42)
    
    # Create output directory
    os.makedirs("outputs", exist_ok=True)
    
    # Load dataset
    print(f"\nLoading {config['dataset']} dataset...")
    train_loader, test_loader = load_mnist_dataset(
        batch_size=config['batch_size'], 
        dataset_type=config['dataset']
    )
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Create models
    print("\nCreating models...")
    stochastic_model = SimpleCNNVAE(
        latent_dim=config['latent_dim'], 
        stochastic=True
    ).to(device)
    
    deterministic_model = SimpleCNNVAE(
        latent_dim=config['latent_dim'], 
        stochastic=False
    ).to(device)
    
    # Train stochastic model
    print("\n" + "="*50)
    print("TRAINING STOCHASTIC VAE")
    print("="*50)
    stoch_losses = train_model(
        stochastic_model, train_loader, test_loader,
        epochs=config['epochs'], lr=config['learning_rate'], 
        device=device, device_info=device_info
    )
    
    # Train deterministic model
    print("\n" + "="*50)
    print("TRAINING DETERMINISTIC AUTOENCODER")
    print("="*50)
    det_losses = train_model(
        deterministic_model, train_loader, test_loader,
        epochs=config['epochs'], lr=config['learning_rate'], 
        device=device, device_info=device_info
    )
    
    # Save models
    torch.save(stochastic_model.state_dict(), 'outputs/stochastic.pth')
    torch.save(deterministic_model.state_dict(), 'outputs/deterministic.pth')
    print("\nModels saved to outputs/")
    
    # Evaluation
    print("\n" + "="*50)
    print("EVALUATION")
    print("="*50)
    
    # Reconstruction error
    stoch_recon_error = evaluate_model(stochastic_model, test_loader, device)
    det_recon_error = evaluate_model(deterministic_model, test_loader, device)
    
    # Simple FID-like metric
    stoch_fid = simple_fid_metric(stochastic_model, test_loader, device)
    det_fid = simple_fid_metric(deterministic_model, test_loader, device)
    
    # Uncertainty quantification
    avg_uncertainty, max_uncertainty = uncertainty_quantification(
        stochastic_model, test_loader, device=device
    )
    
    print(f"\nResults:")
    print(f"Stochastic VAE - Reconstruction Error: {stoch_recon_error:.6f}, FID-like: {stoch_fid:.4f}")
    print(f"Deterministic AE - Reconstruction Error: {det_recon_error:.6f}, FID-like: {det_fid:.4f}")
    print(f"Uncertainty - Avg: {avg_uncertainty:.6f}, Max: {max_uncertainty:.6f}")
    
    # Generate visualizations
    print("\n" + "="*50)
    print("GENERATING VISUALIZATIONS")
    print("="*50)
    
    plot_training_curves(stoch_losses, det_losses)
    save_reconstructions(stochastic_model, test_loader, 'outputs/stoch_reconstructions.png', device)
    save_reconstructions(deterministic_model, test_loader, 'outputs/det_reconstructions.png', device)
    save_generations(stochastic_model, device=device)
    
    # Save results
    results = {
        'dataset': config['dataset'],
        'latent_dim': config['latent_dim'],
        'epochs': config['epochs'],
        'stoch_recon_error': stoch_recon_error,
        'det_recon_error': det_recon_error,
        'stoch_fid_like': stoch_fid,
        'det_fid_like': det_fid,
        'avg_uncertainty': avg_uncertainty,
        'max_uncertainty': max_uncertainty
    }
    
    save_results_to_csv(results)
    
    print("\n" + "="*60)
    print("EXPERIMENT COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("Check outputs/ folder for:")
    print("- stochastic.pth, deterministic.pth (trained models)")
    print("- training_curves.png (loss curves)")
    print("- stoch_reconstructions.png, det_reconstructions.png")
    print("- generations.png (VAE samples)")
    print("- uncertainty.png (uncertainty heatmaps)")
    print("- results.csv (quantitative results)")


if __name__ == "__main__":
    main()
