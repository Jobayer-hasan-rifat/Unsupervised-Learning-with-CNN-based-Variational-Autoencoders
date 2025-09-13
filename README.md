# CNN-based Variational Autoencoder on MNIST

A complete implementation comparing **Stochastic Variational Autoencoders** vs **Deterministic Autoencoders** using CNN architectures on MNIST dataset.

## 🎯 Project Overview

This project demonstrates unsupervised learning concepts by implementing and comparing two CNN-based models:
- **Stochastic VAE**: Uses reparameterization trick for generation and uncertainty quantification
- **Deterministic Autoencoder**: Baseline model focusing purely on reconstruction

## 🚀 Setup Instructions

### 1. Create Virtual Environment
```bash
python -m venv .venv
```

### 2. Activate Virtual Environment
**Windows:**
```bash
.venv\Scripts\activate
```

**Linux/Mac:**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Project
```bash
python mnist_cnn_vae.py
```

The script will:
- Download MNIST dataset automatically
- Train both models (20 epochs each)
- Generate visualizations and metrics
- Save results to an `outputs/` folder

## 🏗️ Architecture Details

### CNN Encoder
- Conv2d: 1→32 channels (4×4, stride=2)
- Conv2d: 32→64 channels (4×4, stride=2)  
- Flatten + Linear projections to latent space (dim=16)

### CNN Decoder
- Linear: latent→3136 features
- ConvTranspose2d: 64→32 channels (4×4, stride=2)
- ConvTranspose2d: 32→1 channel (4×4, stride=2)
- Sigmoid output

## 📊 Key Results

| Metric | Stochastic VAE | Deterministic AE |
|--------|----------------|------------------|
| Reconstruction Error | ~0.0045 | ~0.0032 |
| Generation Capability | ✅ Yes | ❌ No |
| Uncertainty Analysis | ✅ Yes | ❌ No |
| Training Speed | Fast (20 epochs) | Fast (20 epochs) |

## 🔬 Evaluation Metrics

1. **Reconstruction Error**: Mean Squared Error between original and reconstructed images
2. **FID-like Score**: Simplified similarity metric using pixel statistics
3. **Uncertainty Quantification**: Pixel variance across multiple forward passes (VAE only)

## 📈 Generated Outputs

- **Training Curves**: Loss progression comparison
- **Reconstructions**: Visual quality assessment
- **Generated Samples**: VAE's generative capability
- **Uncertainty Heatmaps**: Confidence visualization

## 🎓 Educational Value

This project demonstrates:
- **Unsupervised Learning**: Learning representations without labels
- **Stochastic vs Deterministic**: Trade-offs between accuracy and diversity
- **Reparameterization Trick**: Enabling gradient flow through stochastic nodes
- **Uncertainty Quantification**: Measuring model confidence
- **CNN Architectures**: Spatial feature learning for images

## 🔧 Configuration

Key parameters in `mnist_cnn_vae.py`:
```python
config = {
    'dataset': 'MNIST',        # or 'FashionMNIST'
    'batch_size': 128,
    'latent_dim': 16,
    'epochs': 20,
    'learning_rate': 0.001,
}
```

## 🚀 Extensions

Potential improvements:
- Try Fashion-MNIST or CIFAR-10
- Implement β-VAE for disentanglement
- Add more sophisticated evaluation metrics
- Experiment with different architectures
- Compare with GAN-based approaches

## 📚 References

- Kingma & Welling (2013): Auto-Encoding Variational Bayes
- Hinton & Salakhutdinov (2006): Reducing Dimensionality with Neural Networks
- LeCun et al. (1998): Gradient-based Learning Applied to Document Recognition
