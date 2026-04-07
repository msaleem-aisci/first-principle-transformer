# First-Principles Transformer: Manual Backpropagation in Sequence-to-Sequence Models

## 1. Abstract
This project is an educational and methodological exploration of the original Vaswani et al. (2017) Transformer architecture. Rather than relying on high-level deep learning abstractions (e.g., `torch.nn.Transformer` or standard `torch.optim` modules), this implementation builds the entire Encoder-Decoder architecture from first principles using strictly tensor operations and `torch.autograd`. It includes manual implementations of the forward passes and custom gradient descent parameter updates (`backward` routing) for Multi-Head Attention, Cross-Attention, Layer Normalization, and Feed-Forward Networks.

## 2. Motivation
Modern AI research requires a rigorous understanding of optimization landscapes and gradient flow. Relying exclusively on pre-built modules obscures the mechanical reality of how attention masks interact with gradients, or how shifting distributions affect LayerNorm scaling factors. This project was engineered to explicitly map the mathematical flow of sequence-to-sequence Neural Machine Translation (NMT).

## 3. Architecture Details
The model implements a 6-layer Encoder and 6-layer Decoder structure entirely from scratch.

* **Positional Encoding:** Manually implemented sinusoidal and cosine embeddings injected into the input sequences.
* **Self-Attention Mechanics:** Explicit calculation of Query, Key, and Value matrices ($Q, K, V$).
    * The Decoder features custom autoregressive masking logic (`torch.tril`) combined with `float('-inf')` masking before the softmax activation to prevent future information leakage.
* **Cross-Attention Bridge:** Custom routing of the final Encoder context vector to serve as the Key and Value matrices for every layer of the Decoder.
* **Manual Optimization Strategy:** The architecture completely bypasses PyTorch optimizers. A custom backward command routing system is implemented, passing the learning rate down the computational graph to update specific parameter tensors: `self.W -= lr * self.W.grad`.

## 4. Training and Inference
The network is evaluated on a synthetic English-to-Urdu translation task to verify the mathematical soundness of the custom backward passes.

* **Loss Function:** A custom-built Negative Log-Likelihood sequence loss, utilizing advanced tensor indexing to extract target probabilities and an epsilon term to ensure numerical stability during logarithmic transformations.
* **Optimization:** Manual Stochastic Gradient Descent (SGD). 
* **Inference:** The model executes true autoregressive decoding, predicting tokens sequentially until an `<EOS>` token is generated or a maximum sequence length is reached.

## 5. Limitations and Next Steps
As a first-principles demonstration, this specific codebase trades computational efficiency for mechanical transparency. Future scaling requires the following modernizations:
* **Optimization:** Transitioning from manual SGD to an adaptive optimizer (e.g., AdamW) with a learning rate warmup schedule, which is mathematically required to stabilize deep Transformer training.
* **Initialization:** Replacing standard Gaussian weight initialization with Xavier/Glorot or Kaiming normalization to prevent vanishing gradients across the deep network.
* **Tokenization:** Moving from naive word-level mappings to sub-word algorithms (Byte-Pair Encoding or WordPiece) to handle out-of-vocabulary terms dynamically.
* **Hardware Acceleration:** Subclassing `torch.nn.Module` to leverage PyTorch's internal C++ engine and CUDA graphs for GPU-accelerated tensor operations.
