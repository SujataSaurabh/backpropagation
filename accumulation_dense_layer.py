import numpy as np
from forward_backward_loop import DenseLayer, ReLULayer, compute_mse_loss_and_gradient
from production_style_code import SGDMomentum, SequentialModel


class AccumulativeDenseLayer:
    def __init__(self, input_dim, output_dim):
        self.W = np.random.randn(input_dim, output_dim) * np.sqrt(2.0 / input_dim)
        self.b = np.zeros((1, output_dim))
        
        # Initialize gradients to None or Zeros
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.X = None

    def forward(self, X):
        self.X = X
        return np.dot(X, self.W) + self.b

    def backward(self, d_out):
        # CRITICAL CHANGE: Accumulate gradients using += instead of overwriting (=)
        self.dW += np.dot(self.X.T, d_out)
        self.db += np.sum(d_out, axis=0, keepdims=True)
        
        # Gradient to pass to the previous layer remains the same
        d_X = np.dot(d_out, self.W.T)
        return d_X

    def zero_grad(self):
        # Dedicated method to flush the accumulated gradients
        self.dW.fill(0.0)
        self.db.fill(0.0)


# Gradient accumulation training loop 
# Setup simulation parameters
target_batch_size = 128
micro_batch_size = 32
accumulation_steps = target_batch_size // micro_batch_size  # Evaluates to 4

# Initialize our updated model
accumulative_model = SequentialModel([
    AccumulativeDenseLayer(input_dim=4, output_dim=8),
    ReLULayer(),
    AccumulativeDenseLayer(input_dim=8, output_dim=1)
])
optimizer = SGDMomentum(lr=0.05, momentum=0.9)

# Fake large dataset for demo
X_huge = np.random.randn(512, 4)
y_huge = np.random.randn(512, 1)

print(f"Goal: Effective Batch Size {target_batch_size} using Micro-Batches of {micro_batch_size}\n")

# Clear gradients globally before training starts
for layer in accumulative_model.layers:
    if hasattr(layer, 'zero_grad'): layer.zero_grad()

# Iterate through the dataset using micro-batches
num_micro_batches = X_huge.shape[0] // micro_batch_size

for i in range(num_micro_batches):
    start_idx = i * micro_batch_size
    end_idx = start_idx + micro_batch_size
    
    X_micro = X_huge[start_idx:end_idx]
    y_micro = y_huge[start_idx:end_idx]
    
    # 1. Forward Pass on Micro-Batch (Low VRAM consumption)
    y_pred = accumulative_model.forward(X_micro)
    
    # 2. Compute Loss and scale it down! 
    # Because we accumulate gradients across 4 steps, we must scale the loss down by 1/4 
    # so the aggregated gradient matches the true average of a batch size of 128.
    loss, d_loss = compute_mse_loss_and_gradient(y_pred, y_micro)
    scaled_d_loss = d_loss / accumulation_steps 
    
    # 3. Backward Pass - Accumulates gradients internally
    accumulative_model.backward(scaled_d_loss)
    
    # 4. Check if we have accumulated enough steps to perform an optimizer update
    step_number = i + 1
    if step_number % accumulation_steps == 0:
        print(f"Step {step_number}: Accumulated 4 micro-batches. Updating weights...")
        
        # Perform 1 optimization step using the accumulated gradients
        optimizer.step(accumulative_model.layers)
        
        # CRITICAL FLUSH: Clear memory tracking for gradients so the next macro-batch starts clean
        for layer in accumulative_model.layers:
            if hasattr(layer, 'zero_grad'): 
                layer.zero_grad()