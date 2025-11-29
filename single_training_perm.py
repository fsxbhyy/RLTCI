"""
Joint Training Script: Iterative Bit Permutation + Bit Pair Operations
Focus on optimizing one tensor at a time with clear signal.
NOW FULLY BATCH-VECTORIZED!
"""

import torch
import numpy as np
import random
from typing import List, Tuple
import copy

# Import from separate modules
from bitperm import (
    TensorPermutationModel as DimPermModel,
    REINFORCETrainer as DimPermTrainer,
    compute_loss,
    reinitialize_model
)


from utils import (
    FunctionLibrary,
    create_quantics_tensor_from_function,
    create_training_batch_from_pool,
    compute_flattened_tensor
)
import matplotlib.pyplot as plt
import h5py
import os

def save_tensor_to_hdf5(tensor: torch.Tensor, filepath: str, dataset_name: str = 'tensor'):
    """
    Save a PyTorch tensor to an HDF5 file.
    
    Args:
        tensor: PyTorch tensor to save (can be batched or single)
        filepath: Path to the HDF5 file
        dataset_name: Name of the dataset within the HDF5 file
    """
    # Convert tensor to numpy (move to CPU first if on GPU)
    tensor_np = tensor.detach().cpu().numpy()
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Save to HDF5
    with h5py.File(filepath, 'w') as f:
        f.create_dataset(dataset_name, data=tensor_np)
        # Optionally save metadata
        f.attrs['shape'] = tensor_np.shape
        f.attrs['dtype'] = str(tensor_np.dtype)
    
    print(f"Saved tensor with shape {tensor_np.shape} to {filepath}")


def plot_tensor_heatmap(tensor: torch.Tensor, title: str, save_path: str = None, 
                       iteration: int = None, phase: str = None):
    """
    Plot the tensor as a 2D heatmap by reshaping to matrix form.
    
    Args:
        tensor: Input tensor of shape [2, 2, ..., 2] with n_bits dimensions (NO batch dim)
        title: Title for the plot
        save_path: Base path to save the figure (optional)
        iteration: Iteration number (for filename)
        phase: Phase name like 'initial', 'after_dimperm', 'after_bitpair'
    """
    n_bits = len(tensor.shape)
    
    # Reshape to 2D matrix (split dimensions in half)
    left_size = 2 ** (n_bits // 2)
    right_size = 2 ** (n_bits - n_bits // 2)
    
    # Use reshape instead of view for safety
    matrix = tensor.reshape(left_size, right_size).cpu().detach().numpy()
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Plot heatmap
    im = ax.imshow(matrix, cmap='viridis', aspect='auto', interpolation='nearest')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Value', rotation=270, labelpad=15)
    
    # Set labels
    ax.set_xlabel(f'Right indices (dims {n_bits//2} to {n_bits-1})')
    ax.set_ylabel(f'Left indices (dims 0 to {n_bits//2-1})')
    ax.set_title(title)
    
    # Add grid
    ax.grid(False)
    
    plt.tight_layout()
    
    # Save if path provided
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        
        if iteration is not None and phase is not None:
            filename = f"{save_path}_iter{iteration}_{phase}.png"
        else:
            filename = f"{save_path}.png"
        
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"  Saved heatmap to {filename}")
    
    plt.close()


def plot_tensor_flattened(tensor: torch.Tensor, title: str, save_path: str = None, 
                         iteration: int = None, phase: str = None):
    """
    Plot the tensor as a 1D line plot by flattening in binary index order.
    Elements are ordered by their binary indices from [0,0,...,0] to [1,1,...,1].
    
    Args:
        tensor: Input tensor of shape [2, 2, ..., 2] with n_bits dimensions (NO batch dim)
        title: Title for the plot
        save_path: Base path to save the figure (optional)
        iteration: Iteration number (for filename)
        phase: Phase name like 'initial', 'after_dimperm', 'after_bitpair'
    """
    n_bits = len(tensor.shape)
    device = tensor.device
    
    # Generate all binary indices in order
    ranges = [torch.arange(2, device=device) for _ in range(n_bits)]
    grids = torch.meshgrid(*ranges, indexing='ij')
    
    # Convert binary indices to decimal for ordering verification
    # (though flattening with 'C' order already gives this)
    decimal_indices = torch.zeros((2,) * n_bits, device=device, dtype=torch.long)
    for i in range(n_bits):
        decimal_indices += grids[i] * (2 ** (n_bits - 1 - i))
    
    # Flatten the tensor in row-major (C) order, which corresponds to binary ordering
    # This automatically orders elements by [0,0,...,0], [0,0,...,1], ..., [1,1,...,1]
    flattened = tensor.flatten().cpu().detach().numpy()
    
    # Create x-axis as binary indices (0 to 2^n_bits - 1)
    x_indices = np.arange(len(flattened))
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 5))
    
    # Plot as line with markers
    ax.plot(x_indices, flattened, marker='o', markersize=4, linewidth=1.5, alpha=0.8)
    
    # Set labels
    ax.set_xlabel(f'Binary Index (decimal representation, 0 to {2**n_bits - 1})')
    ax.set_ylabel('Value')
    ax.set_title(title)
    
    # Add grid for readability
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Optional: Add binary labels for small tensors
    if n_bits <= 4:  # Only for tensors with <= 16 elements
        binary_labels = [format(i, f'0{n_bits}b') for i in x_indices]
        ax.set_xticks(x_indices)
        ax.set_xticklabels(binary_labels, rotation=45, ha='right', fontsize=8)
    else:
        # For larger tensors, just show decimal indices at regular intervals
        step = max(1, len(x_indices) // 20)  # Show ~20 labels
        tick_positions = x_indices[::step]
        ax.set_xticks(tick_positions)
    
    plt.tight_layout()
    
    # Save if path provided
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        
        if iteration is not None and phase is not None:
            filename = f"{save_path}_iter{iteration}_{phase}.png"
        else:
            filename = f"{save_path}.png"
        
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"  Saved flattened plot to {filename}")
    
    plt.close()

def apply_permutation_batched(tensors: torch.Tensor, permutations: torch.Tensor) -> torch.Tensor:
    """
    Apply permutations to a batch of tensors.
    
    Args:
        tensors: [batch_size, 2, 2, ..., 2]
        permutations: [batch_size, n_dims] - permutation indices for each tensor
        
    Returns:
        permuted_tensors: [batch_size, 2, 2, ..., 2]
    """
    batch_size = tensors.size(0)
    n_dims = len(tensors.shape) - 1
    
    # Cannot vectorize permute operation, must loop
    permuted_list = []
    for i in range(batch_size):
        perm = permutations[i].tolist()
        # Apply permutation to dimensions (excluding batch dimension)
        perm_with_batch = [0] + [p + 1 for p in perm]
        permuted = tensors[i:i+1].permute(*perm_with_batch).squeeze(0)
        permuted_list.append(permuted)
    
    return torch.stack(permuted_list, dim=0)

def main():
    # ===== Setup =====
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Set random seeds
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    # ===== Hyperparameters =====
    n_dims = 12  # Tensor dimensions
    R = n_dims // 2
    
    # Training configuration
    n_outer_iterations = 8  # Number of complete cycles
    n_epochs_dim_perm = 400  # Epochs for dimension permutation training
    batch_size = 4  # All copies of the same tensor
    samples_per_tensor = 4
    n_sample_candidates = 20  # Number of candidates to sample when picking best
    
    # Evaluation configuration
    n_eval_iterations = 3
    n_eval_samples = 20
    
    print(f"\nConfiguration:")
    print(f"  Tensor dimensions: {n_dims}")
    print(f"  Outer iterations: {n_outer_iterations}")
    print(f"  Dim perm epochs: {n_epochs_dim_perm}")
    print(f"  Batch size: {batch_size} (same tensor repeated)")
    
    # ===== Create Models =====
    print("\n=== Creating Models ===")
    plot_dir = "training_plots"
    os.makedirs(plot_dir, exist_ok=True)
    
    # Dimension permutation model
    dim_perm_model = DimPermModel(
        embed_dim=128,
        n_heads=8,
        ff_dim=512,
        n_encoder_layers=3,
        n_singular_values=16,
        max_position=32,
        dropout=0.1
    ).to(device)
    
    dim_perm_trainer = DimPermTrainer(dim_perm_model, lr=1e-4, baseline_lr=1e-3)
    
    print(f"Dimension permutation model parameters: {sum(p.numel() for p in dim_perm_model.parameters()):,}")
    
    # ===== Get Function Pools =====
    train_function_pool = FunctionLibrary.get_train_functions()
    test_function_pool = FunctionLibrary.get_test_functions()
    
    print("\nTraining functions:")
    for name, _ in train_function_pool:
        print(f"  - {name}")
    print("\nTest functions:")
    for name, _ in test_function_pool:
        print(f"  - {name}")
    
    # ===== Generate Initial Training Tensor =====
    print("\n=== Generating Initial Training Tensor ===")
    
    initial_tensors, initial_labels = create_training_batch_from_pool(
        1, R, train_function_pool, device
    )

    # Initialize current batch with multiple copies of the same tensor
    initial_tensor = initial_tensors[0]
    original_shape = initial_tensor.shape
    flatten_initial = initial_tensor.flatten()
    sorted_tensor, indices = torch.sort(flatten_initial, descending=True)
    reshaped_tensor = sorted_tensor.reshape(original_shape)
    perm_indices = torch.arange(2*R).reshape(2, R).T.flatten()
    print(f"interleaved order {perm_indices}\n")
    interleaved_tensor = initial_tensor.permute(*perm_indices)
    save_tensor_to_hdf5(
        initial_tensor, 
        filepath=f'results/initial_tensor_{n_dims}.h5',
        dataset_name='initial_tensor'
    )
    save_tensor_to_hdf5(
        reshaped_tensor, 
        filepath=f'results/sorted_initial_tensor_{n_dims}.h5',
        dataset_name='final_tensor'
    )
    save_tensor_to_hdf5(
        interleaved_tensor, 
        filepath=f'results/interleaved_initial_tensor_{n_dims}.h5',
        dataset_name='final_tensor'
    )

    plot_tensor_heatmap(
        reshaped_tensor,
        f'sorted initial tensor',
        save_path=f'{plot_dir}/sort_tensor',
        iteration=0,
        phase='initial'
    )
    plot_tensor_flattened(
        reshaped_tensor,
        f'sorted initial tensor',
        save_path=f'{plot_dir}/training_tensor_flat',
        iteration=0,
        phase='initial'
    )
    plot_tensor_heatmap(
        interleaved_tensor,
        f'interleaved initial tensor',
        save_path=f'{plot_dir}/interleaved_tensor',
        iteration=0,
        phase='initial'
    )
    plot_tensor_flattened(
        interleaved_tensor,
        f'interleaved initial tensor',
        save_path=f'{plot_dir}/interleaved_tensor_flat',
        iteration=0,
        phase='initial'
    )
    current_label = initial_labels[0]
    print(f"Initial tensor from: {current_label}")
    print(f"Tensor shape: {initial_tensor.shape}")

    # ===== VECTORIZED: Compute baseline cost using batched operation =====
    # Create initial batch: [batch_size, 2, 2, ..., 2]
    current_batch = torch.stack([initial_tensor] * batch_size, dim=0)
    sorted_batch = torch.stack([reshaped_tensor] * batch_size, dim=0)
    identity_perm = torch.arange(n_dims).unsqueeze(0).to(device)  # [1, n_dims]
    identity_batch = identity_perm.expand(batch_size, -1)  # [batch_size, n_dims]
    best_idx_in_batch = 0
    initial_costs = compute_loss(current_batch, identity_batch)
    initial_cost = initial_costs.min().item()  # Best cost in initial batch
    sorted_costs = compute_loss(sorted_batch, identity_batch)
    sorted_cost = sorted_costs.min().item()
    print(f"Initial cost (baseline): {initial_cost:.4f}")
    print(f"Sorted cost (baseline): {sorted_cost:.4f}")
    plot_tensor_heatmap(
        initial_tensor, 
        f'Initial Tensor: {current_label}\nCost: {initial_cost:.4f}',
        save_path=f'{plot_dir}/training_tensor',
        iteration=0,
        phase='initial'
    )
    
    # ===== Iterative Training =====
    print("\n" + "="*70)
    print("=== Starting Dimension Permutation Training ===")
    print("="*70)
    
    cost_history = [initial_cost]
    n_sampling_rounds = 5  # Number of sampling rounds to generate diverse candidates
    
    for outer_iter in range(n_outer_iterations):
        reinitialize_model(dim_perm_model)
        
        # Recreate optimizer
        dim_perm_trainer = DimPermTrainer(dim_perm_model, lr=1e-4, baseline_lr=1e-3)
        
        print(f"\n{'='*70}")
        print(f"ITERATION {outer_iter + 1}/{n_outer_iterations}")
        print(f"Current tensor function: {current_label}")
        print(f"Current batch size: {current_batch.size(0)}")
        print(f"{'='*70}")
        
        # ===== Train Dimension Permutation =====
        print(f"\n--- Training Dimension Permutation ---")
        print(f"Training on current batch of {current_batch.size(0)} diverse tensors")
        
        for epoch in range(n_epochs_dim_perm):
            # Create batch from current diverse batch (convert to list for trainer)
            batch_tensors = [current_batch[i] for i in range(current_batch.size(0))]
            
            loss, avg_cost = dim_perm_trainer.train_step(batch_tensors, samples_per_tensor)
            
            if epoch % 20 == 0 or epoch == n_epochs_dim_perm - 1:
                print(f"  Epoch {epoch}: Loss={loss:.4f}, Avg Cost={avg_cost:.4f}")
            if abs(loss) < 1.0:
                break
        
        # ===== VECTORIZED: Sample dimension permutations with diversity =====
        print(f"\n--- Sampling {n_sampling_rounds} rounds of dimension permutations ---")
        print(f"  Each round: {current_batch.size(0)} tensors → {current_batch.size(0)} operations")
        print(f"  Total candidates: {n_sampling_rounds * current_batch.size(0)}")

        all_permuted_tensors = []
        all_costs = []
        all_sequences = []
        with torch.no_grad():
            for round_idx in range(n_sampling_rounds):
                # Generate permutations for current batch
                sequences, _, n_dims_out = dim_perm_model(current_batch, sample=True)
                 
                # Apply all permutations in batch
                permuted_batch = apply_permutation_batched(current_batch, sequences[:, :n_dims])
                
                # Compute costs for all permuted tensors
                costs = compute_loss(permuted_batch, identity_batch)
                
                all_permuted_tensors.append(permuted_batch)
                all_costs.append(costs)
                all_sequences.append(sequences)
            
            # Concatenate all candidates
            all_permuted_tensors = torch.cat(all_permuted_tensors, dim=0)  # [n_sampling_rounds * batch_size, 2, 2, ..., 2]
            all_costs = torch.cat(all_costs, dim=0)  # [n_sampling_rounds * batch_size]
            all_sequences = torch.cat(all_sequences, dim=0)
            
            # Select top batch_size tensors with lowest costs
            top_k_indices = torch.topk(all_costs, k=batch_size, largest=False).indices
            current_batch = all_permuted_tensors[top_k_indices]  # [batch_size, 2, 2, ..., 2]
            top_costs = all_costs[top_k_indices]
            top_sequences = all_sequences[top_k_indices]
            
            # Best tensor for visualization and tracking
            best_idx_in_batch = top_costs.argmin()
            best_tensor_after_perm = current_batch[best_idx_in_batch]
            best_cost_after_perm = top_costs[best_idx_in_batch].item()
            best_permutation = top_sequences[best_idx_in_batch]
        
        print(f"  Best permutation {best_permutation}")
        print(f"  Selected top {batch_size} tensors")
        print(f"  Best cost: {best_cost_after_perm:.4f}")
        print(f"  Worst in top-{batch_size}: {top_costs.max().item():.4f}")
        print(f"  Mean of top-{batch_size}: {top_costs.mean().item():.4f}")
        print(f"  Improvement: {(initial_cost - best_cost_after_perm) / initial_cost * 100:.1f}%")
        
        cost_history.append(best_cost_after_perm)
        
        plot_tensor_heatmap(
            best_tensor_after_perm,
            f'After Dim Perm (Iter {outer_iter + 1})\nBest Cost: {best_cost_after_perm:.4f}',
            save_path=f'{plot_dir}/training_tensor',
            iteration=outer_iter + 1,
            phase='after_dimperm'
        )
        plot_tensor_flattened(
            best_tensor_after_perm,
            f'After Dim Perm (Iter {outer_iter + 1})\nBest Cost: {best_cost_after_perm:.4f}',
            save_path=f'{plot_dir}/training_tensor_flat',
            iteration=outer_iter + 1,
            phase='after_dimperm'
        )
        
        print(f"\n--- Iteration {outer_iter + 1} Summary ---")
        print(f"  Initial cost: {initial_cost:.4f}")
        print(f"  Current best cost: {best_cost_after_perm:.4f}")
        print(f"  Total improvement: {(initial_cost - best_cost_after_perm) / initial_cost * 100:.1f}%")
    
    # Save best tensor from final batch
    final_costs = compute_loss(current_batch, identity_batch)
    best_final_idx = final_costs.argmin()
    best_final_tensor = current_batch[best_final_idx]
    
    save_tensor_to_hdf5(
        best_final_tensor,
        filepath=f'results/final_tensor_{n_dims}.h5',
        dataset_name='final_tensor'
    )
    
    # ===== Training Summary =====
    print("\n" + "="*70)
    print("=== Training Summary ===")
    print("="*70)
    
    print(f"\nCost progression (best in batch):")
    for i, cost in enumerate(cost_history):
        if i == 0:
            print(f"  Initial: {cost:.4f}")
        else:
            print(f"  After iteration {i}: {cost:.4f}")
    
    final_improvement = (initial_cost - cost_history[-1]) / initial_cost * 100
    print(f"\nFinal improvement on best tensor: {final_improvement:.1f}%")
    
    print(f"\nFinal batch statistics:")
    print(f"  Best cost: {final_costs.min().item():.4f}")
    print(f"  Worst cost: {final_costs.max().item():.4f}")
    print(f"  Mean cost: {final_costs.mean().item():.4f}")
    print(f"  Std cost: {final_costs.std().item():.4f}")


if __name__ == "__main__":
    main()