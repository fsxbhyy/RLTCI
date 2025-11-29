import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from typing import Callable, Tuple, Dict, Optional, Union, List
import random

class FunctionLibrary:
    """Library with separate train and test function sets"""
    
    @staticmethod
    def get_train_functions():
        """First 5 function types for training"""
        return [
            # ('Circular', lambda: FunctionLibrary.create_circular(
            #     gamma=random.uniform(0.02, 0.1),
            #     r=random.uniform(0.5, 1.0)
            # )),
            ('Lorentzian', lambda: FunctionLibrary.create_lorentzian(
                gamma=random.uniform(0.02, 0.1),
                r=random.uniform(0.5, 1.0)
            )),
            # ('Circular', lambda: FunctionLibrary.create_circular(
            #     gamma=random.uniform(0.02, 0.1),
            #     r=random.uniform(0.5, 1.0)
            # )),
            # ('Polynomial', lambda: FunctionLibrary.create_polynomial(
            #     coeffs={
            #         'x2': random.uniform(-1, 1),
            #         'y2': random.uniform(-1, 1),
            #         'xy': random.uniform(-1, 1),
            #         'x': random.uniform(-0.5, 0.5),
            #         'y': random.uniform(-0.5, 0.5)
            #     }
            # )),
            # ('Sinusoidal', lambda: FunctionLibrary.create_sinusoidal(
            #     freq_x=random.uniform(1, 5),
            #     freq_y=random.uniform(1, 5),
            #     phase_x=random.uniform(0, 2*np.pi),
            #     phase_y=random.uniform(0, 2*np.pi)
            # )),
            # ('Mexican Hat', lambda: FunctionLibrary.create_mexican_hat(
            #     sigma=random.uniform(0.2, 0.5)
            # ))
        ]
    
    @staticmethod
    def get_test_functions():
        """Last 5 function types for testing generalization"""
        return [
            ('Exponential Decay', lambda: FunctionLibrary.create_exponential_decay(
                decay_x=random.uniform(1, 3),
                decay_y=random.uniform(1, 3)
            )),
            ('Rational', lambda: FunctionLibrary.create_rational(
                p=random.randint(1, 3),
                q=random.randint(1, 3),
                epsilon=random.uniform(0.05, 0.2)
            )),
            ('Checkerboard', lambda: FunctionLibrary.create_checkerboard(
                n_checks=random.randint(2, 8)
            )),
            ('Abs Difference', lambda: FunctionLibrary.create_abs_difference(
                power=random.uniform(1.0, 2.5)
            )),
            ('Multi-Gaussian', lambda: FunctionLibrary.create_multi_gaussian(
                centers=[(random.uniform(-0.7, 0.7), random.uniform(-0.7, 0.7)) 
                         for _ in range(random.randint(2, 4))],
                sigmas=[random.uniform(0.1, 0.3) for _ in range(random.randint(2, 4))],
                weights=[random.uniform(0.5, 1.5) for _ in range(random.randint(2, 4))]
            ))
        ]
    
    # Include all the create_* methods from before
    @staticmethod
    def create_lorentzian(gamma=0.05, r=0.8, xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0, curvature=0.0):
        def func(x, y):
            # Normalize x to [0, 1] range
            x_norm = (x - xmin) / (xmax - xmin)
            
            # Use x_norm * (1 - x_norm) which is 0 at both ends and max at 0.5
            # This creates a curved centerline that passes through the corners
            y_center = x + curvature * x_norm * (1 - x_norm) * (ymax - ymin)
            
            # Calculate distance from the point (x, y) to the curved centerline
            distance = y - y_center
            
            denominator = gamma*gamma + distance**2
            return gamma / denominator
        return func, "Lorentzian"
    @staticmethod
    def create_circular(gamma=0.05, r=0.8, xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0):
        def func(x, y):
            r_squared = x*x + y*y
            denominator = gamma*gamma + (r_squared - r*r)**2
            return gamma / denominator
        return func, "Circular"
    @staticmethod
    def create_gaussian(sigma_x=0.3, sigma_y=0.3, x0=0.0, y0=0.0, xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0):
        def func(x, y):
            return torch.exp(-((x - x0)**2 / (2 * sigma_x**2) + (y - y0)**2 / (2 * sigma_y**2)))
        return func, "Gaussian"
    
    @staticmethod
    def create_polynomial(coeffs=None, xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0):
        if coeffs is None:
            coeffs = {'x2': 1.0, 'y2': 1.0, 'xy': 0.5, 'x': 0.0, 'y': 0.0}
        def func(x, y):
            return (coeffs.get('x2', 0) * x**2 + 
                   coeffs.get('y2', 0) * y**2 + 
                   coeffs.get('xy', 0) * x * y +
                   coeffs.get('x', 0) * x + 
                   coeffs.get('y', 0) * y +
                   coeffs.get('const', 0))
        return func, "Polynomial"
    
    @staticmethod
    def create_sinusoidal(freq_x=3.0, freq_y=3.0, phase_x=0.0, phase_y=0.0, xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0):
        def func(x, y):
            return torch.sin(freq_x * x + phase_x) * torch.cos(freq_y * y + phase_y)
        return func, "Sinusoidal"
    
    @staticmethod
    def create_mexican_hat(sigma=0.3, xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0):
        def func(x, y):
            r2 = x**2 + y**2
            normalized_r2 = r2 / (sigma**2)
            return (1 - normalized_r2) * torch.exp(-normalized_r2 / 2)
        return func, "Mexican Hat"
    
    @staticmethod
    def create_exponential_decay(decay_x=2.0, decay_y=2.0, xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0):
        def func(x, y):
            return torch.exp(-decay_x * torch.abs(x) - decay_y * torch.abs(y))
        return func, "Exponential Decay"
    
    @staticmethod
    def create_rational(p=2, q=2, epsilon=0.1, xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0):
        def func(x, y):
            numerator = 1 + x**p
            denominator = epsilon + y**q + x**2
            return numerator / denominator
        return func, "Rational"
    
    @staticmethod
    def create_checkerboard(n_checks=4, xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0):
        def func(x, y):
            x_normalized = (x - xmin) / (xmax - xmin)
            y_normalized = (y - ymin) / (ymax - ymin)
            x_check = torch.floor(x_normalized * n_checks).int()
            y_check = torch.floor(y_normalized * n_checks).int()
            return ((x_check + y_check) % 2).float()
        return func, "Checkerboard"
    
    @staticmethod
    def create_abs_difference(power=1.5, xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0):
        def func(x, y):
            return 1.0 / (1.0 + torch.abs(x - y)**power)
        return func, "Abs Difference"
    
    @staticmethod
    def create_multi_gaussian(centers=None, sigmas=None, weights=None, xmin=-1.0, xmax=1.0, ymin=-1.0, ymax=1.0):
        if centers is None:
            centers = [(-0.5, -0.5), (0.5, 0.5), (0.0, 0.0)]
        if sigmas is None:
            sigmas = [0.2, 0.2, 0.3]
        if weights is None:
            weights = [1.0, 0.8, 1.2]
        
        def func(x, y):
            result = torch.zeros_like(x)
            for (cx, cy), sigma, weight in zip(centers, sigmas, weights):
                result += weight * torch.exp(-((x - cx)**2 + (y - cy)**2) / (2 * sigma**2))
            return result
        return func, "Multi-Gaussian"
    
# Keep all utility functions from original code
def create_quantics_tensor_from_function(
    func_2d: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    R: int = 8,
    xmin: float = -1.0,
    xmax: float = 1.0,
    ymin: float = -1.0,
    ymax: float = 1.0,
    device: torch.device = None
) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Create quantics-based tensor function from any 2D function.
    
    Args:
        func_2d: A function that takes (x, y) tensors and returns values
        R: Resolution parameter (grid size = 2^R)
        xmin, xmax, ymin, ymax: Domain bounds
        device: Torch device
    
    Returns:
        Quantics function that maps binary indices to function values
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    grid_size = 2 ** R
    xs = torch.linspace(xmin, xmax, grid_size, device=device)
    ys = torch.linspace(ymin, ymax, grid_size, device=device)
    
    def quantics_function(indices: torch.Tensor) -> torch.Tensor:
        if indices.dim() == 1:
            indices = indices.unsqueeze(0)
        
        batch_size = indices.shape[0]
        results = torch.zeros(batch_size, device=device)
        
        for i in range(batch_size):
            ind = indices[i]
            x_bits = ind[:R]
            y_bits = ind[R:]
            
            x_idx = int((x_bits * (2 ** torch.arange(R-1, -1, -1, device=device))).sum().item())
            y_idx = int((y_bits * (2 ** torch.arange(R-1, -1, -1, device=device))).sum().item())
            
            x = xs[x_idx]
            y = ys[y_idx]
            
            results[i] = func_2d(x, y)
        
        return results
    
    return quantics_function


def create_diverse_function_batch(batch_size: int, R: int = 8, device=None) -> List[Callable]:
    """
    Create a batch of diverse quantics functions from different 2D functions.
    
    Args:
        batch_size: Number of functions to create
        R: Resolution parameter
        device: Torch device
    
    Returns:
        List of quantics functions and their names
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    function_creators = [
        # Lorentzian with varying parameters
        lambda: FunctionLibrary.create_lorentzian(
            gamma=random.uniform(0.02, 0.1),
            r=random.uniform(0.5, 1.0)
        ),
        # Gaussians with varying spread and position
        lambda: FunctionLibrary.create_gaussian(
            sigma_x=random.uniform(0.1, 0.5),
            sigma_y=random.uniform(0.1, 0.5),
            x0=random.uniform(-0.5, 0.5),
            y0=random.uniform(-0.5, 0.5)
        ),
        # Polynomials with random coefficients
        lambda: FunctionLibrary.create_polynomial(
            coeffs={
                'x2': random.uniform(-1, 1),
                'y2': random.uniform(-1, 1),
                'xy': random.uniform(-1, 1),
                'x': random.uniform(-0.5, 0.5),
                'y': random.uniform(-0.5, 0.5)
            }
        ),
        # Sinusoidal with varying frequencies
        lambda: FunctionLibrary.create_sinusoidal(
            freq_x=random.uniform(1, 5),
            freq_y=random.uniform(1, 5),
            phase_x=random.uniform(0, 2*np.pi),
            phase_y=random.uniform(0, 2*np.pi)
        ),
        # Mexican hat with varying width
        lambda: FunctionLibrary.create_mexican_hat(
            sigma=random.uniform(0.2, 0.5)
        ),
        # Exponential decay with varying rates
        lambda: FunctionLibrary.create_exponential_decay(
            decay_x=random.uniform(1, 3),
            decay_y=random.uniform(1, 3)
        ),
        # Rational functions
        lambda: FunctionLibrary.create_rational(
            p=random.randint(1, 3),
            q=random.randint(1, 3),
            epsilon=random.uniform(0.05, 0.2)
        ),
        # Checkerboard with varying resolution
        lambda: FunctionLibrary.create_checkerboard(
            n_checks=random.randint(2, 8)
        ),
        # Absolute difference
        lambda: FunctionLibrary.create_abs_difference(
            power=random.uniform(1.0, 2.5)
        ),
        # Multi-Gaussian
        lambda: FunctionLibrary.create_multi_gaussian(
            centers=[(random.uniform(-0.7, 0.7), random.uniform(-0.7, 0.7)) 
                     for _ in range(random.randint(2, 4))],
            sigmas=[random.uniform(0.1, 0.3) for _ in range(random.randint(2, 4))],
            weights=[random.uniform(0.5, 1.5) for _ in range(random.randint(2, 4))]
        )
    ]
    
    quantics_functions = []
    function_names = []
    
    for _ in range(batch_size):
        # Randomly select a function creator
        creator = random.choice(function_creators)
        func_2d, name = creator()
        
        # Create quantics function from this 2D function
        quantics_func = create_quantics_tensor_from_function(
            func_2d, R=R, device=device
        )
        
        quantics_functions.append(quantics_func)
        function_names.append(name)
    
    return quantics_functions, function_names


def create_training_batch(batch_size: int, R: int = 8, device=None):
    """
    Create a batch of tensors from diverse functions for training.
    
    Args:
        batch_size: Number of tensors to create
        R: Resolution parameter (n_dimensions = 2*R)
        device: Torch device
    
    Returns:
        List of tensors with shape [2, 2, ..., 2] (2*R dimensions)
        List of function names for tracking
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    n_dimensions = 2 * R
    
    # Create diverse functions
    quantics_functions, function_names = create_diverse_function_batch(
        batch_size, R, device
    )
    
    # Generate tensors from each function
    tensors = []
    for quantics_func, name in zip(quantics_functions, function_names):
        tensor = compute_flattened_tensor(
            quantics_func, 
            n_dimensions, 
            device=device,
            enable_plotting=False
        )
        tensors.append(tensor)
    
    return tensors, function_names

def int_to_binary(integer: int, R: int, device: torch.device = None) -> torch.Tensor:
    """Convert integer to R-bit binary representation"""
    binary_str = format(integer, f'0{R}b')
    return torch.tensor([int(b) for b in binary_str], device=device)

def binary_to_int(binary_tensor: torch.Tensor) -> int:
    """Convert binary tensor to integer"""
    powers = torch.arange(len(binary_tensor) - 1, -1, -1, device=binary_tensor.device)
    return int((binary_tensor * (2 ** powers)).sum().item())

def flatten_to_quantics_order(matrix_2d: torch.Tensor, R: int) -> torch.Tensor:
    """Flatten 2D matrix to 1D array in quantics block order"""
    grid_size = 2 ** R
    n_elements = grid_size ** 2
    flattened = torch.zeros(n_elements, device=matrix_2d.device)
    
    for linear_idx in range(n_elements):
        binary_rep = int_to_binary(linear_idx, 2*R, matrix_2d.device)
        x_bits = binary_rep[:R]
        y_bits = binary_rep[R:]
        
        x_idx = binary_to_int(x_bits)
        y_idx = binary_to_int(y_bits)
        
        flattened[linear_idx] = matrix_2d[x_idx, y_idx]
    
    return flattened

def compute_flattened_tensor(target_function, n_dimensions: int, device: torch.device = None, 
                           max_elements: int = 2*1048576, enable_plotting: bool = False) -> torch.Tensor:
    """Compute the tensor and flatten it in quantics block order"""
    R = n_dimensions // 2
    grid_size = 2 ** R
    n_elements = grid_size ** 2
    
    if n_elements > max_elements:
        raise ValueError(f"Tensor too large: {n_elements} elements > {max_elements}")
    
    print(f"Computing {grid_size}x{grid_size} tensor (R={R})...")
    
    matrix_2d = torch.zeros((grid_size, grid_size), device=device)
    batch_size = min(256, grid_size)
    
    for i in range(0, grid_size, batch_size):
        for j in range(0, grid_size, batch_size):
            i_end = min(i + batch_size, grid_size)
            j_end = min(j + batch_size, grid_size)
            
            batch_indices = []
            for ii in range(i, i_end):
                for jj in range(j, j_end):
                    x_bits = int_to_binary(ii, R, device)
                    y_bits = int_to_binary(jj, R, device)
                    full_index = torch.cat([x_bits, y_bits])
                    batch_indices.append(full_index)
            
            if batch_indices:
                batch_tensor = torch.stack(batch_indices).to(device)
                batch_values = target_function(batch_tensor)
                
                idx = 0
                for ii in range(i, i_end):
                    for jj in range(j, j_end):
                        matrix_2d[ii, jj] = batch_values[idx]
                        idx += 1
    
    flattened_tensor = flatten_to_quantics_order(matrix_2d, R)
    return flattened_tensor.reshape([2] * n_dimensions)

def create_random_2d_function(seed=None):
    """Create a random smooth 2D function"""
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    
    # Random parameters
    gamma = np.random.uniform(0.01, 0.1)
    r = np.random.uniform(0.5, 1.0)
    xmin = np.random.uniform(-2, -0.5)
    xmax = np.random.uniform(0.5, 2)
    ymin = np.random.uniform(-2, -0.5)
    ymax = np.random.uniform(0.5, 2)
    
    return gamma, r, xmin, xmax, ymin, ymax

def create_training_batch_from_pool(batch_size: int, R: int, function_pool, device=None):
    """Create batch from specific function pool (train or test)"""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    n_dimensions = 2 * R
    tensors = []
    function_names = []
    
    for _ in range(batch_size):
        # Randomly select a function type from pool
        func_name, func_creator = random.choice(function_pool)
        func_2d, _ = func_creator()
        
        # Create quantics function
        quantics_func = create_quantics_tensor_from_function(
            func_2d, R=R, device=device
        )
        
        # Generate tensor
        tensor = compute_flattened_tensor(
            quantics_func, 
            n_dimensions, 
            device=device,
            enable_plotting=False
        )
        
        tensors.append(tensor)
        function_names.append(func_name)
    
    return tensors, function_names