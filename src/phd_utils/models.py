import logging
logger = logging.getLogger(__name__)

import inspect
from typing import Type


import torch


class SimpleNNModel(torch.nn.Module):
    def __init__(self,
                 input_size: int,
                 output_size: int,
                 layer_sizes: list[int],
                 activation: Type[torch.nn.Module],
                 dropout: float|None
                 ):
        """Feedforward regression network. Pass layer_sizes=[] for a direct 
        linear input-to-output model with no hidden layers."""
        super(SimpleNNModel, self).__init__()
        self._validate_input(input_size, output_size, layer_sizes, activation, dropout)

        self.layers = torch.nn.ModuleList()
        
        # Combine input, hidden, and output sizes into one list for easier layer creation
        layer_sizes = [input_size] + layer_sizes + [output_size] 

        for i in range(len(layer_sizes) - 1):
            self.layers.append(torch.nn.Linear(layer_sizes[i], layer_sizes[i + 1]))

        self.activation = activation()
        self.squeeze_output = (output_size == 1) # Flag to indicate if output should be squeezed. Squeezing avoids shape mismatch in loss functions
        
        if dropout is not None:
            self.dropout = torch.nn.Dropout(dropout)
        else:
            self.dropout = None

    def forward(self, x):
        for layer in self.layers[:-1]: # Iterate and apply activation through the layers
            x = layer(x)
            x = self.activation(x)
            if self.dropout is not None:
                x = self.dropout(x)

        x = self.layers[-1](x) # No activation on the output layer for regression

        if self.squeeze_output: # If output is a single value, flatten the output
            x = x.squeeze(-1)

        return x
    
    def _validate_input(self, input_size, output_size, layer_sizes, activation, dropout):
        if input_size <= 0:
            raise ValueError("input_size must be a positive integer")
        if output_size <= 0:
            raise ValueError("output_size must be a positive integer")
        if not isinstance(layer_sizes, list):
            raise TypeError("layer_sizes must be a list of integers")
        if any(size <= 0 for size in layer_sizes):
            raise ValueError("All layer sizes must be positive integers")
        if not inspect.isclass(activation) or not issubclass(activation, torch.nn.Module):
            raise TypeError("activation must be a subclass of torch.nn.Module")
        if dropout is not None:
            if not (0 <= dropout < 1):
                raise ValueError("dropout must be between 0 and 1, or None for no dropout")


