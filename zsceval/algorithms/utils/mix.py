import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models

from .util import init

# Box CNN keys with channels-last layout (H, W, C), e.g. Overcooked lossless grid.
_HWC_CNN_KEYS = frozenset({"rgb", "depth", "image", "occupy_image", "grid"})
# Box CNN keys with channels-first layout (C, H, W), e.g. Habitat-style maps.
_CHW_CNN_KEYS = frozenset(
    {
        "global_map",
        "local_map",
        "global_obs",
        "local_obs",
        "global_merge_obs",
        "local_merge_obs",
        "trace_image",
        "global_merge_goal",
        "gt_map",
        "vector_cnn",
    }
)


def _is_hwc_cnn_key(key, key_shape):
    """Return True when a 3D Box observation should be interpreted as (H, W, C)."""
    if key in _HWC_CNN_KEYS:
        return True
    if key in _CHW_CNN_KEYS:
        return False
    if len(key_shape) != 3:
        raise NotImplementedError(
            f"CNN key {key} has unsupported shape {key_shape}. Expected 3D shape (H, W, C) or (C, H, W)."
        )
    channels_first, height, width = key_shape
    # Habitat-style tensors: channel dim is smallest and listed first.
    if channels_first <= 64 and channels_first < height and channels_first < width:
        return False
    return True


def _cnn_channels_and_spatial(key, key_shape):
    """Return (n_channels, spatial_hw) for Conv2d inputs in NCHW layout."""
    key_shape = tuple(key_shape)
    if _is_hwc_cnn_key(key, key_shape):
        return int(key_shape[2]), np.array(key_shape[:2], dtype=np.float32)
    return int(key_shape[0]), np.array(key_shape[1:3], dtype=np.float32)


class Flatten(nn.Module):
    def forward(self, x):
        return x.reshape(x.size(0), -1)


class MIXBase(nn.Module):
    def __init__(self, args, obs_shape, cnn_layers_params=None):
        super().__init__()

        self._use_orthogonal = args.use_orthogonal
        self._activation_id = args.activation_id
        self._use_maxpool2d = args.use_maxpool2d
        self.hidden_size = args.hidden_size
        self.mlp_hidden_size = args.mlp_hidden_size
        self.use_resnet = args.use_resnet
        self.use_original_size = args.use_original_size
        self.pretrained_global_resnet = args.pretrained_global_resnet
        self.use_film = getattr(args, 'use_film', False)  # FiLM architecture support
        self.cnn_keys = []
        self.local_cnn_keys = []
        self.embed_keys = []  # Discrete embedding keys (e.g., orientation)
        self.continuous_embed_keys = []  # ShufanContinuous embedding keys (e.g., lambda, w)
        self.mlp_keys = []
        self.n_cnn_input = 0
        self.n_embed_input = 0
        self.n_continuous_embed_input = 0 # Shufan: input dimension for continuous embedding
        self.n_mlp_input = 0
        
        # FiLM-related attributes
        self.cnn_blocks = None  # Will be nn.ModuleList of CNN blocks
        self.cnn_flatten = None  # Flatten layer
        self.cnn_fc = None  # Final fully connected layer
        self.channel_sizes = []  # Output channels for each CNN block (for FiLM)
        self.condition_encoder = None  # Condition encoder for FiLM

        self.router_keys = []  # Keys used only for routing (e.g. head_id), not fed to backbone
        for key in obs_shape:
            if key == "head_id":
                self.router_keys.append(key)
                continue  # head_id not fed to backbone; policy uses it to select expert head
            if obs_shape[key].__class__.__name__ == "Box":
                key_obs_shape = obs_shape[key].shape
                if len(key_obs_shape) == 3:
                    # 3D shape (H, W, C) or (C, H, W) - use CNN
                    # Check if it's a local observation based on key name, otherwise treat as global CNN
                    if key in ["local_obs", "local_merge_obs"]:
                        self.local_cnn_keys.append(key)
                    else:
                        # Automatically handle any Box with 3D shape as CNN input
                        self.cnn_keys.append(key)
                #Shufan: add continuous embeddings for lambda and w
                elif len(key_obs_shape) == 2:
                    # 2D shape - treat as MLP input (flatten to 1D)
                    self.mlp_keys.append(key)
                elif len(key_obs_shape) == 1:
                    # 1D shape - check if it needs embedding or MLP
                    if "orientation" in key.lower():
                        # Discrete embedding (for integer indices)
                        self.embed_keys.append(key)
                    elif key.lower() == "w":
                        # Continuous embedding for preference weights w
                        self.continuous_embed_keys.append(key)
                    else:
                        self.mlp_keys.append(key)
                else:
                    # 0D or other - treat as MLP input
                    self.mlp_keys.append(key)
            else:
                raise NotImplementedError(f"Unsupported observation space type: {obs_shape[key].__class__.__name__} for key {key}")
            #--Shufan: add continuous embeddings for lambda and w
        if len(self.cnn_keys) > 0:
            if self.use_resnet:
                self.cnn = self._build_resnet_model(obs_shape, self.cnn_keys, self.hidden_size)
            else:
                if self.use_original_size:
                    cnn_layers_params = "32,7,1,1 64,5,1,1 128,3,1,1 64,3,1,1 32,3,1,1"
                # Build CNN with modular blocks (for FiLM support)
                if self.use_film:
                    cnn_components = self._build_cnn_model_modular(
                        obs_shape,
                        self.cnn_keys,
                        cnn_layers_params,
                        self.hidden_size,
                        self._use_orthogonal,
                        self._activation_id,
                    )
                    self.cnn_blocks = cnn_components['blocks']
                    self.cnn_flatten = cnn_components['flatten']
                    self.cnn_fc = cnn_components['fc']
                    # Build condition encoder for FiLM
                    # Note: continuous_embed_keys should contain 'w' for FiLM to work
                    if len(self.continuous_embed_keys) > 0:
                        # Calculate n_continuous_embed_input if not already calculated
                        if self.n_continuous_embed_input == 0:
                            for key in self.continuous_embed_keys:
                                self.n_continuous_embed_input += np.prod(obs_shape[key].shape)
                        self.condition_encoder = self._build_condition_encoder()
                    else:
                        raise ValueError("use_film=True requires continuous_embed_keys (w) to be present in observation space")
                else:
                    # Backward compatibility: use Sequential
                    self.cnn = self._build_cnn_model(
                        obs_shape,
                        self.cnn_keys,
                        cnn_layers_params,
                        self.hidden_size,
                        self._use_orthogonal,
                        self._activation_id,
                    )
      
        if len(self.local_cnn_keys) > 0:
            if self.use_resnet:
                self.local_cnn = self._build_resnet_model(obs_shape, self.local_cnn_keys, self.hidden_size)
            else:
                self.local_cnn = self._build_cnn_model(
                    obs_shape,
                    self.local_cnn_keys,
                    cnn_layers_params,
                    self.hidden_size,
                    self._use_orthogonal,
                    self._activation_id,
                )

        if len(self.embed_keys) > 0:
            self.embed = self._build_embed_model(obs_shape)

        #Shufan: add continuous embeddings model construction--
        if len(self.continuous_embed_keys) > 0:
            self.continuous_embed = self._build_continuous_embed_model(obs_shape)
        #--Shufan: add continuous embeddings input construction
        if len(self.mlp_keys) > 0:
            self.mlp = self._build_mlp_model(
                obs_shape,
                self.mlp_hidden_size,
                self._use_orthogonal,
                self._activation_id,
            )

    def forward(self, x):
        out_x = x
        if len(self.cnn_keys) > 0:
            cnn_input = self._build_cnn_input(x, self.cnn_keys)
            if self.use_film and self.cnn_blocks is not None:
                # Use FiLM architecture
                cnn_x = self._forward_cnn_with_film(cnn_input, x)
            else:
                # Backward compatibility: use Sequential
                cnn_x = self.cnn(cnn_input)
            out_x = cnn_x

        if len(self.local_cnn_keys) > 0:
            local_cnn_input = self._build_cnn_input(x, self.local_cnn_keys)
            local_cnn_x = self.local_cnn(local_cnn_input)
            out_x = torch.cat([out_x, local_cnn_x], dim=1)

        if len(self.embed_keys) > 0:
            embed_input = self._build_embed_input(x)
            embed_x = self.embed(embed_input.long()).view(embed_input.size(0), -1)
            out_x = torch.cat([out_x, embed_x], dim=1)

        #Shufan: add method to use continuous embeddings
        # Note: When using FiLM, we don't concatenate w and lambda embeddings
        # They are used to generate FiLM parameters instead
        if len(self.continuous_embed_keys) > 0 and not self.use_film:
            continuous_embed_input = self._build_continuous_embed_input(x)
            continuous_embed_x = self.continuous_embed(continuous_embed_input)
            out_x = torch.cat([out_x, continuous_embed_x], dim=1)
        #--Shufan: add method to use continuous embeddings
        
        if len(self.mlp_keys) > 0:
            mlp_input = self._build_mlp_input(x)
            mlp_x = self.mlp(mlp_input).view(mlp_input.size(0), -1)
            out_x = torch.cat([out_x, mlp_x], dim=1)  # ! wrong

        return out_x

    def _build_resnet_model(self, obs_shape, cnn_keys, hidden_size):
        n_cnn_input = 0
        for key in cnn_keys:
            key_shape = obs_shape[key].shape
            n_channels, _ = _cnn_channels_and_spatial(key, key_shape)
            n_cnn_input += n_channels

        cnn_layers = [nn.Conv2d(int(n_cnn_input), 64, kernel_size=7, stride=2, padding=3, bias=False)]
        resnet = models.resnet18(pretrained=self.pretrained_global_resnet)
        cnn_layers += list(resnet.children())[1:-1]
        cnn_layers += [Flatten(), nn.Linear(resnet.fc.in_features, hidden_size)]

        return nn.Sequential(*cnn_layers)

    def _build_cnn_model(
        self,
        obs_shape,
        cnn_keys,
        cnn_layers_params,
        hidden_size,
        use_orthogonal,
        activation_id,
    ):
        if cnn_layers_params is None:
            cnn_layers_params = [(32, 8, 4, 0), (64, 4, 2, 0), (64, 3, 1, 0)]
        else:

            def _convert(params):
                output = []
                for l in params.split(" "):
                    output.append(tuple(map(int, l.split(","))))
                return output

            cnn_layers_params = _convert(cnn_layers_params)

        active_func = [nn.Tanh(), nn.ReLU(), nn.LeakyReLU(), nn.ELU()][activation_id]
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]
        gain = nn.init.calculate_gain(["tanh", "relu", "leaky_relu", "leaky_relu"][activation_id])

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=gain)

        n_cnn_input = 0
        for key in cnn_keys:
            key_shape = obs_shape[key].shape
            n_channels, spatial_dims = _cnn_channels_and_spatial(key, key_shape)
            n_cnn_input += n_channels
            cnn_dims = spatial_dims

        cnn_layers = []
        prev_out_channels = None
        for i, (out_channels, kernel_size, stride, padding) in enumerate(cnn_layers_params):
            if self._use_maxpool2d and i != len(cnn_layers_params) - 1:
                cnn_layers.append(nn.MaxPool2d(2))

            if i == 0:
                in_channels = n_cnn_input
            else:
                in_channels = prev_out_channels

            cnn_layers.append(
                init_(
                    nn.Conv2d(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        kernel_size=kernel_size,
                        stride=stride,
                        padding=padding,
                    )
                )
            )
            # if i != len(cnn_layers_params) - 1:
            cnn_layers.append(active_func)
            prev_out_channels = out_channels

        for i, (_, kernel_size, stride, padding) in enumerate(cnn_layers_params):
            if self._use_maxpool2d and i != len(cnn_layers_params) - 1:
                cnn_dims = self._maxpool_output_dim(
                    dimension=cnn_dims,
                    dilation=np.array([1, 1], dtype=np.float32),
                    kernel_size=np.array([2, 2], dtype=np.float32),
                    stride=np.array([2, 2], dtype=np.float32),
                )
            cnn_dims = self._cnn_output_dim(
                dimension=cnn_dims,
                padding=np.array([padding, padding], dtype=np.float32),
                dilation=np.array([1, 1], dtype=np.float32),
                kernel_size=np.array([kernel_size, kernel_size], dtype=np.float32),
                stride=np.array([stride, stride], dtype=np.float32),
            )

        if (cnn_layers_params[-1][0] * cnn_dims[0] * cnn_dims[1]) > 20000:
            cnn_layers += [
                Flatten(),
                init_(nn.Linear(cnn_layers_params[-1][0] * cnn_dims[0] * cnn_dims[1], 2048)),
                active_func,
                nn.LayerNorm(2048),
                init_(nn.Linear(2048, hidden_size)),
                active_func,
                nn.LayerNorm(hidden_size),
            ]
        else:
            cnn_layers += [
                Flatten(),
                init_(
                    nn.Linear(
                        cnn_layers_params[-1][0] * cnn_dims[0] * cnn_dims[1],
                        hidden_size,
                    )
                ),
                active_func,
                nn.LayerNorm(hidden_size),
            ]
        return nn.Sequential(*cnn_layers)

    def _build_embed_model(self, obs_shape):
        self.embed_dim = 0
        for key in self.embed_keys:
            self.n_embed_input = 72
            self.n_embed_output = 8
            self.embed_dim += np.prod(obs_shape[key].shape)

        return nn.Embedding(self.n_embed_input, self.n_embed_output)

    #Shufan: build continuous embeddings model--
    def _build_continuous_embed_model(self, obs_shape):
        """
        Build embedding model for continuous values (lambda, w).
        Uses a small MLP to embed continuous values, giving them more influence.
        """
        active_func = [nn.Tanh(), nn.ReLU(), nn.LeakyReLU(), nn.ELU()][self._activation_id]
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]
        gain = nn.init.calculate_gain(["tanh", "relu", "leaky_relu", "leaky_relu"][self._activation_id])

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=gain)

        # Calculate total input dimension
        for key in self.continuous_embed_keys:
            self.n_continuous_embed_input += np.prod(obs_shape[key].shape)

        # Use a small MLP to embed continuous values
        # This gives lambda and w more expressive power
        embed_layers = [
            init_(nn.Linear(self.n_continuous_embed_input, self.mlp_hidden_size)),
            active_func,
            nn.LayerNorm(self.mlp_hidden_size),
            init_(nn.Linear(self.mlp_hidden_size, self.hidden_size)),
            active_func,
            nn.LayerNorm(self.hidden_size),
        ]

        return nn.Sequential(*embed_layers)

    def _build_continuous_embed_input(self, obs):
        """
        Build input for continuous embedding (lambda, w).
        Concatenates all continuous embedding keys.
        """
        continuous_embed_input = []
        for key in self.continuous_embed_keys:
            # Flatten the input to (batch, features)
            continuous_embed_input.append(obs[key].view(obs[key].size(0), -1))

        continuous_embed_input = torch.cat(continuous_embed_input, dim=1)
        return continuous_embed_input
        #--#Shufan: build continuous embeddings model

    def _build_mlp_model(self, obs_shape, hidden_size, use_orthogonal, activation_id):
        active_func = [nn.Tanh(), nn.ReLU(), nn.LeakyReLU(), nn.ELU()][activation_id]
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]
        gain = nn.init.calculate_gain(["tanh", "relu", "leaky_relu", "leaky_relu"][activation_id])

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=gain)

        for key in self.mlp_keys:
            self.n_mlp_input += np.prod(obs_shape[key].shape)

        return nn.Sequential(
            init_(nn.Linear(self.n_mlp_input, hidden_size)),
            active_func,
            nn.LayerNorm(hidden_size),
        )

    def _maxpool_output_dim(self, dimension, dilation, kernel_size, stride):
        """Calculates the output height and width based on the input
        height and width to the convolution layer.
        ref: https://pytorch.org/docs/master/nn.html#torch.nn.Conv2d
        """
        assert len(dimension) == 2
        out_dimension = []
        for i in range(len(dimension)):
            out_dimension.append(
                int(np.floor(((dimension[i] - dilation[i] * (kernel_size[i] - 1) - 1) / stride[i]) + 1))
            )
        return tuple(out_dimension)

    def _cnn_output_dim(self, dimension, padding, dilation, kernel_size, stride):
        """Calculates the output height and width based on the input
        height and width to the convolution layer.
        ref: https://pytorch.org/docs/master/nn.html#torch.nn.Conv2d
        """
        assert len(dimension) == 2
        out_dimension = []
        for i in range(len(dimension)):
            out_dimension.append(
                int(
                    np.floor(((dimension[i] + 2 * padding[i] - dilation[i] * (kernel_size[i] - 1) - 1) / stride[i]) + 1)
                )
            )
        return tuple(out_dimension)

    def _build_cnn_input(self, obs, cnn_keys):
        cnn_input = []

        for key in cnn_keys:
            key_tensor = obs[key]
            key_shape = key_tensor.shape  # Shape: (batch, ...)

            if len(key_shape) == 4:
                if _is_hwc_cnn_key(key, key_shape[1:]):
                    tensor_nchw = key_tensor.permute(0, 3, 1, 2)
                else:
                    tensor_nchw = key_tensor
                if key in ["rgb", "depth", "image", "occupy_image"]:
                    tensor_nchw = tensor_nchw / 255.0
                cnn_input.append(tensor_nchw)
            elif len(key_shape) == 3:
                cnn_input.append(key_tensor.unsqueeze(1))
            else:
                raise NotImplementedError(
                    f"CNN key {key} has unsupported tensor shape {key_shape}. Expected (batch, H, W, C) or (batch, C, H, W)."
                )

        cnn_input = torch.cat(cnn_input, dim=1)
        return cnn_input

    def _build_embed_input(self, obs):
        embed_input = []
        for key in self.embed_keys:
            embed_input.append(obs[key].view(obs[key].size(0), -1))

        embed_input = torch.cat(embed_input, dim=1)
        return embed_input

    def _build_mlp_input(self, obs):
        mlp_input = []
        for key in self.mlp_keys:
            mlp_input.append(obs[key].view(obs[key].size(0), -1))

        mlp_input = torch.cat(mlp_input, dim=1)
        return mlp_input

    def _build_cnn_model_modular(
        self,
        obs_shape,
        cnn_keys,
        cnn_layers_params,
        hidden_size,
        use_orthogonal,
        activation_id,
    ):
        """
        Build CNN model with modular blocks for FiLM support.
        Returns a dictionary with 'blocks', 'flatten', 'fc', and 'sequential' keys.
        """
        if cnn_layers_params is None:
            cnn_layers_params = [(32, 8, 4, 0), (64, 4, 2, 0), (64, 3, 1, 0)]
        else:
            def _convert(params):
                output = []
                for l in params.split(" "):
                    output.append(tuple(map(int, l.split(","))))
                return output
            cnn_layers_params = _convert(cnn_layers_params)

        active_func = [nn.Tanh(), nn.ReLU(), nn.LeakyReLU(), nn.ELU()][activation_id]
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]
        gain = nn.init.calculate_gain(["tanh", "relu", "leaky_relu", "leaky_relu"][activation_id])

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=gain)

        n_cnn_input = 0
        for key in cnn_keys:
            key_shape = obs_shape[key].shape
            n_channels, spatial_dims = _cnn_channels_and_spatial(key, key_shape)
            n_cnn_input += n_channels
            cnn_dims = spatial_dims

        # Build modular CNN blocks
        blocks = nn.ModuleList()
        prev_out_channels = None
        self.channel_sizes = []  # Store output channels for each block

        for i, (out_channels, kernel_size, stride, padding) in enumerate(cnn_layers_params):
            if i == 0:
                in_channels = n_cnn_input
            else:
                in_channels = prev_out_channels

            # Create a block: Conv2d -> LayerNorm -> (FiLM will be applied here) -> Activation
            block_layers = []
            
            # MaxPool before conv if needed
            if self._use_maxpool2d and i != len(cnn_layers_params) - 1:
                block_layers.append(nn.MaxPool2d(2))
            
            # Conv2d
            block_layers.append(
                init_(nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                ))
            )
            
            # LayerNorm (for stability) - we'll use GroupNorm as it works better with spatial dims
            block_layers.append(nn.GroupNorm(1, out_channels))  # GroupNorm with 1 group = LayerNorm per channel
            
            # Activation will be applied after FiLM in forward pass
            blocks.append(nn.ModuleList(block_layers))
            self.channel_sizes.append(out_channels)
            prev_out_channels = out_channels

            # Update cnn_dims
            if self._use_maxpool2d and i != len(cnn_layers_params) - 1:
                cnn_dims = self._maxpool_output_dim(
                    dimension=cnn_dims,
                    dilation=np.array([1, 1], dtype=np.float32),
                    kernel_size=np.array([2, 2], dtype=np.float32),
                    stride=np.array([2, 2], dtype=np.float32),
                )
            cnn_dims = self._cnn_output_dim(
                dimension=cnn_dims,
                padding=np.array([padding, padding], dtype=np.float32),
                dilation=np.array([1, 1], dtype=np.float32),
                kernel_size=np.array([kernel_size, kernel_size], dtype=np.float32),
                stride=np.array([stride, stride], dtype=np.float32),
            )

        # Flatten and FC layers
        final_spatial_size = cnn_layers_params[-1][0] * cnn_dims[0] * cnn_dims[1]
        flatten = Flatten()
        
        if final_spatial_size > 20000:
            fc = nn.Sequential(
                init_(nn.Linear(final_spatial_size, 2048)),
                active_func,
                nn.LayerNorm(2048),
                init_(nn.Linear(2048, hidden_size)),
                active_func,
                nn.LayerNorm(hidden_size),
            )
        else:
            fc = nn.Sequential(
                init_(nn.Linear(final_spatial_size, hidden_size)),
                active_func,
                nn.LayerNorm(hidden_size),
            )

        # Also create sequential version for backward compatibility
        sequential_layers = []
        for block in blocks:
            sequential_layers.extend(list(block))
        # Add activation after each block
        for i in range(len(blocks)):
            if i < len(blocks) - 1:
                sequential_layers.insert(len(sequential_layers) - len(blocks) + i + 1, active_func)
        sequential_layers.append(active_func)  # After last block
        sequential_layers.append(flatten)
        sequential_layers.extend(list(fc))
        sequential = nn.Sequential(*sequential_layers)

        return {
            'blocks': blocks,
            'flatten': flatten,
            'fc': fc,
            'sequential': sequential
        }

    def _build_condition_encoder(self):
        """
        Build condition encoder that takes (w, lambda) and outputs FiLM parameters (γ, β).
        Structure: Linear(w_dim+1 -> 64) -> ReLU -> LayerNorm -> Linear(64 -> total_channels*2)
        """
        active_func = [nn.Tanh(), nn.ReLU(), nn.LeakyReLU(), nn.ELU()][self._activation_id]
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]
        gain = nn.init.calculate_gain(["tanh", "relu", "leaky_relu", "leaky_relu"][self._activation_id])

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=gain)

        # Input dimension: w_dim + 1 (for lambda)
        condition_input_dim = self.n_continuous_embed_input
        
        # Output dimension: total_channels * 2 (γ and β for each channel)
        total_channels = sum(self.channel_sizes)
        condition_output_dim = total_channels * 2

        condition_encoder = nn.Sequential(
            init_(nn.Linear(condition_input_dim, 64)),
            active_func,
            nn.LayerNorm(64),
            init_(nn.Linear(64, condition_output_dim)),
        )

        # Initialize output layer: γ near 1, β near 0
        with torch.no_grad():
            # Split the output layer into γ and β parts
            # First half: γ (should be near 1)
            # Initialize weight to small values, bias to 0.9 so output is near 1
            nn.init.normal_(condition_encoder[3].weight[:total_channels], mean=0.0, std=0.01)
            nn.init.constant_(condition_encoder[3].bias[:total_channels], 0.9)
            # Second half: β (should be near 0)
            nn.init.normal_(condition_encoder[3].weight[total_channels:], mean=0.0, std=0.01)
            nn.init.constant_(condition_encoder[3].bias[total_channels:], 0.0)

        return condition_encoder

    def _apply_film(self, features, gamma, beta):
        """
        Apply FiLM modulation: output = γ * features + β
        Args:
            features: [batch, C, H, W]
            gamma: [batch, C] -> reshaped to [batch, C, 1, 1]
            beta: [batch, C] -> reshaped to [batch, C, 1, 1]
        Returns:
            modulated_features: [batch, C, H, W]
        """
        # Reshape gamma and beta for broadcasting
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)  # [batch, C, 1, 1]
        beta = beta.unsqueeze(-1).unsqueeze(-1)   # [batch, C, 1, 1]
        return gamma * features + beta

    def _forward_cnn_with_film(self, cnn_input, obs_dict):
        """
        Forward pass through CNN with FiLM modulation.
        Args:
            cnn_input: [batch, C, H, W] - CNN input (grid)
            obs_dict: dict containing 'w' (preference weights)
        """
        # Extract w and lambda from observation
        condition_input = self._build_continuous_embed_input(obs_dict)  # [batch, w_dim + 1]
        
        # Generate FiLM parameters
        film_params = self.condition_encoder(condition_input)  # [batch, total_channels * 2]
        
        # Split into gamma and beta
        total_channels = sum(self.channel_sizes)
        gamma_all = film_params[:, :total_channels]  # [batch, total_channels]
        beta_all = film_params[:, total_channels:]   # [batch, total_channels]
        
        # Split gamma and beta for each block
        gamma_list = []
        beta_list = []
        start_idx = 0
        for channels in self.channel_sizes:
            gamma_list.append(gamma_all[:, start_idx:start_idx + channels])
            beta_list.append(beta_all[:, start_idx:start_idx + channels])
            start_idx += channels
        
        # Forward through CNN blocks with FiLM
        active_func = [nn.Tanh(), nn.ReLU(), nn.LeakyReLU(), nn.ELU()][self._activation_id]
        x = cnn_input
        
        for i, block in enumerate(self.cnn_blocks):
            block_idx = 0
            
            # Apply MaxPool if it's the first layer in the block
            if self._use_maxpool2d and i != len(self.cnn_blocks) - 1 and len(block) > 2:
                x = block[block_idx](x)  # MaxPool
                block_idx += 1
            
            # Conv2d
            x = block[block_idx](x)
            block_idx += 1
            
            # GroupNorm (works with spatial dimensions)
            x = block[block_idx](x)
            
            # Apply FiLM: γ * x + β
            x = self._apply_film(x, gamma_list[i], beta_list[i])
            
            # Apply activation
            x = active_func(x)
        
        # Flatten and FC
        x = self.cnn_flatten(x)
        x = self.cnn_fc(x)
        
        return x

    @property
    def output_size(self):
        output_size = 0
        if len(self.cnn_keys) > 0:
            output_size += self.hidden_size

        if len(self.local_cnn_keys) > 0:
            output_size += self.hidden_size

        if len(self.embed_keys) > 0:
            output_size += 8 * self.embed_dim

        if len(self.continuous_embed_keys) > 0:
            # When using FiLM, continuous embeddings are not concatenated
            if not self.use_film:
                output_size += self.hidden_size

        if len(self.mlp_keys) > 0:
            output_size += self.mlp_hidden_size
        return output_size
