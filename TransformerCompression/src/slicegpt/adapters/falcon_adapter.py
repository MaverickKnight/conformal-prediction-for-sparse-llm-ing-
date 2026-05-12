# Falcon adapter for SliceGPT
# Falcon-7b uses parallel attention (attn + MLP share same layernorm input),
# LayerNorm (not RMSNorm), multi-query attention, and non-gated MLP.

import torch
from torch import FloatTensor, LongTensor, Tensor, matmul
from torch.nn import LayerNorm, Linear, Module
from transformers import PretrainedConfig, PreTrainedTokenizerBase
from transformers.models.falcon.modeling_falcon import FalconConfig, FalconDecoderLayer, FalconForCausalLM

from slicegpt.model_adapter import LayerAdapter, ModelAdapter


class CompressedFalconDecoderLayer(FalconDecoderLayer):
    """FalconDecoderLayer with shortcut_Q rotation for SliceGPT."""

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: LongTensor | None = None,
        past_key_value: tuple[Tensor] | None = None,
        output_attentions: bool | None = False,
        use_cache: bool | None = False,
        **kwargs,
    ) -> tuple:
        residual = hidden_states

        # Falcon-7b: single layernorm, parallel attn + mlp
        if hasattr(self, 'input_layernorm'):
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states = self.ln_attn(hidden_states)

        # Pass all args via kwargs to handle different transformers versions
        attn_kwargs = dict(
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_attentions=output_attentions,
            use_cache=use_cache,
            **kwargs,
        )
        # Try both old and new parameter names for past key values
        import inspect
        attn_params = inspect.signature(self.self_attention.forward).parameters
        if 'past_key_value' in attn_params:
            attn_kwargs['past_key_value'] = past_key_value
        elif 'past_key_values' in attn_params:
            attn_kwargs['past_key_values'] = past_key_value
        # Remove any None kwargs that the attention doesn't accept
        attn_kwargs = {k: v for k, v in attn_kwargs.items() if k in attn_params}

        attn_outputs = self.self_attention(hidden_states, **attn_kwargs)
        attn_output = attn_outputs[0]

        # Parallel: MLP uses same pre-norm input
        mlp_output = self.mlp(hidden_states)

        if self.attn_shortcut_Q is not None:
            rotated_residual = matmul(residual, self.attn_shortcut_Q.to(residual.device))
            hidden_states = attn_output + mlp_output + rotated_residual
        else:
            hidden_states = attn_output + mlp_output + residual

        outputs = (hidden_states,)
        if output_attentions and len(attn_outputs) > 1:
            outputs += (attn_outputs[1],)
        if use_cache and len(attn_outputs) > 2:
            outputs += (attn_outputs[-1],)
        return outputs


class FalconLayerAdapter(LayerAdapter):
    def __init__(self, layer: FalconDecoderLayer) -> None:
        super().__init__()
        self._layer = layer

    @property
    def layer(self) -> Module:
        return self._layer

    @property
    def hidden_states_args_position(self) -> int:
        return 0

    @property
    def hidden_states_output_position(self) -> int:
        return 0

    def get_first_layernorm(self) -> Module:
        if hasattr(self.layer, 'input_layernorm'):
            return self.layer.input_layernorm
        return self.layer.ln_attn

    def get_second_layernorm(self) -> Module:
        # Parallel blocks: no second layernorm
        return None

    def get_attention_inputs(self) -> list[Linear]:
        attn = self.layer.self_attention
        if hasattr(attn, 'query_key_value'):
            # Falcon-7b fused QKV
            return [attn.query_key_value]
        return [attn.q_proj, attn.k_proj, attn.v_proj]

    def get_attention_output(self) -> Linear:
        return self.layer.self_attention.dense

    def get_mlp_inputs(self) -> list[Linear]:
        return [self.layer.mlp.dense_h_to_4h]

    def get_mlp_output(self) -> Linear:
        return self.layer.mlp.dense_4h_to_h


class FalconModelAdapter(ModelAdapter):
    def __init__(self, model: FalconForCausalLM) -> None:
        super().__init__()
        self._model = model

    @property
    def model(self) -> Module:
        return self._model

    @property
    def config(self) -> PretrainedConfig:
        return self._model.config

    @property
    def config_type(self) -> type:
        return FalconConfig

    @property
    def parallel_blocks(self) -> bool:
        return True

    @property
    def seqlen(self) -> int:
        return self.config.max_position_embeddings

    @property
    def hidden_size(self) -> int:
        return self.config.hidden_size

    @property
    def should_bake_mean_into_linear(self) -> bool:
        return True

    @property
    def original_layer_type(self) -> type:
        return FalconDecoderLayer

    @property
    def original_layer_norm_type(self) -> type:
        return LayerNorm

    @property
    def layer_adapter_type(self) -> type:
        return FalconLayerAdapter

    @property
    def compressed_layer_type(self) -> type:
        return CompressedFalconDecoderLayer

    @property
    def use_cache(self) -> bool:
        return self.config.use_cache

    @use_cache.setter
    def use_cache(self, value: bool) -> None:
        self.config.use_cache = value

    def compute_output_logits(self, input_ids: Tensor) -> FloatTensor:
        return self.model(input_ids=input_ids).logits

    def convert_layer_to_compressed(self, layer: Module, layer_idx: int | None) -> Module:
        compressed_layer = self.compressed_layer_type(self.config, layer_idx).to(self.config.torch_dtype)
        compressed_layer.load_state_dict(layer.state_dict(), strict=True)
        return compressed_layer

    def get_layers(self) -> list[LayerAdapter]:
        return [self.layer_adapter_type(layer) for layer in self.model.transformer.h]

    def get_raw_layer_at(self, index: int) -> Module:
        return self.model.transformer.h[index]

    def set_raw_layer_at(self, index: int, new_layer: Module) -> None:
        self.model.transformer.h[index] = new_layer

    def get_embeddings(self) -> list[Module]:
        return [self.model.transformer.word_embeddings]

    def get_pre_head_layernorm(self) -> Module:
        return self.model.transformer.ln_f

    def get_lm_head(self) -> Linear:
        return self.model.lm_head

    def post_init(self, tokenizer: PreTrainedTokenizerBase) -> None:
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.config.pad_token_id = tokenizer.pad_token_id

    @classmethod
    def _from_pretrained(
        cls,
        model_name: str,
        model_path: str,
        *,
        dtype: torch.dtype = torch.float16,
        local_files_only: bool = False,
        token: str | bool | None = None,
    ) -> ModelAdapter | None:
        if not model_name.startswith("tiiuae/falcon"):
            return None

        model = FalconForCausalLM.from_pretrained(
            model_path, torch_dtype=dtype, token=token, local_files_only=local_files_only
        )
        model.config.torch_dtype = dtype
        return FalconModelAdapter(model)

    @classmethod
    def _from_uninitialized(
        cls,
        model_name: str,
        model_path: str,
        *,
        dtype: torch.dtype = torch.float16,
        local_files_only: bool = False,
        token: str | bool | None = None,
    ) -> ModelAdapter | None:
        if not model_name.startswith("tiiuae/falcon"):
            return None

        class UninitializedFalconForCausalLM(FalconForCausalLM):
            def _init_weights(self, _) -> None:
                pass

        config = FalconConfig.from_pretrained(
            model_path, torch_dtype=dtype, token=token, local_files_only=local_files_only
        )
        model = UninitializedFalconForCausalLM(config)
        model = model.to(dtype=dtype)
        return FalconModelAdapter(model)

