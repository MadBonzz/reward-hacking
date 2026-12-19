"""Local, eight-token Llama fixtures shared by the CPU integration tests."""

from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
    set_seed,
)


def tokenizer(extra_tokens, *, padding_side):
    words = ["[PAD]", "[EOS]", "[UNK]", "solve", "a", "b", *extra_tokens]
    backend = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]",
        unk_token="[UNK]", padding_side=padding_side,
    )


def base():
    set_seed(11)
    config = LlamaConfig(
        vocab_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
        pad_token_id=0, eos_token_id=1,
    )
    return LlamaForCausalLM(config)


def with_lora(target_modules):
    adapter = LoraConfig(r=2, lora_alpha=4, target_modules=target_modules, task_type="CAUSAL_LM")
    return get_peft_model(base(), adapter)
