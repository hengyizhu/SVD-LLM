def register():
    from svdllm_vllm_plugin import svd_quant  # noqa: F401
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "SVDLlamaForCausalLM",
        "svdllm_vllm_plugin.modeling_svd_llama:SVDLlamaForCausalLM",
    )
