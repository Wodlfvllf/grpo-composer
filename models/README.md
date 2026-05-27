# Local Model Checkpoints

Place local reward models that should not be committed here.

Posterior-GRPO's default thinking reward model path is:

```text
models/posterior_thinking_reward/
```

The directory should contain a Hugging Face sequence-classification model and tokenizer, for example:

```text
models/posterior_thinking_reward/config.json
models/posterior_thinking_reward/model.safetensors
models/posterior_thinking_reward/tokenizer.json
```

You can override this path with:

```yaml
custom_reward_function:
  reward_kwargs:
    thinking_model_dir: /path/to/model
```

or set `POSTERIOR_THINKING_MODEL_DIR` in the environment.