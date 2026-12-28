"""LLM inference wrapper supporting Qwen 3.5, Gemma 4 / Gemma 3, and Llama models."""

import gc
import re
from typing import Dict, List, Optional, Tuple

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_THOUGHT_TAG_RE = re.compile(r"<thought>.*?</thought>", flags=re.DOTALL)
_GEMMA4_CHANNEL_RE = re.compile(r"<\|channel>thought.*?<channel\|>", flags=re.DOTALL)
_STRAY_CONTROL_RE = re.compile(
    r"(?:<\|think\|>|<\|channel>thought|<channel\|>|<turn\|>|<end_of_turn>|<\|im_end\|>)"
)


def strip_thinking(text: str) -> str:
    """Strip Qwen (<think>) and Gemma 4 (<|channel>thought...<channel|>) reasoning blocks."""
    cleaned = _THINK_TAG_RE.sub("", text)
    cleaned = _THOUGHT_TAG_RE.sub("", cleaned)
    cleaned = _GEMMA4_CHANNEL_RE.sub("", cleaned)

    # Handle truncated/unclosed thinking blocks when generation stops at max_tokens.
    for opener in ("<think>", "<thought>", "<|channel>thought"):
        if opener in cleaned:
            cleaned = cleaned.split(opener, 1)[0]

    cleaned = _STRAY_CONTROL_RE.sub("", cleaned)
    return cleaned.strip()


def apply_chat_template_non_thinking(
    tokenizer, system_prompt: str, user_prompt: str
) -> str:
    """Format a single-turn chat prompt while disabling implicit chain-of-thought modes."""
    msgs_sys = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    msgs_merged = [
        {"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}
    ]
    for msgs in (msgs_sys, msgs_merged):
        for kwargs in (
            {"enable_thinking": False, "reasoning_effort": "off"},
            {"enable_thinking": False},
            {"reasoning_effort": "off"},
            {},
        ):
            try:
                return tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, **kwargs
                )
            except Exception:
                continue
    return f"{system_prompt}\n\n{user_prompt}\n"


def _detect_text_only_mm_limits(model_name: str) -> Dict[str, int]:
    """Detect vision/audio configs on multimodal checkpoints to disable MM profiling."""
    limits: Dict[str, int] = {}
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
        model_type = str(getattr(cfg, "model_type", "")).lower()
        if hasattr(cfg, "vision_config") or any(
            k in model_type for k in ("gemma3", "gemma4", "qwen3_5", "qwen2_5_vl")
        ):
            limits["image"] = 0
        if hasattr(cfg, "audio_config") or "gemma4" in model_type:
            limits["audio"] = 0
    except Exception:
        pass
    return limits


class LLMGenerator:
    """Unified batched text generator backed by vLLM with Transformers fallback."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3.5-9B",
        use_vllm: bool = True,
        gpu_memory_utilization: float = 0.93,
        max_model_len: int = 6144,
    ) -> None:
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if not getattr(self.tokenizer, "chat_template", None):
            try:
                from transformers import AutoProcessor

                proc = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
                if getattr(proc, "chat_template", None):
                    self.tokenizer.chat_template = proc.chat_template
            except Exception:
                pass

        self._special_tokens_sorted = sorted(
            set(getattr(self.tokenizer, "all_special_tokens", []) or []),
            key=len,
            reverse=True,
        )
        self.use_vllm = False

        if use_vllm:
            try:
                from vllm import LLM, SamplingParams

                mm_limits = _detect_text_only_mm_limits(model_name)
                base_kwargs = {
                    "model": model_name,
                    "dtype": "bfloat16",
                    "max_model_len": max_model_len,
                    "gpu_memory_utilization": gpu_memory_utilization,
                    "trust_remote_code": True,
                    "enforce_eager": True,
                }
                first_kwargs = (
                    {**base_kwargs, "limit_mm_per_prompt": mm_limits}
                    if mm_limits
                    else base_kwargs
                )

                try:
                    self.llm = LLM(**first_kwargs)
                except Exception as exc:
                    err_low = str(exc).lower()
                    is_mm_compat_err = isinstance(exc, TypeError) or any(
                        k in err_low for k in ("limit_mm_per_prompt", "modality", "audio")
                    )
                    if is_mm_compat_err and mm_limits:
                        fallback_list = []
                        if "audio" in mm_limits and "image" in mm_limits:
                            fallback_list.append(
                                {**base_kwargs, "limit_mm_per_prompt": {"image": 0}}
                            )
                        fallback_list.append(base_kwargs)
                        last_exc: Optional[Exception] = exc
                        for fb_kwargs in fallback_list:
                            try:
                                self.llm = LLM(**fb_kwargs)
                                last_exc = None
                                break
                            except Exception as exc2:
                                last_exc = exc2
                        if last_exc is not None:
                            raise last_exc
                    elif any(
                        k in err_low
                        for k in (
                            "kv cache",
                            "gpu_memory_utilization",
                            "engine core",
                            "free memory",
                            "available kv cache",
                        )
                    ) and (gpu_memory_utilization < 0.95 or max_model_len > 4096):
                        retry_mem = max(gpu_memory_utilization, 0.95)
                        retry_len = min(max_model_len, 4096)
                        print(
                            f"vLLM KV cache tight at gpu_mem_util={gpu_memory_utilization}, "
                            f"retrying once with gpu_mem_util={retry_mem}, max_model_len={retry_len}..."
                        )
                        retry_kwargs = {
                            **first_kwargs,
                            "gpu_memory_utilization": retry_mem,
                            "max_model_len": retry_len,
                        }
                        self.llm = LLM(**retry_kwargs)
                    else:
                        raise

                self.SamplingParams = SamplingParams
                self.use_vllm = True
                print(f"Loaded {model_name} via vLLM.")
            except Exception as exc:
                print(f"vLLM unavailable ({exc}), falling back to Transformers.")

        if not self.use_vllm:
            import torch
            import transformers

            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
            model_loaders = [transformers.AutoModelForCausalLM]
            for attr_name in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
                cls = getattr(transformers, attr_name, None)
                if cls is not None:
                    model_loaders.append(cls)

            last_load_err: Optional[Exception] = None
            for loader_cls in model_loaders:
                try:
                    self.model = loader_cls.from_pretrained(
                        model_name,
                        torch_dtype=dtype,
                        device_map="auto",
                        trust_remote_code=True,
                    )
                    last_load_err = None
                    break
                except Exception as exc:
                    last_load_err = exc
            if last_load_err is not None:
                raise last_load_err

            self.model.eval()
            print(f"Loaded {model_name} via Transformers.")

    def count_tokens(self, text: str) -> int:
        """Return exact tokenized length without adding duplicate special tokens."""
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _decode_and_clean(self, token_ids, fallback_text: Optional[str] = None) -> str:
        """Preserve channel/thought delimiters before stripping special tokens (critical for Gemma 4)."""
        raw_with_specials = self.tokenizer.decode(token_ids, skip_special_tokens=False)
        if any(tag in raw_with_specials for tag in ("<|channel>", "<think>", "<thought>")):
            cleaned = strip_thinking(raw_with_specials)
            for tok in self._special_tokens_sorted:
                if tok:
                    cleaned = cleaned.replace(tok, "")
            return strip_thinking(cleaned)
        if fallback_text is not None:
            return strip_thinking(fallback_text)
        return strip_thinking(self.tokenizer.decode(token_ids, skip_special_tokens=True))

    def generate_batch(
        self,
        prompts: List[str],
        max_new_tokens: int = 192,
        system_prompt: Optional[str] = None,
    ) -> List[Tuple[str, int, int]]:
        """Run deterministic batch generation and return (cleaned_answer, prompt_toks, completion_toks)."""
        sys_msg = system_prompt or (
            "You are a precise knowledge-grounded QA assistant. "
            "Answer concisely and accurately based strictly on the provided context."
        )
        formatted = []
        prompt_tok_lens = []
        for prompt in prompts:
            txt = apply_chat_template_non_thinking(self.tokenizer, sys_msg, prompt)
            formatted.append(txt)
            prompt_tok_lens.append(self.count_tokens(txt))

        results: List[Tuple[str, int, int]] = []
        if self.use_vllm:
            sp = self.SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
            outs = self.llm.generate(formatted, sp)
            for out, pt in zip(outs, prompt_tok_lens):
                token_ids = out.outputs[0].token_ids
                ans = self._decode_and_clean(token_ids, fallback_text=out.outputs[0].text)
                ct = len(token_ids)
                results.append((ans, pt, ct))
        else:
            import torch

            eos_id = self.tokenizer.eos_token_id
            if isinstance(eos_id, list):
                eos_id = eos_id[0] if eos_id else None

            for txt, pt in zip(formatted, prompt_tok_lens):
                inputs = self.tokenizer(txt, return_tensors="pt").to(self.model.device)
                gen_kwargs = {
                    **inputs,
                    "max_new_tokens": max_new_tokens,
                    "do_sample": False,
                }
                if eos_id is not None:
                    gen_kwargs["pad_token_id"] = eos_id
                with torch.no_grad():
                    gen = self.model.generate(**gen_kwargs)
                new_ids = gen[0][inputs["input_ids"].shape[1] :]
                ans = self._decode_and_clean(new_ids)
                results.append((ans, pt, int(len(new_ids))))
        return results

    def close(self) -> None:
        """Release vLLM or Transformers GPU memory cleanly before subsequent GPU stages."""
        if hasattr(self, "llm"):
            try:
                engine = getattr(self.llm, "llm_engine", None)
                if engine is not None and hasattr(engine, "shutdown"):
                    engine.shutdown()
            except Exception:
                pass
            del self.llm
        if hasattr(self, "model"):
            del self.model
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
