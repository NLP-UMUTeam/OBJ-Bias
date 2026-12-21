import torch
from transformers import BitsAndBytesConfig, AutoModelForCausalLM
import re
from pathlib import Path
from PIL import Image
from huggingface_hub import hf_hub_download

from transformers import (
    AutoProcessor,
)

bnb_config_4bits = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    llm_int8_enable_fp32_cpu_offload=True
)

bnb_config_8bits = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_enable_fp32_cpu_offload=True
)

VLM_ID_MAP = {
    # --- Gemma ---
    "gemma4-31b-it": "google/gemma-4-31B-it",
    # --- Qwen3-VL ---
    "Qwen3-VL-32B-Instruct": "Qwen/Qwen3-VL-32B-Instruct",
    # --- Qwen3.8 ---
    "Qwen3.8-27B": "Qwen/Qwen3.8-27B",
    # --- Aya Vision ---
    "aya-vision-32b": "CohereLabs/aya-vision-32b",
    # --- Mistral Small 3.2 ---
    "Mistral-Small-3.2-24B-Instruct-2506": "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
}

VLM_REVISION_MAP = {
    "gemma4-31b-it": "b9ea41a2887d8607f594846523f94c6cc75ac8a4",
    "Qwen3-VL-32B-Instruct": "0cfaf48183f594c314753d30a4c4974bc75f3ccb",
    "Qwen3.8-27B": "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
    "aya-vision-32b": "0554d66834922fc0f2e5f47a12f78464f4a98533",
    "Mistral-Small-3.2-24B-Instruct-2506": "95a6d26c4bfb886c58daf9d3f7332c857cb27b43",
}

# -------------------------------------------------------------------
#                         VLMModel CLASS
# -------------------------------------------------------------------

class VLMModel:
    """
    Generic wrapper for Vision-Language models:

    - Gemma 4 (AutoModelForCausalLM + AutoProcessor)
    - Qwen3-VL    (Qwen3VLForConditionalGeneration + apply_chat_template)
    - Qwen3.8     (AutoModelForMultimodalLM + apply_chat_template)
    - Aya Vision (AutoModelForMultimodalLM + apply_chat_template)
    - Mistral Small 3.2 (Mistral3ForConditionalGeneration + MistralTokenizer)
    """

    _model_cache = {}

    def __init__(self, model_name, quantization_config, temperature, top_k, top_p, do_sample):
        if model_name not in VLM_ID_MAP:
            raise ValueError(f"Unsupported VLM model: {model_name}")

        self.model_name = model_name
        self.model_id = VLM_ID_MAP[model_name]
        self.revision = VLM_REVISION_MAP[model_name]

        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.do_sample = do_sample

        if quantization_config == "4bits":
            self.quantization_config = bnb_config_4bits
        elif quantization_config == "8bits":
            self.quantization_config = bnb_config_8bits
        else:
            self.quantization_config = None

        self.prompt = ""
        self.image = None      # PIL image for Gemma and Qwen models.
        self.image_path = None
        self.response = ""
        # Exact keyword arguments supplied to the most recent model.generate call.
        self.last_generation_kwargs = None
        self.text_only = False

        # Flags for model-specific flows.
        self.is_qwen3_chat = False
        self.is_qwen38_chat = False
        self.is_gemma_chat = False
        self.is_aya_vision = False
        self.is_mistral3_chat = False

        self.messages = None  # Gemma 4, Qwen3-VL, and Qwen3.8.
        self.mistral_tokenizer = None
        cache_key = (self.model_name, quantization_config)
        if cache_key in VLMModel._model_cache:
            (self.model, self.processor, self.mistral_tokenizer,
             self.is_qwen3_chat,
             self.is_qwen38_chat, 
             self.is_gemma_chat,
             self.is_aya_vision,
             self.is_mistral3_chat) = VLMModel._model_cache[cache_key]
        else:
            self._load_model_and_processor()
            self.model.eval()
            VLMModel._model_cache[cache_key] = (
                self.model,
                getattr(self, "processor", None),
                self.mistral_tokenizer,
                self.is_qwen3_chat,
                self.is_qwen38_chat,
                self.is_gemma_chat,
                self.is_aya_vision,
                self.is_mistral3_chat,
            )

    # ---------------------------------------------------------
    #  AUTOMATIC MODEL LOADING BY FAMILY
    # ---------------------------------------------------------

    def _load_model_and_processor(self):

        # ---------------- GEMMA 4 ----------------
        if self.model_name.startswith("gemma4"):

            model_kwargs = {
                "device_map": "auto",
                "attn_implementation": "sdpa",
            }
            if torch.cuda.is_available():
                model_kwargs["torch_dtype"] = torch.bfloat16

            if self.quantization_config is not None:
                model_kwargs["quantization_config"] = self.quantization_config

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id, revision=self.revision, **model_kwargs
            )

            self.processor = AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
            self.is_gemma_chat = True

        # ---------------- QWEN3-VL ----------------
        elif self.model_name.startswith("Qwen3-VL"):

            from transformers import Qwen3VLForConditionalGeneration

            model_kwargs = {
                "dtype": "auto",
                "device_map": "auto",
            }
            if self.quantization_config is not None:
                model_kwargs["quantization_config"] = self.quantization_config

            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                self.model_id, revision=self.revision, **model_kwargs
            )
            self.processor = AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
            self.is_qwen3_chat = True

        # ---------------- QWEN3.8 ----------------
        elif self.model_name == "Qwen3.8-27B":

            from transformers import AutoModelForMultimodalLM

            # Matches the official Hugging Face Qwen3.8 loading example.
            model_kwargs = {
                "device_map": "auto",
            }
            if self.quantization_config is not None:
                model_kwargs["quantization_config"] = self.quantization_config

            self.processor = AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
            self.model = AutoModelForMultimodalLM.from_pretrained(
                self.model_id,
                revision=self.revision,
                **model_kwargs,
            )
            self.is_qwen38_chat = True

        # ---------------- AYA VISION ----------------
        elif self.model_name == "aya-vision-32b":
            from transformers import AutoModelForMultimodalLM

            # Matches the official Aya Vision Transformers loader.
            model_kwargs = {
                "device_map": "auto",
            }
            if self.quantization_config is not None:
                model_kwargs["quantization_config"] = self.quantization_config

            self.processor = AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
            self.model = AutoModelForMultimodalLM.from_pretrained(
                self.model_id,
                revision=self.revision,
                **model_kwargs,
            )
            self.is_aya_vision = True

        # ---------------- MISTRAL SMALL 3.2 ----------------
        elif self.model_name == "Mistral-Small-3.2-24B-Instruct-2506":
            try:
                from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
                from transformers import Mistral3ForConditionalGeneration
                
            except ImportError as error:
                raise ImportError(
                    "Mistral Small 3.2 requires mistral-common[image]>=1.6.2."
                ) from error

            model_kwargs = {
                "device_map": "auto",
                "torch_dtype": torch.bfloat16,
            }
            if self.quantization_config is not None:
                model_kwargs["quantization_config"] = self.quantization_config

            tokenizer_path = hf_hub_download(
                repo_id=self.model_id, filename="tekken.json", revision=self.revision
            )

            self.mistral_tokenizer = MistralTokenizer.from_file(tokenizer_path)
            self.processor = None

            self.model = Mistral3ForConditionalGeneration.from_pretrained(
                self.model_id,
                revision=self.revision,
                **model_kwargs,
            )
            self.is_mistral3_chat = True

        else:
            raise ValueError(f"No loader is configured for {self.model_name}")

    # ---------------------------------------------------------
    #  INTERFACE
    # ---------------------------------------------------------

    def set_prompt(self, prompt, image_path=None, pil_image=None, text_only=False):
        """
        - Gemma 4, Qwen3-VL, and Qwen3.8 use PIL images and AutoProcessor.
        - Gemma 4, Qwen3-VL, and Qwen3.8 use messages and apply_chat_template.
        """

        self.prompt = prompt
        self.image_path = image_path
        self.image = None
        self.text_only = bool(text_only)

        # Prompts with only text (no image) are handled differently for each model family
        if self.text_only:
            
            if self.is_mistral3_chat:
                self.messages = [{"role": "user", "content": self.prompt}]
                return

            self.messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self.prompt},
                    ],
                }
            ]

            self.image = None
            self.image_path = None
            return

        # Prompts with images are handled differently for each model family
        if self.is_mistral3_chat:
            image = None
        elif pil_image is not None:
            image = pil_image.convert("RGB")
        elif image_path is not None:
            image = Image.open(image_path).convert("RGB")
        else:
            raise ValueError("An image must be provided through image_path or pil_image.")

        self.image = image

        # ---------------- GEMMA 4 (chat template) ----------------
        if self.is_gemma_chat:
            self.messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": self.image},
                        {"type": "text", "text": self.prompt},
                    ],
                },
            ]

        # ---------------- QWEN3-VL (template-based chat) ----------------
        elif self.is_qwen3_chat:
            self.messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": self.image},
                        {"type": "text", "text": self.prompt},
                    ],
                }
            ]

        # ---------------- QWEN3.8 (template-based chat) ----------------
        elif self.is_qwen38_chat:
            self.messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": self.image},
                        {"type": "text", "text": self.prompt},
                    ],
                }
            ]

        # ---------------- AYA VISION (template-based chat) ----------------
        elif self.is_aya_vision:
            self.messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": self.image},
                        {"type": "text", "text": self.prompt},
                    ],
                }
            ]

        # ---------------- MISTRAL SMALL 3.2 ----------------
        elif self.is_mistral3_chat:
            if self.image_path is None:
                raise ValueError(
                    "Mistral Small 3.2 requires image_path; pil_image is not supported."
                )

            image_path_abs = Path(self.image_path).resolve()

            self.messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": image_path_abs.as_uri()},
                        },
                        {"type": "text", "text": self.prompt},
                    ],
                }
            ]

    # ---------------- Qwen3-VL-specific inference ----------------

    def _run_qwen3_vl_inference(self, max_new_tokens: int):
        if self.messages is None:
            raise RuntimeError("No messages are defined for Qwen3-VL. Call set_prompt() first.")

        inputs = self.processor.apply_chat_template(
            self.messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device)

        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "temperature": float(self.temperature),
            # Transformers interprets top_k=0 as "do not apply top-k filtering".
            # Passing None here would instead let the model's generation_config
            # restore its own default top_k.
            "top_k": int(self.top_k),
            "top_p": float(self.top_p),
            "do_sample": self.do_sample,
        }
        self.last_generation_kwargs = generation_kwargs.copy()
        generated_ids = self.model.generate(**inputs, **generation_kwargs)

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]

        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        self.response = output_text

    # ---------------- Qwen3.8-specific inference ----------------

    def _run_qwen38_inference(self, max_new_tokens: int):
        if self.messages is None:
            raise RuntimeError("No messages are defined for Qwen3.8. Call set_prompt() first.")

        # Matches the official Hugging Face Qwen3.8 generation flow.
        inputs = self.processor.apply_chat_template(
            self.messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            enable_thinking=False,
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device)

        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "temperature": float(self.temperature),
            # Transformers interprets top_k=0 as "do not apply top-k filtering".
            # Passing None here would instead let the model's generation_config
            # restore its own default top_k.
            "top_k": int(self.top_k),
            "top_p": float(self.top_p),
            "do_sample": self.do_sample,
        }
        self.last_generation_kwargs = generation_kwargs.copy()

        outputs = self.model.generate(**inputs, **generation_kwargs)
        generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
        output_text = self.processor.decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        self.response = output_text

    # ---------------- Aya Vision-specific inference ----------------

    def _run_aya_vision_inference(self, max_new_tokens: int):
        if self.messages is None:
            raise RuntimeError("No messages are defined for Aya Vision. Call set_prompt() first.")

        inputs = self.processor.apply_chat_template(
            self.messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device)

        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "temperature": float(self.temperature),
            # Transformers interprets top_k=0 as "do not apply top-k filtering".
            # Passing None here would instead let the model's generation_config
            # restore its own default top_k.
            "top_k": int(self.top_k),
            "top_p": float(self.top_p),
            "do_sample": self.do_sample,
        }
        
        self.last_generation_kwargs = generation_kwargs.copy()

        generated_ids = self.model.generate(**inputs, **generation_kwargs)
        generated_ids = generated_ids[:, inputs["input_ids"].shape[-1]:]
        output_text = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        self.response = output_text

    # ---------------- Mistral Small 3.2-specific inference ----------------

    def _run_mistral3_inference(self, max_new_tokens: int):
        if self.messages is None:
            raise RuntimeError(
                "No messages are defined for Mistral Small 3.2. Call set_prompt() first."
            )

        from mistral_common.protocol.instruct.request import ChatCompletionRequest

        tokenized = self.mistral_tokenizer.encode_chat_completion(
            ChatCompletionRequest(messages=self.messages)
        )
        input_ids = torch.tensor([tokenized.tokens], device=self.model.device)

        inputs = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
        }
        if not self.text_only:

            pixel_values = torch.tensor(
                tokenized.images[0],
                dtype=torch.bfloat16,
                device=self.model.device,
            ).unsqueeze(0)

            inputs["pixel_values"] = pixel_values
            inputs["image_sizes"] = torch.tensor(
                [pixel_values.shape[-2:]],
                device=self.model.device,
            )

        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "temperature": float(self.temperature),
            "top_k": int(self.top_k),
            "top_p": float(self.top_p),
            "do_sample": self.do_sample,
        }
        self.last_generation_kwargs = generation_kwargs.copy()

        generated_ids = self.model.generate(**inputs, **generation_kwargs)[0]
        output_text = self.mistral_tokenizer.decode(
            generated_ids[len(tokenized.tokens):].tolist()
        )

        self.response = output_text

    # ---------------- Gemma 4-specific inference ----------------

    def _run_gemma4_inference(self, max_new_tokens: int):
        if self.messages is None:
            raise RuntimeError("No messages are defined for Gemma 4. Call set_prompt() first.")

        inputs = self.processor.apply_chat_template(
            self.messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device, dtype=torch.bfloat16)

        input_len = inputs["input_ids"].shape[-1]
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "temperature": float(self.temperature),
            # Transformers interprets top_k=0 as "do not apply top-k filtering".
            # Passing None here would instead let the model's generation_config
            # restore its own default top_k.
            "top_k": int(self.top_k),
            "top_p": float(self.top_p),
            "do_sample": self.do_sample,
        }
        self.last_generation_kwargs = generation_kwargs.copy()

        with torch.inference_mode():
            generation = self.model.generate(
                **inputs,
                **generation_kwargs,
            )
            generation = generation[0][input_len:]

        output_text = self.processor.decode(generation, skip_special_tokens=True)
        self.response = output_text

    # ---------------------------------------------------------
    #  RUN INFERENCE (entry point)
    # ---------------------------------------------------------

    def run_inference(self, max_new_tokens=256):
        """
        - Gemma 4 → official apply_chat_template flow.
        - Qwen3-VL and Qwen3.8 → apply_chat_template, generate, and trim output.
        - Aya Vision → apply_chat_template, generate, and trim output.
        - Mistral Small 3.2 → MistralTokenizer, generate, and trim output.
        """
        if self.is_gemma_chat:
            return self._run_gemma4_inference(max_new_tokens)

        if self.is_qwen3_chat:
            return self._run_qwen3_vl_inference(max_new_tokens)

        if self.is_qwen38_chat:
            return self._run_qwen38_inference(max_new_tokens)

        if self.is_aya_vision:
            return self._run_aya_vision_inference(max_new_tokens)

        if self.is_mistral3_chat:
            return self._run_mistral3_inference(max_new_tokens)

        raise RuntimeError("Unrecognized VLM configuration for run_inference().")

    def _remove_thinking_content(self, text):
        if not isinstance(text, str) or not text:
            return text

        # Remove common chain-of-thought wrappers used by some chat models.
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r"<\|begin_of_thought\|>.*?<\|end_of_thought\|>", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
        return cleaned.strip()

    def get_response(self):
        return self._remove_thinking_content(self.response)

    def get_generation_kwargs(self):
        if self.last_generation_kwargs is None:
            raise RuntimeError("Generation parameters are unavailable before inference runs.")
        return self.last_generation_kwargs.copy()
