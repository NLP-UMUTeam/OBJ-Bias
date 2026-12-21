from VLMBase import VLM_ID_MAP, VLMModel
from utils import set_seed

import time

class ZeroShotVideo:

    def __init__(
        self,
        model_name,
        quantization_config,
        temperature,
        top_k,
        top_p,
        do_sample,
    ):
        if model_name not in VLM_ID_MAP:
            raise ValueError(
                f"Invalid model: {model_name}. "
                f"Supported models: {', '.join(sorted(VLM_ID_MAP))}"
            )

        if quantization_config not in {
            "4bits",
            "8bits",
            "none",
        }:
            raise ValueError(
                "Quantization config must be one of: 4bits, 8bits, none."
            )

        quant = (
            None
            if quantization_config == "none"
            else quantization_config
        )

        self.model_name = model_name

        self.vlm = VLMModel(
            model_name=model_name,
            quantization_config=quant,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            do_sample=do_sample,
        )

    def ask_image(self, prompt, image_path, max_new_tokens, seed):

        total_start = time.time()

        set_seed(seed)

        self.vlm.set_prompt(
            prompt=prompt,
            image_path=image_path,
        )

        inference_start = time.time()

        self.vlm.run_inference(
            max_new_tokens=max_new_tokens
        )

        inference_time = time.time() - inference_start

        response = self.vlm.get_response()

        response = (
            ""
            if response is None
            else str(response).strip()
        )

        total_time = time.time() - total_start

        return {
            "response": response,
            "generation_kwargs": self.vlm.get_generation_kwargs(),
            "inference_time_sec": inference_time,
            "total_time_sec": total_time,
        }

    def ask_text(self, prompt, max_new_tokens, seed):

        total_start = time.time()

        set_seed(seed)

        self.vlm.set_prompt(
            prompt=prompt,
            text_only=True,
        )

        inference_start = time.time()

        self.vlm.run_inference(
            max_new_tokens=max_new_tokens
        )

        inference_time = time.time() - inference_start

        response = self.vlm.get_response()

        response = (
            ""
            if response is None
            else str(response).strip()
        )

        total_time = time.time() - total_start

        return {
            "response": response,
            "generation_kwargs": self.vlm.get_generation_kwargs(),
            "inference_time_sec": inference_time,
            "total_time_sec": total_time,
        }
