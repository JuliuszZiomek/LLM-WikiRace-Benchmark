import re
import time
from typing import Tuple, Optional
import numpy as np
import LLM_wikirace.prompts as prompts
from transformers import PreTrainedTokenizerFast, AutoTokenizer
from vllm import LLM, SamplingParams
from LLM_wikirace.game_engine import GameState
from LLM_wikirace.llm_inference_engine import LLMInferenceEngine
import time
import os


class LocalvLLMInferenceEngine(LLMInferenceEngine):
    """
    This class implements a local LLM inference engine using vLLM.
    """
    def __init__(self, model_name: str,
                 model_seed: int,
                 gpu_utilization: float,
                 max_model_len: int,
                 sampling_temp: float,
                 top_p: float,
                 tensor_parallel_size: int,
                 cache_dir: str,
                 no_revisit_prompt: bool = False
                 ):
        """
        Initializes the local LLM inference engine.
        Args:
            model_name: The name of the model to use.
            model_seed: The seed for the random number generator.
            gpu_utilization: The GPU utilization for the local inference engine.
            max_model_len: The maximum model context length for local inference engine.
            sampling_temp: The sampling temperature for LLM decoding.
            top_p: The top-p (nucleus) sampling parameter for LLM decoding.
        """

        # INSERT_YOUR_CODE
        if not cache_dir or not isinstance(cache_dir, str) or not os.path.isdir(cache_dir):
            raise ValueError(f"Provided cache_dir '{cache_dir}' is not a valid directory path. Please ensure that CACHE_DIR is set correctly and the directory exists.")

        self.tokenizer, self.model, self.sampling_params = self._init_model_and_tokenizer(model_name,
                                                                                    gpu_utilization,
                                                                                    max_model_len,
                                                                                    sampling_temp,
                                                                                    top_p,
                                                                                    tensor_parallel_size,
                                                                                    cache_dir)
        self.model_seed = model_seed
        self.rng = np.random.default_rng(model_seed)
        self.model_name = model_name
        self.no_revisit_prompt = no_revisit_prompt

    @property
    def name(self) -> str:
        """
        Returns the name of the LLM inference engine.
        """
        # Split on '/' and take the last element
        return self.model_name.split('/')[-1]

    def _init_model_and_tokenizer(self, model_name:str,
                                 gpu_utilization: float,
                                 max_model_len: int,
                                 sampling_temp: float,
                                 top_p: float,
                                 tensor_parallel_size: int,
                                 cache_dir: Optional[str] = None) -> Tuple[PreTrainedTokenizerFast, LLM, SamplingParams]:
        """
        Initializes the model and tokenizer for the local LLM inference engine.
        Args:
            model (str): The name of the model to use.
            gpu_utilization: The GPU utilization for the local inference engine.
            max_model_len: The maximum model context length for local inference engine.
            sampling_temp: The sampling temperature for LLM decoding.
            top_p: The top-p (nucleus) sampling parameter for LLM decoding.
            cache_dir (Optional[str]): The cache directory for the local inference engine, if None use the standard huggingface directory.
        Returns:
            Tuple[PreTrainedTokenizerFast, AutoModelForCausalLM]: The tokenizer and model.
        """

        print("Initializing Tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, cache_dir=cache_dir, trust_remote_code=True, padding_side="left"
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        print("Initializing vLLM model...")
        model = LLM(
            model=model_name,
            trust_remote_code=True,
            tensor_parallel_size=tensor_parallel_size,  # Adjust based on available GPUs
            gpu_memory_utilization=gpu_utilization,
            dtype="bfloat16",
            max_model_len=max_model_len,
            download_dir=cache_dir,
        )

        print("Initializing sampling params...")
        # Get stop token IDs dynamically from tokenizer
        stop_token_ids = tokenizer.eos_token_id
        sampling_params = SamplingParams(
            temperature=sampling_temp,
            top_p=top_p,
            max_tokens=10000,
            stop_token_ids=[stop_token_ids]
        )

        print("Initializing Tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, cache_dir=cache_dir, trust_remote_code=True, padding_side="left"
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        return tokenizer, model, sampling_params

    def parse_answer(self, answer: str, neighbors: list[str]) -> int:
        """
        Parse the LLM's answer to extract the index of the chosen link.
        Args:
            answer (str): The raw answer from the LLM.
            neighbors (list[str]): List of available links on the current page.
        Returns:
            int: The index of the chosen link, or a fallback choice if parsing fails.
        
        """
        # Try to find the last valid number in the response
        numbers = re.findall(r'\b\d+\b', answer)
        for num in reversed(numbers):
            choice = int(num)
            if 0 <= choice < len(neighbors):
                return choice

        # If no valid number, try to find the last neighbor mentioned in the response
        mentioned_neighbors = sorted(
            [neighbor for neighbor in neighbors if neighbor in answer],
            key=lambda neighbor: answer.index(neighbor)
        )
        if mentioned_neighbors:
            last_mentioned = mentioned_neighbors[-1]
            return neighbors.index(last_mentioned)

        # Fallback: choose the first neighbor
        return 0

    def batch_ask_for_choice(self, game_states: list[GameState]) -> Tuple[list[int], list[str], list[dict]]:
        """
        Ask the LLM for a choice of link to follow in the Wikipedia link game for a batch of games.
        
        Processes a batch of Wikipedia game states and queries the LLM to select a link for each game.

        Args:
            game_states (list[GameState]): 
                A list of GameState objects. Each GameState represents the current context of a Wikipedia link game,
                including the current page, target page, available neighbors, and history.

        Returns:
            llm_choices (list[int]): Indices of the chosen links (neighbor index) for each corresponding game state.
            llm_raw_answers (list[str]): The raw answer strings returned from the LLM for each game state.
            llm_usage_stats (list[dict]): Usage statistics per call (e.g., token counts, etc.) for each LLM invocation.
            game_states (list[GameState]): The input list of game states (to allow for consistent mapping/ordering).
        """
        
        batch_messages = [prompts.get_wikigame_prompt_message(
            current_title=game_state.current_page,
            target_title=game_state.target_page,
            neighbors=game_state.available_choices,
            history=game_state.history,
            no_revisit_prompt=self.no_revisit_prompt
        ) for game_state in game_states]

        formatted_messages = self.tokenizer.apply_chat_template(
            batch_messages, tokenize=False, add_generation_prompt=True
        )

        self.sampling_params.seed = self.rng.integers(0, 2**31 - 1).item()

        # Record the start time for batch inference
        start_time = time.time()
        
        outputs = self.model.generate(
            formatted_messages,
            sampling_params=self.sampling_params,
        )
        
        # Record the end time and calculate inference time
        end_time = time.time()
        inference_time = end_time - start_time

        raw_answers = [output.outputs[0].text for output in outputs]

        # Find the max completion tokens for the batch:
        max_completion_tokens = max([len(output.outputs[0].token_ids) for output in outputs])
        max_total_tokens = max([len(output.prompt_token_ids) + len(output.outputs[0].token_ids) for output in outputs])

        usages = [{
            "prompt_tokens":  len(output.prompt_token_ids),
            "completion_tokens": len(output.outputs[0].token_ids),
            "total_tokens": len(output.prompt_token_ids) + len(output.outputs[0].token_ids),
            "batch_max_completion_tokens": max_completion_tokens,
            "batch_max_total_tokens": max_total_tokens,
            "batch_inference_time": inference_time
        } for output in outputs]

        all_neighbors = [game_state.available_choices for game_state in game_states]
        llm_choices = [self.parse_answer(answer, neighbors) for answer, neighbors in zip(raw_answers, all_neighbors)]

        return llm_choices, raw_answers, usages, game_states
    
    def ask_for_choice(self, game_state: GameState) -> Tuple[int, str, dict, GameState]:
        """
        This function interfaces with the LLM and plays the game...
        """

        llm_choice, llm_raw_answer, llm_usage, _ = self.batch_ask_for_choice([game_state])

        return llm_choice[0], llm_raw_answer[0], llm_usage[0], game_state