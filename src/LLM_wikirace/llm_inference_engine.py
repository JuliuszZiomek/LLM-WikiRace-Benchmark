import re
import time
from typing import Tuple, Optional
import numpy as np
import LLM_wikirace.prompts as prompts
from openai import AsyncOpenAI
import asyncio
from LLM_wikirace.game_engine import GameState
import time
import yaml


class LLMInferenceEngine:
    """
    Base class for LLM inference engines.
    """
    def __init__(self, model_name: str, model_seed: int, no_revisit_prompt: bool = False):
        self.model_name = model_name
        self.model_seed = model_seed
        self.rng = np.random.default_rng(model_seed)
        self.no_revisit_prompt = no_revisit_prompt

    @property
    def name(self) -> str:
        return self.model_name.split('/')[-1]
    
    def ask_for_choice(self, game_state: GameState) -> Tuple[int, str, dict, GameState]:
        raise NotImplementedError("This method should be implemented by subclasses.")
    
    def batch_ask_for_choice(self, game_states: list[GameState]) -> list[Tuple[int, str, dict, GameState]]:
        raise NotImplementedError("This method should be implemented by subclasses.")


class AsyncOpenAILLMInferenceEngine(LLMInferenceEngine):
    """
    This class implements the Asynchronous OpenAI API for LLM inference.
    """

    def __init__(
        self, 
        model_name: str, 
        model_seed: int, 
        reasoning_effort: Optional[str] = None, 
        verbose: bool = True, 
        job_timeout: float = 600, 
        provider_url: Optional[str] = None, 
        key_file: Optional[str] = None, 
        additional_request_param_file: Optional[str] = None,
        max_tokens: int = 10000,
        no_revisit_prompt: bool = False
    ):
        '''
        LLMInferenceEngine initializes the LLM inference engine with the specified model and seed.
        Args:
            model (str): The name of the LLM model to use (e.g., "gpt-4o-mini").
            model_seed (int): Seed for the random number generator to ensure reproducibility.
        Raises:
            FileNotFoundError: If the OpenAI API key file is not found.
        '''
        try:
            with open(key_file or "openai_key.txt", "r") as key_file:
                key = key_file.read().strip()
        except FileNotFoundError:
            raise FileNotFoundError("Please provide your OpenAI API key in 'openai_key.txt'.")
        
        self.client = AsyncOpenAI(api_key=key, base_url=provider_url)
        self.model_name = model_name
        self.model_seed = model_seed
        self.job_timeout = job_timeout
        self.rng = np.random.default_rng(model_seed)
        self.model = model_name
        self.verbose = verbose
        self.reasoning_effort = reasoning_effort

        self.additional_request_params = {}
        if additional_request_param_file is not None:
            self.additional_request_params = yaml.load(open(additional_request_param_file), Loader=yaml.FullLoader)

        if self.reasoning_effort is not None:
            self.additional_request_params["reasoning_effort"] = self.reasoning_effort

        self.max_tokens = max_tokens
        self.no_revisit_prompt = no_revisit_prompt


    @property
    def name(self) -> str:
        """
        Returns the name of the LLM inference engine.
        """

        if self.reasoning_effort is not None:
            output = f"{self.model_name}-{self.reasoning_effort}"
        else:
            output = self.model_name
        return output
        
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

    async def llm_inference_task(self, game_state: GameState) -> Tuple[int, str, dict, GameState]:
        """
        This task interfaces with the LLM and plays the game...
        """

        if self.verbose:
            print(f"[ASYNC OPENAI LLM INFERENCE ENGINE] asking for choice for game ID: {game_state.game_id}")
            print("[ASYNC OPENAI LLM INFERENCE ENGINE] llm_inference_task: started ...")

        current_title = game_state.current_page
        target_title = game_state.target_page
        neighbors = game_state.available_choices
        history = game_state.history

        if self.verbose:
            print("[ASYNC OPENAI LLM INFERENCE ENGINE] llm_inference_task: getting prompt ...")

        messages=prompts.get_wikigame_prompt_message(
            current_title=current_title,
            target_title=target_title,
            neighbors=neighbors,
            history=history,
            no_revisit_prompt=self.no_revisit_prompt,
        )

        if self.verbose:
            print("[ASYNC OPENAI LLM INFERENCE ENGINE] llm_inference_task: getting response ...")

        start_time = time.time()
        response = await self.client.chat.completions.create(model=self.model,
            messages=messages,
            temperature=1.0,
            max_completion_tokens=self.max_tokens,
            seed=self.rng.integers(0, 2**31 - 1).item(),
            timeout=self.job_timeout,
            **self.additional_request_params
        )

        end_time = time.time()
        inference_time = end_time - start_time

        if self.verbose:
            print("[ASYNC OPENAI LLM INFERENCE ENGINE] llm_inference_task: response received ...")

        # GPT-5 does just return the "number", I went looking for more details here but didn't fine any...
        raw_answer = response.choices[0].message.content.strip()

        usage = {
            "prompt_tokens":  response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
            "inference_time": inference_time
        }
        
        answer = self.parse_answer(raw_answer, neighbors)
        
        if hasattr(response.choices[0].message, "reasoning") and response.choices[0].message.reasoning is not None:
            raw_answer += "\n reasoning: " + response.choices[0].message.reasoning.strip()

        return answer, raw_answer, usage, game_state
    
    def ask_for_choice(self, game_state: GameState) -> Tuple[int, str, dict, GameState]:
        """
        This function interfaces with the LLM and plays the game...
        """
        loop = asyncio.get_event_loop()
        return loop.run_until_complete(self.llm_inference_task(game_state))
