import json
import os
from LLM_wikirace.game_engine import WikiRaceEngine
from LLM_wikirace.llm_inference_engine import LLMInferenceEngine
from LLM_wikirace.game_engine import GameState


class Logger:

    def __init__(self, game_engine:WikiRaceEngine, 
                        inference_engine:LLMInferenceEngine,
                        data_path: str,
                        save_path="game_logs"):
        """
        Initialize a logger to log the game states at each step. The logger should be:
        - Stateless - able to infer all the information to log the game from the game state.
        - Save games to a consistent file at each step of the game.

        The file structure will be:
            Game Logs as the first log entry i.e. game information etc...
            Game Step logs i.e. how each step of the game changes...

        Args:
            game_engine (WikiRaceEngine): The game engine instance to manage the game state.
            inference_engine (LLMInferenceEngine): The LLM inference engine to generate choices.
        """

        self.game_engine = game_engine
        self.inference_engine = inference_engine
        self.save_path = save_path
        
        # Rephrase the data_path to a filename for the game logs:
        data_path_filename = os.path.basename(os.path.normpath(data_path))
        data_path_filename = os.path.splitext(data_path_filename)[0]
        self.data_path_filename = data_path_filename

        print(f'[LOGGER] Data path filename: {self.data_path_filename}')

        
    def create_file_directory(self, game_state:GameState) -> str:
        """
        Create a file path for the game log based on the game state.

        filename = f"llm_seed_{inference_engine.model_seed}_{timestamp}.json"
        filename = os.path.join("game_logs", f"{game_engine.link_selection_method}_{game_engine.proportion_top_choices}", f"game_seed_{game_engine.seed}"

        File Structure:
        game_logs/ -> default directory for game logs.
            data_path/ -> name of the dataset you're running e.g. easy/medium/hard/
                model_name/ -> name of the model being run e.g. Llama-3.1-8B-Instruct, removes the meta-llama/ prefix
                    start_timestamp/ -> timestamp the script started running

        File Name: <start_page_id>_<target_page_id>.jsonl

        Args:
            game_state (GameState): The current game state.

        Returns:
            str: The file path for the game log.
        """

        file_path = os.path.join(self.save_path,
                                self.data_path_filename,
                                game_state.inference_engine_name,
                                'timestamp_' + game_state.start_timestamp)

        file_name = f"{str(game_state.start_page_id)}_{str(game_state.target_page_id)}.jsonl"

        return os.path.join(file_path, file_name)

    def save_dict_to_path(self, dict:dict, path:str):
        """
        Dump the dict to a new line in the jsonl file at the path.
        """

        # Ensure the file_path exists:
        # INSERT_YOUR_CODE
        os.makedirs(os.path.dirname(path), exist_ok=True)

        with open(path, "a", encoding="utf-8") as f:
            
            json.dump(dict, f, ensure_ascii=False) #indent=4)
            f.write("\n")
 

    def log_game_info(self, game_state:GameState):

        game_info = {
            "game_id": game_state.game_id,
            "game_seed": self.game_engine.game_seed,
            "model_seed": self.inference_engine.model_seed,
            "model_name": self.inference_engine.model_name,
            "max_choices": self.game_engine.max_choices,
            "max_steps": self.game_engine.max_path_length,
            "min_links": self.game_engine.min_links,
            "start_page": game_state.start_page,
            "target_page": game_state.target_page,
            "initial_best_path": game_state.initial_shortest_possible_path,
            "initial_best_path_length": len(game_state.initial_shortest_possible_path)-1,
            "random_link_prunning": self.game_engine.random_link_prunning,
            "no_revisit_prompt": self.inference_engine.no_revisit_prompt
        }

        self.save_dict_to_path(dict=game_info, path=self.create_file_directory(game_state))


    def log_step(self, game_state:GameState,
                    llm_choice: str,
                    llm_raw_answer: str,
                    token_usage: dict):
        """
        Log a step in the game.

        Args:
            game_state (GameState): The current game state.
            llm_choice (str): The choice made by the LLM.
            llm_raw_answer (str): The raw answer from the LLM.
            token_usage (dict): The token usage statistics from the LLM inference.
            inference_time (float): The time taken for the LLM inference.
        """

        step_info = {
            "step_number": game_state.step_number,
            "current_page": game_state.current_page,
            "target_page": game_state.target_page,
            "neighbors": game_state.available_choices,
            "path": game_state.history,
            "status": game_state.status,
            "llm_choice": llm_choice,
            "token_usage": token_usage,
            "llm_raw_answer": llm_raw_answer,
        }

        self.save_dict_to_path(dict=step_info, path=self.create_file_directory(game_state))

    def log_completion(self, game_state:GameState):

        completion_info = {
            "status": game_state.status,
            "fail_message": game_state.fail_message,
            "final_page": game_state.current_page,
            "path": game_state.history
        }

        self.save_dict_to_path(dict=completion_info, path=self.create_file_directory(game_state))

