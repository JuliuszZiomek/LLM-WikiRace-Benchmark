import datetime
import os
from typing import Optional
from LLM_wikirace.data_utils import load_wikigraph, load_test_pages
from LLM_wikirace.wikirace_env import get_possible_game_ids
from LLM_wikirace.llm_playable_cli_local import BatchLocalLLMClient
from LLM_wikirace.game_engine import WikiRaceEngine
from LLM_wikirace.logger import Logger
from LLM_wikirace.config import DATA_DIR


class WikiRaceEvaluator:
    def __init__(self, inference_engine, difficulty: str, game_ids: Optional[list[int]] = None, batch_size: int = 16, max_choices: int = 50, max_path_length: int = 30, seed: int = 0, wikigraph_path: Optional[str] = None, log_save_path="game_logs", custom_page_id_path: Optional[str] = None):
        self.model = inference_engine
        self.difficulty = difficulty
        possible_game_ids = get_possible_game_ids(difficulty)
        if game_ids is None:
            self.game_ids = possible_game_ids
        else:
            assert all(gid in possible_game_ids for gid in game_ids), "All game IDs must be integers."
            self.game_ids = game_ids
            
        wikigraph = load_wikigraph(wikigraph_path)

        self.current_state = None  
        self.game_engine = WikiRaceEngine(
            wikigraph,
            max_choices=max_choices,
            max_path_length=max_path_length,
            game_seed=seed
        )
        
        if custom_page_id_path is not None:
            self.test_pages = load_test_pages(custom_page_id_path)
        else:
            assert self.difficulty.lower() in ["easy", "medium", "hard"], "Difficulty must be one of easy, medium or hard"
            self.test_pages = load_test_pages(os.path.join(DATA_DIR, "splits", f"{self.difficulty.lower()}.csv"))
    
        self.game_client = BatchLocalLLMClient(game_engine=self.game_engine, inference_engine=inference_engine, batch_size=batch_size)

        self.logger = Logger(game_engine=self.game_engine,
                        inference_engine=inference_engine,
                        data_path=self.difficulty,
                        save_path=log_save_path)
        self.inference_engine = inference_engine
    
    def evaluate(self):
        game_kwargs_list = []
        start_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        for game_id in self.game_ids:

            game_kwargs = dict(
                start_timestamp=start_timestamp,
                inference_engine_name=self.inference_engine.name,
                current_page=self.test_pages[game_id][0],
                target_page=self.test_pages[game_id][1], 
                game_id=game_id
            )

            game_kwargs_list.append(game_kwargs)

        self.game_client.run(game_kwargs_list=game_kwargs_list, logger=self.logger)