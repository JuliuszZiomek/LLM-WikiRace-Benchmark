from LLM_wikirace.llm_inference_engine_local import LocalvLLMInferenceEngine
from LLM_wikirace.game_engine import WikiRaceEngine
from LLM_wikirace.game_engine import GameState
from LLM_wikirace.logger import Logger


class BatchLocalLLMClient:

    def __init__(self, game_engine: WikiRaceEngine,
                    inference_engine: LocalvLLMInferenceEngine, 
                    batch_size: int = 10):
        """
        Run the wikirace game loop using a local vLLM client. The code runs synchronously, however the 
        llm inference step is batched and runs multiple games at the same time. This reduces the number of
        calls to the LLM and results in playing more games efficiently. 

        Implementation:

        There is a queue of waiting jobs that contains the list of initial states for each game. There is a queue
        of jobs that are currently being processed, as games finish and drop out of the processing queue, jobs are added
        from the waiting queue. 

        Args:
            game_engine: The game engine to use.
            inference_engine: The inference engine to use.
            batch_size: The batch size to use.
        """

        self.game_engine = game_engine
        self.inference_engine = inference_engine
        self.batch_size = batch_size

    def _setup_wait_and_processing_queues(self, game_kwargs_list:list[dict], logger: Logger):

        waiting_queue = game_kwargs_list
        processing_queue = []

        for _ in range(self.batch_size):

            if len(waiting_queue) == 0:
                break
            else:
                new_game_kwargs = waiting_queue.pop(0)
                new_init_game_state = self.game_engine.initialize_game(
                    **new_game_kwargs
                )
                logger.log_game_info(game_state=new_init_game_state)
                processing_queue.append(new_init_game_state)

        return waiting_queue, processing_queue

    def run(self, game_kwargs_list: list[dict], logger: Logger):
        """
        TODO: Write up details here...
        """

        waiting_queue, processing_queue = self._setup_wait_and_processing_queues(game_kwargs_list, logger)


        while len(processing_queue) > 0:
            
            # Create the batch query / interact with the LLM inference step
            print(f"[BATCH LOCAL LLM CLIENT] Batch querying the LLM with {len(processing_queue)} games...")
            print(f"[BATCH LOCAL LLM CLIENT] Processing queue: {[game_state.game_id for game_state in processing_queue]}")
            llm_choices, llm_raw_answers, usages, game_states = self.inference_engine.batch_ask_for_choice(processing_queue)

            # Process the results using the game engine
            updated_game_states = []
            for i, game_state in enumerate(game_states):

                # Log the step, options and LLM choice before generating the next game state
                logger.log_step(game_state=game_state,
                llm_choice=llm_choices[i],
                llm_raw_answer=llm_raw_answers[i],
                token_usage=usages[i])

                updated_game_state = self.game_engine.step(game_state, llm_choices[i])
                updated_game_states.append(updated_game_state)
            
            # Update the processing queue with games to continue + sort finished games
            processing_queue = list()
            for updated_game_state in updated_game_states:
                if updated_game_state.is_in_progress():
                    processing_queue.append(updated_game_state)
                else:
                    if updated_game_state.is_failed():
                        print(f"[RESULT PROCESSOR] Game ID:{updated_game_state.game_id} failed with message: {updated_game_state.fail_message}")
                    else:
                        print(f"[RESULT PROCESSOR] Game ID:{updated_game_state.game_id} completed with status: {updated_game_state.status}")
                    
                    logger.log_completion(game_state=updated_game_state)

            if len(processing_queue) < self.batch_size:
                for i in range(self.batch_size - len(processing_queue)):
                    if len(waiting_queue) > 0:
                        new_game_kwargs = waiting_queue.pop(0)
                        new_init_game_state = self.game_engine.initialize_game(
                            **new_game_kwargs
                        )
                        logger.log_game_info(game_state=new_init_game_state)
                        processing_queue.append(new_init_game_state)
                    else:
                        break
