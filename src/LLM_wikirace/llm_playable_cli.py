import sys
from LLM_wikirace.game_engine import WikiRaceEngine
from LLM_wikirace.llm_inference_engine import (
    AsyncOpenAILLMInferenceEngine,
    LLMInferenceEngine
)
from LLM_wikirace.game_engine import GameState
from LLM_wikirace.logger import Logger
import asyncio

async def heartbeat_task():
    """
    Heartbeat task to keep the event loop alive.
    """
    while True:
        print("[HEARTBEAT] loop alive", flush=True)
        await asyncio.sleep(0.5)

async def inspect_tasks(delay=2.0):
    await asyncio.sleep(delay)
    for t in asyncio.all_tasks():
        print("Task:", t)
        for frame in t.get_stack():
            import traceback
            traceback.print_stack(frame)

class AsyncLLMClient:

    def __init__(self, game_engine: WikiRaceEngine,
                    inference_engine: AsyncOpenAILLMInferenceEngine, # TODO: Create a base async engine for non-open AI APIs
                    num_workers: int = 4,
                    job_timeout: float = 1.0):
        
        self.game_queue = asyncio.Queue()
        self.task_queue = asyncio.Queue()
        self.result_queue = asyncio.Queue()
        self.num_workers = num_workers
        self.job_timeout = job_timeout
        self.game_engine = game_engine
        self.active_tasks = 0
        self._async_lock = asyncio.Lock()

    def add_game(self, game_kwargs: dict):
        """
        Add a new game to the game queue.

        Args:
            game_kwargs: The keyword arguments required to initialize a new game.
        
        This method enqueues the given game initialization parameters so that a new game
        can be started when a worker is available.
        """
        
        self.game_queue.put_nowait(game_kwargs)

    def add_task(self, coro):
        """
        Add a coroutine task to the task queue.

        Args:
            coro: The coroutine to be scheduled for execution by a worker.

        This method enqueues the given coroutine so that it can be picked up and executed
        by one of the worker tasks running in the background.
        """

        print(f"Adding task to task queue: {coro}")
        
        self.task_queue.put_nowait(coro)

    async def worker(self, wid: int):
        """
        Asynchronous worker coroutine that continuously processes tasks from the task queue.

        The workers process the LLM inference tasks from the task queue, the result contains,
        the llm choice, other information and the game state object that is then passed to the processor.

        The worker:
        - Waits for new tasks with a timeout (so it can check for cancellation periodically)
        - Runs each task with its own timeout (to prevent API hangs)
        - Continues running until explicitly cancelled
        """

        print(f"Worker {wid} started.")

        while True:
            try:
                # Wait for a task to appear in the queue
                coro = await asyncio.wait_for(self.task_queue.get(), timeout=self.job_timeout)

            except asyncio.TimeoutError:
                # No task arrived during this period — that's fine, just loop again
                continue
            except asyncio.CancelledError:
                print(f"[WORKER {wid}] received cancellation signal.")
                break

            async with self._async_lock:
                self.active_tasks += 1

            try:
                print(f"[WORKER {wid}] processing task {coro}")

                # Timeout applies to the *execution* of the task
                result = await asyncio.wait_for(coro, timeout=self.job_timeout)

                print(f"[WORKER {wid}] completed task for Game ID: {result[3].game_id}")
                await self.result_queue.put(result)

            except asyncio.TimeoutError:
                # The task itself took too long → log and skip it
                print(f"[WORKER {wid}] task timed out after {self.job_timeout}s — skipping.")
            except asyncio.CancelledError:
                print(f"[WORKER {wid}] task was cancelled during processing.")
                break
            except Exception as e:
                print(f"[WORKER {wid}] caught exception: {e.__class__.__name__}: {e}")

            finally:

                async with self._async_lock:
                    self.active_tasks -= 1

                self.task_queue.task_done()

        print(f"[WORKER {wid}] exiting.")

    async def result_processor(self, engine: WikiRaceEngine, logger: Logger):
        """
        Asynchronous result processor coroutine. Limited by the number of wikigraphs that can be loaded into memory.

        Continuously retrieves llm choices from the result queue, processes these using
        the graph, constructs the next game state if the game is not completed and enqueues it
        into the task queue for the workers to process. 

        Any game logic not related to the LLM inference is handled here.

        The processor:
        - Stay alive until the game is completed.
        - Handles specific game related actions and logic
        """
        print("Result processor started.")

        while True:
            try:
                # Wait for a result from the queue (timeout allows for periodic cancellation checks)
                result = await asyncio.wait_for(self.result_queue.get(), timeout=self.job_timeout)

            except asyncio.TimeoutError:
                # No results available yet — normal idle case
                continue

            except asyncio.CancelledError:
                print("[RESULT PROCESSOR] received cancellation signal.")
                break

            async with self._async_lock:
                self.active_tasks += 1

            try:
                llm_choice, llm_raw_answer, llm_usage_stats, game_state = result
                print(f"[RESULT PROCESSOR] got result for game ID: {game_state.game_id}, chose: {llm_choice}")

                # Perform your post-processing logic
                print(f"[RESULT PROCESSOR] Handling result for game ID: {game_state.game_id}")

                # Log the step, options and LLM choice before generating the next game state
                logger.log_step(game_state=game_state,
                                llm_choice=llm_choice,
                                llm_raw_answer=llm_raw_answer,
                                token_usage=llm_usage_stats)
                
                updated_game_state = self.game_engine.step(game_state, llm_choice)

                if updated_game_state.is_in_progress():
                    print(f"[RESULT PROCESSOR] Game ID: {updated_game_state.game_id} still in progress, enqueuing next step...")
                    self.add_task(engine.llm_inference_task(updated_game_state))
                else:
                    if updated_game_state.is_failed():
                        print(f"[RESULT PROCESSOR] Game ID:{updated_game_state.game_id} failed with message: {updated_game_state.fail_message}")
                    else:
                        print(f"[RESULT PROCESSOR] Game ID:{updated_game_state.game_id} completed with status: {updated_game_state.status}")
                    
                    logger.log_completion(game_state=updated_game_state)
                    if not self.game_queue.empty():
                        new_game_kwargs = await self.game_queue.get()
                        new_init_game_state = self.game_engine.initialize_game(
                            **new_game_kwargs
                        )
                        logger.log_game_info(game_state=new_init_game_state)
                        self.add_task(engine.llm_inference_task(new_init_game_state))
                    else:
                        print("[RESULT PROCESSOR] No more games in the queue.")
                    
            # Catch and log any errors that occur during the synchronous processing step...
            except asyncio.CancelledError as e:
                print("[RESULT PROCESSOR] task cancelled mid-processing.")
                logger.log_completion(game_state=game_state.exception_handling(e))
                break

            except Exception as e:
                print(f"[RESULT PROCESSOR] caught exception: {e.__class__.__name__}: {e}")
                logger.log_completion(game_state=game_state.exception_handling(e))
            
            finally:

                # Mark result as processed even if processing failed
                async with self._async_lock:
                    self.active_tasks -= 1

                self.result_queue.task_done()

        print("Result processor exiting.")


    async def run(self, engine: AsyncOpenAILLMInferenceEngine, logger: Logger):
        """
        Run the asynchronous WikiRace game loop.

        Starts workers and the result processor, and waits until all tasks and results
        have been fully processed, including dynamically added tasks. Ensures that
        workers and the result processor are only cancelled once the game is truly done.
        """

        print(f"Starting {self.num_workers} workers...")
        for ix in range(self.num_workers):
            if not self.game_queue.empty():
                new_game_kwargs = await self.game_queue.get()
                new_init_game_state = self.game_engine.initialize_game(
                    **new_game_kwargs
                )
                logger.log_game_info(game_state=new_init_game_state)
                self.add_task(engine.llm_inference_task(new_init_game_state))
            else:
                print(f"Number of initial games in the queue is less than the number of workers. Worker {ix} will be idle.")

        workers = [asyncio.create_task(self.worker(i)) for i in range(self.num_workers)]
        processor = asyncio.create_task(self.result_processor(engine=engine, logger=logger))        

        try:
            while True:
                await asyncio.sleep(0.1)

                async with self._async_lock:
                    active = self.active_tasks

                if self.task_queue.empty() and self.result_queue.empty() and active == 0:
                    # Double-check after a short pause for safety
                    await asyncio.sleep(0.1)
                    async with self._async_lock:
                        active = self.active_tasks
                    if self.task_queue.empty() and self.result_queue.empty() and active == 0:
                        print("All tasks and results processed — exiting run loop.")
                        break

        finally:
            print("Cancelling workers and processor...")
            for w in workers:
                w.cancel()
            processor.cancel()
            await asyncio.gather(*workers, processor, return_exceptions=True)


class BaseLLMClient:

    def __init__(self, game_engine: WikiRaceEngine,
                    inference_engine: LLMInferenceEngine, 
                ):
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
        """

        self.game_engine = game_engine
        self.inference_engine = inference_engine

    def run(self, game_state: GameState, logger: Logger):
        """
        TODO: Write up details here...
        """

        while game_state.is_in_progress():
            
            llm_choice, llm_raw_answer, usage, game_state = self.inference_engine.ask_for_choice(game_state)
    
            # Log the step, options and LLM choice before generating the next game state
            logger.log_step(
                game_state=game_state,
                llm_choice=llm_choice,
                llm_raw_answer=llm_raw_answer,
                token_usage=usage
            )
            text_to_print = f"Game ID: {game_state.game_id} in progress, step: {game_state.step_number}/{self.game_engine.max_path_length}, Current page: {game_state.current_page}, LLM choice: {llm_choice}: {game_state.available_choices[llm_choice]} "
            sys.stdout.write("\r\033[2K" + text_to_print)
            sys.stdout.flush()

            game_state = self.game_engine.step(game_state, llm_choice)

            

        # Log the game completion:
        logger.log_completion(game_state=game_state)
        print(f"\n Game ID: {game_state.game_id} completed with status: {game_state.status}")
