import asyncio
import argparse
import datetime
import os
from LLM_wikirace import data_utils, game_engine
from LLM_wikirace.llm_inference_engine import AsyncOpenAILLMInferenceEngine
from LLM_wikirace.llm_playable_cli import AsyncLLMClient, BaseLLMClient
from LLM_wikirace.config import CACHE_DIR, DATA_DIR
from LLM_wikirace.logger import Logger

# asyncio.get_event_loop().set_debug(True)
# os.environ["PYTHONASYNCIODEBUG"] = "1"

def local_main(args):
    from LLM_wikirace.llm_inference_engine_local import LocalvLLMInferenceEngine
    from LLM_wikirace.llm_playable_cli_local import BatchLocalLLMClient

    model = args.model
    model_seed = args.model_seed  # Seed for reproducibility
    
    # Load the dataset
    wikigraph = data_utils.load_wikigraph(args.wikigraph_path)

    print("Initializing the game engine, inference engine, and llm playable client...")
    # Initialize the game engine with the wikigraph
    game_engine_instance = game_engine.WikiRaceEngine(
        wikigraph,
        max_path_length=args.max_path_length,
        max_choices=args.max_choices,
        verbose=args.verbose,
        game_seed=args.game_seed,
        random_link_prunning=args.random_link_prunning
    )

    inference_engine = LocalvLLMInferenceEngine(
        model_name=model,
        model_seed=model_seed,
        gpu_utilization=args.local_gpu_utilization,
        max_model_len=20000,
        sampling_temp=args.temperature,
        top_p=args.top_p,
        tensor_parallel_size=args.local_tensor_parallel_size,
        cache_dir=CACHE_DIR,
        no_revisit_prompt=args.no_revisit_prompt
    )

    llm_playable_client = BatchLocalLLMClient(game_engine=game_engine_instance,
                    inference_engine=inference_engine, 
                    batch_size=args.local_batch_size)

    # Load the source and target pages from the data path:
    if args.data_path is not None:
        test_pages = data_utils.load_test_pages(args.data_path)
        used_data_path = args.data_path
    else:
        assert args.difficulty.lower() in ["easy", "medium", "hard"], "Difficulty must be one of easy, medium or hard"
        test_pages = data_utils.load_test_pages(os.path.join(DATA_DIR, "splits", f"{args.difficulty.lower()}.csv"))
        used_data_path = os.path.join(DATA_DIR, "splits", f"{args.difficulty.lower()}.csv")
        
    logger = Logger(game_engine=game_engine_instance,
                    inference_engine=inference_engine,
                    data_path=used_data_path)

    start_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"Start timestamp: {start_timestamp}")

    print("Loading the source and target pages into the batched local LLM client queue...")
    game_kwargs_list = []
    for i, test_page in enumerate(test_pages):
        game_kwargs = dict(
            start_timestamp=start_timestamp,
            inference_engine_name=inference_engine.name,
            current_page=test_page[0],
            target_page=test_page[1], 
            game_id=i
        )


        print(f"Adding game {i} to the batched local LLM client queue...")
        print(f"Start page: {game_kwargs['current_page']}, Target page: {game_kwargs['target_page']}")
        game_kwargs_list.append(game_kwargs)

    llm_playable_client.run(game_kwargs_list=game_kwargs_list, logger=logger)


async def async_main(args):

    model = args.model
    model_seed = args.model_seed  # Seed for reproducibility
    
    # Load the dataset
    wikigraph = data_utils.load_wikigraph(args.wikigraph_path)

    print("Initializing the game engine, inference engine, and llm playable client...")
    # Initialize the game engine with the wikigraph
    game_engine_instance = game_engine.WikiRaceEngine(
        wikigraph,
        max_path_length=args.max_path_length,
        max_choices=args.max_choices,
        verbose=args.verbose,
        game_seed=args.game_seed,
        random_link_prunning=args.random_link_prunning
    )
    
    async_inference_engine = AsyncOpenAILLMInferenceEngine(
        model_name=model,
        model_seed=model_seed,
        reasoning_effort=args.reasoning_effort,
        verbose=False,
        provider_url=args.provider_url,
        key_file=args.key_file,
        additional_request_param_file=args.additional_request_param_file,
        max_tokens=args.max_tokens,
        no_revisit_prompt=args.no_revisit_prompt
    )

    llm_playable_client = AsyncLLMClient(game_engine=game_engine_instance,
                    inference_engine=async_inference_engine, 
                    num_workers=args.num_workers,
                    job_timeout=args.job_timeout)

     # Load the source and target pages from the data path:
    if args.data_path is not None:
        test_pages = data_utils.load_test_pages(args.data_path)
        used_data_path = args.data_path
    else:
        assert args.difficulty.lower() in ["easy", "medium", "hard"], "Difficulty must be one of easy, medium or hard"
        test_pages = data_utils.load_test_pages(os.path.join(DATA_DIR, "splits", f"{args.difficulty.lower()}.csv"))
        used_data_path = os.path.join(DATA_DIR, "splits", f"{args.difficulty.lower()}.csv")
        
    logger = Logger(game_engine=game_engine_instance,
                    inference_engine=async_inference_engine,
                    data_path=used_data_path)

    start_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"Start timestamp: {start_timestamp}")

    print("Loading the source and target pages into the async queue...")
    # Load the source and target pages into the async queue:
    for i, test_page in enumerate(test_pages):
        # Create a game_state object to start:
        game_kwargs = dict(
            start_timestamp=start_timestamp,
            inference_engine_name=async_inference_engine.name,
            current_page=test_page[0],
            target_page=test_page[1], 
            game_id=i
        )

        print(f"Adding game {i} to the async queue...")
        print(f"Start page: {game_kwargs['current_page']}, Target page: {game_kwargs['target_page']}")
        llm_playable_client.add_game(
            game_kwargs=game_kwargs
        )

    await llm_playable_client.run(engine=async_inference_engine, logger=logger)
    

def base_main(args):
    model = args.model
    model_seed = args.model_seed  # Seed for reproducibility
    
    # Load the dataset
    wikigraph = data_utils.load_wikigraph(args.wikigraph_path)

    print("Initializing the game engine, inference engine, and llm playable client...")
    # Initialize the game engine with the wikigraph
    game_engine_instance = game_engine.WikiRaceEngine(
        wikigraph,
        max_path_length=args.max_path_length,
        max_choices=args.max_choices,
        verbose=args.verbose,
        game_seed=args.game_seed,
        random_link_prunning=args.random_link_prunning
    )
    
    if args.local_inference:
        from LLM_wikirace.llm_inference_engine_local import LocalvLLMInferenceEngine
        inference_engine = LocalvLLMInferenceEngine(
            model_name=model,
            model_seed=model_seed,
            gpu_utilization=args.local_gpu_utilization,
            max_model_len=20000,
            sampling_temp=args.temperature,
            top_p=args.top_p,
            tensor_parallel_size=args.local_tensor_parallel_size,
            cache_dir=CACHE_DIR,
            no_revisit_prompt=args.no_revisit_prompt
        )
    else:
        inference_engine = AsyncOpenAILLMInferenceEngine(
            model_name=model,
            model_seed=model_seed,
            reasoning_effort=args.reasoning_effort,
            verbose=False,
            provider_url=args.provider_url,
            key_file=args.key_file,
            additional_request_param_file=args.additional_request_param_file,
            max_tokens=args.max_tokens,
            no_revisit_prompt=args.no_revisit_prompt
        )

    llm_playable_client = BaseLLMClient(game_engine=game_engine_instance,
                    inference_engine=inference_engine)

    # Load the source and target pages from the data path:
    if args.data_path is not None:
        test_pages = data_utils.load_test_pages(args.data_path)
        used_data_path = args.data_path
    else:
        assert args.difficulty.lower() in ["easy", "medium", "hard"], "Difficulty must be one of easy, medium or hard"
        test_pages = data_utils.load_test_pages(os.path.join(DATA_DIR, "splits", f"{args.difficulty.lower()}.csv"))
        used_data_path = os.path.join(DATA_DIR, "splits", f"{args.difficulty.lower()}.csv")
        
    logger = Logger(game_engine=game_engine_instance,
                    inference_engine=inference_engine,
                    data_path=used_data_path,)

    start_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"Start timestamp: {start_timestamp}")

    print("Loading the source and target pages ...")
    # Load the source and target pages :
    for i, test_page in enumerate(test_pages):
        # Create a game_state object to start:

        game_state = game_engine_instance.initialize_game(
            start_timestamp=start_timestamp,
            inference_engine_name=inference_engine.name,
            current_page=test_page[0],
            target_page=test_page[1], 
            game_id=i)

        print(f'Logging game {i} info...')
        logger.log_game_info(game_state=game_state)

        print(f"Running game {i} ...")
        print(f"Start page: {game_state.current_page}, Target page: {game_state.target_page}")
        llm_playable_client.run(game_state=game_state, logger=logger)


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Run the LLM WikiRace game.")
    parser.add_argument("--difficulty", type=str, default="easy", help="Difficulty level of the game (easy, medium, hard).")
    parser.add_argument("--data_path", type=str, help="Data path with start and target page ids to use for the game.", default=None)
    parser.add_argument("--wikigraph_path", type=str, help="Path to the wikigraph pickle file.", default=None)
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="LLM model to use for the game.")
    parser.add_argument("--model_seed", type=int, default=42, help="Seed for LLM engine.")
    parser.add_argument("--game_seed", type=int, default=0, help="Seed for game engine.")
    parser.add_argument("--local_inference", action="store_true", help="Use local inference engine.")
    parser.add_argument("--local_batch_size", type=int, default=10, help="Batch size for local inference engine.")
    parser.add_argument("--max_choices", type=int, default=50, help="Maximum number of choices to be considered in the game.")
    parser.add_argument("--max_path_length", type=int, default=30, help="Maximum path length for the game.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging.")
    parser.add_argument("--reasoning_effort", type=str, default=None, help="GPT reasoning effort for GPT-5 reasoning models.")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of workers to use for the async implementation of the game.")
    parser.add_argument("--job_timeout", type=float, default=3600.0, help="Job timeout for the async implementation of thegame.")
    parser.add_argument("--local_gpu_utilization", type=float, default=0.3, help="GPU utilization for the local inference engine.")
    parser.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature for local LLM decoding.")
    parser.add_argument("--top_p", type=float, default=0.95, help="Top-p (nucleus) sampling parameter for local LLM decoding.")
    parser.add_argument("--async_debug", action="store_true", default=False, help="Enable async debug mode.")
    parser.add_argument("--local_tensor_parallel_size", type=int, default=1, help="Tensor parallel size for the local inference engine.")
    parser.add_argument("--provider_url", type=str, default=None, help="Provider URL for the LLM inference engine.")
    parser.add_argument("--key_file", type=str, default="openai_key.txt", help="Path to the key file for the LLM inference engine.")
    parser.add_argument("--additional_request_param_file", type=str, default=None, help="Path to a YAML file with additional request parameters for the LLM inference engine.")
    parser.add_argument("--max_tokens", type=int, default=10000, help="Maximum number of tokens for the LLM inference engine.")
    parser.add_argument("--random_link_prunning", action="store_true", help="Whether to randomly select links from the available links instead of using the top ones according to shortest path.")
    parser.add_argument("--no_revisit_prompt", action="store_true", help="Whether to include a prompt to the LLM to not revisit already visited pages.")
    
    args = parser.parse_args()
    
    if args.local_inference:
        if args.local_batch_size == 1:
            print("Local batch size is set to 1, using unbatched main...")
            base_main(args)
        else:
            local_main(args)
    else:
        if args.num_workers == 1:
            print("Num workers is set to 1, using synchronous main...")
            base_main(args)
        else:
            asyncio.run(async_main(args), debug=args.async_debug)