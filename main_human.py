import argparse
import os
from LLM_wikirace.config import DATA_DIR
from LLM_wikirace import data_utils, game_engine, human_playable_cli

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the human playable WikiRace game.")
    parser.add_argument("--wikigraph_path", type=str, help="Path to the wikigraph pickle file.", default=None)
    parser.add_argument("--game_seed", type=int, default=0, help="Seed for game engine.")
    parser.add_argument("--difficulty", type=str, default="easy", help="Difficulty level of the game (easy, medium, hard).")
    parser.add_argument("--data_path", type=str, help="Data path with start and target page ids to use for the game.", default=None)
    parser.add_argument("--game_id", type=int, default=0, help="Game ID to use for the game.")
    args = parser.parse_args()
    
    # Load the dataset
    wikigraph = data_utils.load_wikigraph(args.wikigraph_path)

    # Initialize the game engine with the wikigraph
    game_engine_instance = game_engine.WikiRaceEngine(wikigraph, game_seed=args.game_seed)
    
    # Load start and target pages from data_path and game_id
    if args.data_path is not None:
        start_target_page_ids = data_utils.load_test_pages(args.data_path)
    else:
        start_target_page_ids = data_utils.load_test_pages(os.path.join(DATA_DIR, "splits", f"{args.difficulty}.csv"))

    # Start the human playable game
    human_playable_cli.play_human(game_engine_instance, start_page=start_target_page_ids[args.game_id][0], target_page=start_target_page_ids[args.game_id][1])