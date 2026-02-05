from LLM_wikirace.game_engine import WikiRaceEngine

def play_human(game_engine: WikiRaceEngine, start_page: int, target_page: int):
    '''
    Starts a human-playable game of WikiRace using the provided game engine.
    Args:
        game_engine (WikiRaceEngine): The game engine instance to manage the game state.
        seed (int): Seed for the random number generator to ensure reproducibility.
        difficulty (str): Difficulty level of the game (easy, medium, hard).
    Returns:
        None
    '''
    game_info = game_engine.initialize_game(inference_engine_name="human", current_page=start_page, target_page=target_page)
    best_path = game_info.initial_shortest_possible_path
    
    while game_info.status == "in progress":
        print(f"📍 CURRENT PAGE: {game_info.current_page}")
        print(f"🏆 TARGET PAGE: {game_info.target_page}")
        print(f"⭐ Path length: {len(game_info.history)}")
        print(f"🏁 Best possible path length: {len(best_path)}")
        print(f"📚 Your path so far: {'→'.join(game_info.history)}")
        print( "📎 Available links:")
        for idx, choice in enumerate(game_info.available_choices):
            print(f"{idx}. {choice}")
        
        user_input = input("Enter the number of your choice (or 'exit' to quit): ").strip()
        if user_input.lower() == 'exit':
            print("Exiting the game. Goodbye!")
            break
        
        try:
            choice_index = int(user_input)
            if 0 <= choice_index < len(game_info.available_choices):
                game_info = game_engine.step(game_info, choice_index)
            else:
                print("❌ Invalid input. Please enter a number corresponding to your choice.")
        except ValueError:
            print("❌ Invalid input. Please enter a number corresponding to your choice.")
    
    if game_info.status == "completed":
        print("🎉 Congratulations! You've reached the target page!")
        print(f"Your final path: {' → '.join(game_info.history)}")
        print(f"Total path length: {len(game_info.history)}")
        print(f"Optimal path: {' → '.join(best_path)}")
        print(f'Best possible path length: {len(best_path)-1}')

    elif game_info.status == "failed":
        print("❌ Game over! You couldn't reach the target page.")
        print(f"Your final path: {' → '.join(game_info.history)}")
        print(f"Total path length: {len(game_info.history)}")
        print(f"Optimal path: {' → '.join(best_path)}")
        print(f'Best possible path length: {len(best_path)-1}')