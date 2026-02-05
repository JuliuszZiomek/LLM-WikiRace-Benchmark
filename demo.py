from LLM_wikirace import WikiRaceEnv, get_possible_game_ids


def my_prompt_function(game_state):

    prompt = f"""
    You are playing a game where you start at Wikipedia page "{game_state.current_page}" and want to reach page "{game_state.target_page}" by clicking links.
    So far, you have visited the following pages in order:

    {game_state.history}

    You see the following possible links from the current page:

    {game_state.available_choices}

    Which link should you click to get closer to the target? Reply with the number of your choice (0 to {len(game_state.available_choices)-1}).
    """

    return prompt


def my_LLM_inference_function(prompt):
    # This is a placeholder for an actual LLM inference call.
    # For demonstration, we will just return the first choice.
    return 0 # Always choose the first link


def main():
    possible_game_ids = get_possible_game_ids('easy')
    selected_game_id = possible_game_ids[0]  # Choose the first game ID for demonstration
    env = WikiRaceEnv('easy', selected_game_id)
    
    game_state = env.reset()
    best_path_possible = game_state.initial_shortest_possible_path
    
    while game_state.is_in_progress():
        prompt = my_prompt_function(game_state)  # Define this function based on your inference engine
    
        llm_response = my_LLM_inference_function(prompt)  # Define this function to call your LLM
        
        game_state = env.step(llm_response)
        
    if game_state.is_completed():
        print("Game completed successfully!")
    else:
        print("Game failed. Better luck next time!")
    
    print(f"Final page: {game_state.current_page}, Target page: {game_state.target_page}")
    print(f"Total steps taken: {len(game_state.history)}")
    print(f"Best path possible: {len(best_path_possible)} steps")


if __name__ == '__main__':
    main()