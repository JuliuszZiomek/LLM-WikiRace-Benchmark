game_prompt = """
You are playing a game where you start at Wikipedia page "{current_title}" and want to reach page "{target_title}" by clicking links.
So far, you have visited the following pages in order:

{history}

You see the following possible links from the current page:

{neighbors}

Which link should you click to get closer to the target? Reply with the number of your choice (0 to {max_choice_num}).
"""

no_revisit_suffix = """\n Also, DO NOT REVISIT PAGES YOU HAVE ALREADY VISITED, THAT IS, DO NOT VISIT THE FOLLOWING PAGES: {history}."""

def get_wikigame_prompt_message(
    current_title:str,
    target_title:str,
    neighbors: list[str],
    history: list[str],
    no_revisit_prompt: bool = False
):
    '''
    Generates a prompt message for the Wikipedia link game.
    Args:
        current_title (str): The title of the current Wikipedia page.
        target_title (str): The title of the target Wikipedia page.
        neighbors (list[str]): List of available links on the current page.
        history (list[str]): List of titles visited so far in the game.
    Returns:
        list[dict]: A list of dictionaries representing the conversation for the LLM.
    '''

    return [
            {"role": "system", "content": "You are a helpful assistant helping play the Wikipedia link game."},
            {"role": "user", "content": game_prompt.format(
                current_title=current_title,
                target_title=target_title,
                history=" -> ".join(history),
                neighbors="\n".join(f"{i}: {title}" for i, title in enumerate(neighbors)),
                max_choice_num=len(neighbors) - 1
            ) + (no_revisit_suffix.format(history=", ".join(history)) if no_revisit_prompt else "")
            }
    ]