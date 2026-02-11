from LLM_wikirace import WikiRaceEvaluator, LLMInferenceEngine


class DummyInferenceEngine(LLMInferenceEngine):
    def __init__(self):
        super().__init__(model_name="dummy-test-engine", model_seed=42)
    
    def batch_ask_for_choice(self, game_states) -> list[str]:
        # Always choose the first link for each prompt
        # answer (int), raw_answer (str), usage_data (dict), game_state (GameState)
        return (
            [0 for _ in game_states], 
            ["I choose 0" for _ in game_states], 
            [{"output_tokens": 10} for _ in game_states], 
            game_states
        )


def main():
    inference_engine = DummyInferenceEngine()
    evaluator = WikiRaceEvaluator(inference_engine=inference_engine, difficulty='hard', batch_size=16, log_save_path='game_logs')
    evaluator.evaluate()
    # results saved in game_logs/{difficulty}/{inference_engine_name}/{timestamp}
    
if __name__ == '__main__':
    main()