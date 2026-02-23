from core.data_profiling import profile_dataset

class DataAgent:
    def run(self, df, target_col):
        profile = profile_dataset(df, target_col)
        return {
            "profile": profile,
            "comment": "Dataset successfully analyzed by DataAgent."
        }
