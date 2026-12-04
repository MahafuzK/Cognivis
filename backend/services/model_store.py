
class ModelStore:
    """Keeps trained model objects available to backend routes."""

    def __init__(self):
        self.models = {}
        self.target_column = None
        self.features = []

    def save_models(self, results):
        self.models = {
            name: model_result["final_model"]
            for name, model_result in results["models"].items()
        }

        self.target_column = results["target_column"]
        self.features = results["features"]

    def get_model(self, model_name):
        return self.models.get(model_name)

    def get_model_names(self):
        return list(self.models.keys())

    def clear(self):
        self.models = {}
        self.target_column = None
        self.features = []


model_store = ModelStore()
